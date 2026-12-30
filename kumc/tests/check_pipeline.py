"""Integrity checks on a built work dir (run after scripts/run_data.sh; also on the real data):

  1. atomic store = de-duplicated (visit, day, domain, concept) events of the patient (sampled patients)
  2. every merged arm store = atomic store with that arm's merges applied (sampled patients)
  3. no task label leaks: the target code never occurs in the input (day <= pred_day); label 1 <=> the
     code occurs in (pred_day, pred_day + horizon]; label 0 <=> it does not
  4. merge results identical to the MIMIC converter (../mimic/ehrfm/converter.py), if that folder is present

Usage: python tests/check_pipeline.py configs/default.yaml [--patients 300]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kumc_ehr.common import DOMAIN_NAME, load_config, work  # noqa: E402
from kumc_ehr.store import UNK, Store, apply_merges_patient, load_rules, load_vocab, merge_adjacent, merge_set  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--patients', type=int, default=300)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rng = np.random.default_rng(0)
    pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'))
    at = Store(cfg, 'atomic')
    names = load_vocab(cfg, 'atomic')
    vocab = set(names)
    pick = rng.choice(len(pt), min(a.patients, len(pt)), replace=False)
    fails = 0

    # 1
    nsh = int(cfg['preprocess']['n_shards'])
    for i in pick[:50]:
        r = pt.iloc[i]
        # only the patient's own shard (preprocess: shard = person_id % n_shards), only the patient's rows -> memory
        # stays small on the full CDM (reading a whole site would need tens of GB per site)
        f = work(cfg, 'events', r.site, f'shard_{int(r.person_id) % nsh:03d}.parquet')
        ev = pd.read_parquet(f, filters=[('person_id', '==', int(r.person_id))])
        known = ev.apply(lambda x: f"{DOMAIN_NAME[int(x.domain)]}:{int(x.concept_id)}" in vocab, axis=1) if len(ev) else []
        ev['code'] = np.where(known, ev['concept_id'], -1)          # codes outside the vocab collapse to UNK
        ev = ev.drop_duplicates(['visit_id', 'day', 'domain', 'code'])
        n = at.offsets[r.pidx + 1] - at.offsets[r.pidx]
        if len(ev) != n:
            fails += 1
            print(f'[1] patient {r.pidx}: events {len(ev)} != store {n}')
    print(f'[1] atomic store vs events: checked {min(50, len(pick))}')

    # 2
    arms = [os.path.basename(d) for d in glob.glob(work(cfg, 'store', '*')) if os.path.basename(d) not in ('atomic',)
            and os.path.isfile(os.path.join(d, 'offsets.npy'))]
    for arm in arms:
        mode, rules = load_rules(cfg, arm)
        st = Store(cfg, arm)
        bad = 0
        for i in pick:
            m = apply_merges_patient(at.get(i, keys=('tok', 'day', 'dom', 'grp', 'vis', 'rawpos')), mode, rules)
            p = st.get(i)
            bad += not all(np.array_equal(m[k], p[k]) for k in ('tok', 'day', 'dom', 'grp', 'vis'))
        fails += bad
        print(f'[2] {arm}: {len(pick)} patients, mismatches {bad}')

    # 3
    sp = work(cfg, 'tasks', 'samples.parquet')
    if os.path.exists(sp):
        s = pd.read_parquet(sp)
        tk = yaml.safe_load(open(cfg['tasks_file']))
        H = tk['horizon_days']
        viol = checked = 0
        sub = s[s.pidx.isin(s.pidx.drop_duplicates().sample(min(2000, s.pidx.nunique()), random_state=0))]
        for t, ids in tk['targets'].items():
            col = f't_{t}'
            tid = [names.index(f'condition:{c}') for c in ids if f'condition:{c}' in names]
            if not tid:
                continue
            for r in sub[sub[col].notna()].itertuples():
                p = at.get(r.pidx, keys=('tok', 'day'))
                has = np.isin(p['tok'], tid)
                lab = getattr(r, col)
                inp = has[p['day'] <= r.pred_day].any()
                win = has[(p['day'] > r.pred_day) & (p['day'] <= r.pred_day + H)].any()
                checked += 1
                viol += bool(inp or (lab == 1 and not win) or (lab == 0 and win))
        fails += viol
        print(f'[3] label checks {checked}, violations {viol}  (codes outside the atomic vocab are not checkable here)')

    # 4
    mimic = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'mimic')
    if os.path.isdir(mimic):
        sys.path.insert(0, mimic)
        from ehrfm.converter import merge_adjacent as mimic_adjacent, merge_set as mimic_set
        for arm in arms:
            mode, rules = load_rules(cfg, arm)
            n = bad = 0
            for i in pick[:100]:
                p = at.get(i, keys=('tok', 'dom', 'grp', 'rawpos'))
                if len(p['tok']) == 0:
                    continue
                g = p['grp']
                b = np.r_[0, np.nonzero(g[1:] != g[:-1])[0] + 1, len(g)]
                for x, y in zip(b[:-1], b[1:]):
                    r = rules.get(int(p['dom'][x]))
                    if not r or y - x < 2:
                        continue
                    items = p['tok'][x:y].tolist()
                    if mode == 'set':
                        ours, ref = merge_set(items, r), sorted(mimic_set(items, r))
                    else:
                        it = [items[k] for k in np.argsort(p['rawpos'][x:y], kind='stable') if items[k] != UNK]
                        ours, ref = merge_adjacent(it, r), mimic_adjacent(it, r)
                    n += 1
                    bad += ours != ref
            fails += bad
            print(f'[4] {arm} vs MIMIC converter: groups {n}, mismatches {bad}')
    print('ALL CHECKS PASSED' if fails == 0 else f'FAILED ({fails})')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
