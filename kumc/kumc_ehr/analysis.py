"""Analyses on the pipeline outputs.

  overlap     merged-token overlap between the Anam+Guro tokenizer (ehr_tau<t>) and the
              3-site tokenizer (ehr3_tau<t>, merges --set overlap), per domain; atomic OOV rate per site
  overlap_usage the same overlap weighted by use. Both tokenizers are applied to test patients of
              each site; share of merged-token occurrences whose code set is also a merge of the other
              tokenizer (both directions), token ratio vs atomic, share of groups tokenized identically
  compression token ratio vs atomic per arm and site; downstream input length / truncation per cache
  catalog     per task prevalence, positives and AUROC/AUPRC (CI) for every run x probe dir
  matched     re-evaluation of the test set with negatives matched to each positive on sex
              (exact) and age, visits before the prediction point, observation length (nearest, without
              replacement, ratio --ratio); probes unchanged, only the evaluation set changes.
              The sets come from kumc_ehr.matched; the report uses `compare --matched` (same evaluation
              with paired CIs) and the probes retrained on matched negatives (kumc_ehr.probe --matched)
  tokstats    merged-token usage in the pretraining corpus: occurrence counts, merged share of positions,
              BPE order variants (same code set, different order)
  topk        top-K merged tokens per domain of an EHR arm with component codes (+ names
              if paths.concept_csv is given)

Usage: python -m kumc_ehr.analysis <what> --config C [options; see --help]
"""
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .common import DOMAIN_ID, DOMAIN_NAME, base_parser, dump_json, load_config, load_json, read_concepts, work
from .fastmetrics import weighted_auc_ap
from .matched import matched_samples
from .store import Store, apply_merges_patient, load_rules, load_vocab
from .tasks import load_tasks


def merged_sets(cfg, arm):
    names = load_vocab(cfg, arm)
    rules = load_json(work(cfg, 'vocab', arm, 'merge_rules.json'))['rules']
    out = {}
    for dom, rr in rules.items():
        out[DOMAIN_NAME[int(dom)]] = {tuple(sorted(names[new][6:].split('_'))) for _, _, new in rr}
    return out


def overlap(cfg, a):
    rows = []
    for t in cfg['tokenizer']['taus']:
        A, B = merged_sets(cfg, f'ehr_tau{t}'), merged_sets(cfg, f'ehr3_tau{t}')
        for d in sorted(set(A) | set(B)):
            x, y = A.get(d, set()), B.get(d, set())
            rows.append({'tau': t, 'domain': d, 'n_anam_guro': len(x), 'n_three_site': len(y), 'shared': len(x & y),
                         'jaccard': len(x & y) / max(1, len(x | y)),
                         'frac_of_anam_guro_in_three_site': len(x & y) / max(1, len(x))})
        x = set().union(*A.values()) if A else set()
        y = set().union(*B.values()) if B else set()
        rows.append({'tau': t, 'domain': 'ALL', 'n_anam_guro': len(x), 'n_three_site': len(y), 'shared': len(x & y),
                     'jaccard': len(x & y) / max(1, len(x | y)), 'frac_of_anam_guro_in_three_site': len(x & y) / max(1, len(x))})
    df = pd.DataFrame(rows)
    out = work(cfg, 'analysis', 'k0_vocab_overlap.csv', mkdir=True)
    df.to_csv(out, index=False)
    # atomic OOV per site (codes unseen in Anam+Guro train -> UNK)
    pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'))
    off = np.load(work(cfg, 'store', 'atomic', 'offsets.npy'))
    tok = np.load(work(cfg, 'store', 'atomic', 'tok.npy'), mmap_mode='r')
    oov = []
    for (site, split), g in pt.groupby(['site', 'split']):
        idx = g['pidx'].to_numpy()
        n = unk = 0
        for i in idx:
            x = np.asarray(tok[off[i]:off[i + 1]])
            n += len(x); unk += int((x == 4).sum())
        oov.append({'site': site, 'split': split, 'tokens': n, 'unk': unk, 'unk_frac': unk / max(1, n)})
    pd.DataFrame(oov).to_csv(work(cfg, 'analysis', 'k0_atomic_oov.csv'), index=False)
    print(df.to_string(index=False)); print(pd.DataFrame(oov).to_string(index=False))


_OU = {}
_OU_COLS = ['atomic', 'tok_ag', 'tok_3s', 'occ_ag', 'occ_ag_shared', 'occ_3s', 'occ_3s_shared', 'groups', 'groups_same']


def _ou_init(config, tau):
    cfg = load_config(config)
    _OU['st'] = Store(cfg, 'atomic')
    _OU['doms'] = {DOMAIN_ID[d] for d in cfg['tokenizer']['merge_domains']}
    for key, arm in (('ag', f'ehr_tau{tau}'), ('3s', f'ehr3_tau{tau}')):
        units = {i: tuple(sorted(n[6:].split('_'))) for i, n in enumerate(load_vocab(cfg, arm)) if n.startswith('merge:')}
        dom_of = {new: int(d) for d, rr in load_json(work(cfg, 'vocab', arm, 'merge_rules.json'))['rules'].items() for _, _, new in rr}
        units = {i: (dom_of[i], u) for i, u in units.items()}
        _OU[key] = (*load_rules(cfg, arm), units, set(units.values()))


def _ou_groups(p, mode, rules):
    m = apply_merges_patient(p, mode, rules)
    g = {}
    for t, x in zip(m['tok'].tolist(), m['grp'].tolist()):
        g.setdefault(x, []).append(t)
    return g


def _ou_chunk(pidx):
    st, (mA, rA, uA, sA), (mB, rB, uB, sB) = _OU['st'], _OU['ag'], _OU['3s']
    res = {}
    for i in pidx:
        p = st.get(i, keys=('tok', 'day', 'dom', 'grp', 'vis', 'rawpos'))
        if not len(p['tok']):
            continue
        ga, gb = _ou_groups(p, mA, rA), _ou_groups(p, mB, rB)
        grp, first, n = np.unique(p['grp'], return_index=True, return_counts=True)
        for g, k, size in zip(grp.tolist(), p['dom'][first].tolist(), n.tolist()):
            r = res.setdefault(k, np.zeros(len(_OU_COLS), np.int64))
            A, B = ga[g], gb[g]
            r[:3] += (size, len(A), len(B))
            if k not in _OU['doms']:
                continue
            a, b = [uA[t] for t in A if t in uA], [uB[t] for t in B if t in uB]
            r[3:7] += (len(a), sum(u in sB for u in a), len(b), sum(u in sA for u in b))
            if size >= 2:      # equal merged tokens in the group imply equal remaining single codes
                r[7] += 1; r[8] += sorted(a) == sorted(b)
    return res


def overlap_usage(cfg, a):
    tau = cfg['tokenizer']['main_tau']
    pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'))
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_ou_init, initargs=(a.config, tau)) as ex:
        for site, g in pt[pt.split == 'test'].groupby('site'):
            idx = g['pidx'].to_numpy()
            if a.max_patients and len(idx) > a.max_patients:
                idx = np.sort(np.random.default_rng(0).choice(idx, a.max_patients, replace=False))
            tot = {}
            for res in ex.map(_ou_chunk, [idx[k:k + 200] for k in range(0, len(idx), 200)]):
                for d, r in res.items():
                    tot[d] = tot.get(d, 0) + r
            for d, r in [('ALL', sum(tot.values()))] + [(DOMAIN_NAME[k], tot[k]) for k in sorted(tot) if k in {DOMAIN_ID[x] for x in cfg['tokenizer']['merge_domains']}]:
                v = dict(zip(_OU_COLS, (int(x) for x in r)))
                rows.append({'tau': tau, 'site': site, 'domain': d, 'patients': len(idx), **v,
                             'usage_share_ag_in_3s': v['occ_ag_shared'] / max(1, v['occ_ag']),
                             'usage_share_3s_in_ag': v['occ_3s_shared'] / max(1, v['occ_3s']),
                             'ratio_ag': v['tok_ag'] / max(1, v['atomic']), 'ratio_3s': v['tok_3s'] / max(1, v['atomic']),
                             'groups_same_share': v['groups_same'] / max(1, v['groups'])})
            print(f'{site}: {len(idx):,} test patients done', flush=True)
    df = pd.DataFrame(rows)
    out = work(cfg, 'analysis', 'k0_overlap_usage.csv', mkdir=True)
    df.to_csv(out, index=False)
    print(df[['site', 'domain', 'patients', 'occ_ag', 'usage_share_ag_in_3s', 'occ_3s', 'usage_share_3s_in_ag',
              'ratio_ag', 'ratio_3s', 'groups_same_share']].to_string(index=False)); print('->', out)


def compression(cfg, a):
    pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'))
    ref = np.diff(np.load(work(cfg, 'store', 'atomic', 'offsets.npy')))
    rows = []
    for d in sorted(glob.glob(work(cfg, 'store', '*', 'offsets.npy'))):
        arm = os.path.basename(os.path.dirname(d))
        n = np.diff(np.load(d))
        for site, g in pt.groupby('site'):
            i = g['pidx'].to_numpy()
            rows.append({'arm': arm, 'site': site, 'tokens': int(n[i].sum()), 'ratio_vs_atomic': n[i].sum() / max(1, ref[i].sum()),
                         'median_patient_len': float(np.median(n[i]))})
    st = pd.DataFrame(rows)
    st.to_csv(work(cfg, 'analysis', 'compression_store.csv', mkdir=True), index=False)
    L = cfg['sequence']['max_len']
    rows = []
    for d in sorted(glob.glob(work(cfg, 'cache', '*', 'meta.json'))):
        c = os.path.dirname(d)
        m = load_json(d)
        nt = np.load(os.path.join(c, 'n_tok.npy'))
        ln = np.load(os.path.join(c, 'length.npy'))
        nv = np.load(os.path.join(c, 'n_vis.npy'))
        room = L - (2 if m.get('decoder') else 3) + 1
        rows.append({'cache': os.path.basename(c), 'mean_len': float(ln.mean()), 'mean_n_tok_untruncated': float(nt.mean()),
                     'truncated_frac': float((nt > room).mean()), 'mean_visits_before_cut': float(nv.mean()),
                     'attention_cost_rel': float((ln.astype(np.float64) ** 2).mean())})
    ca = pd.DataFrame(rows)
    if len(ca):
        base = ca.loc[ca['cache'] == 'atomic', 'attention_cost_rel']
        if len(base):
            ca['attention_cost_rel'] /= float(base.iloc[0])
    ca.to_csv(work(cfg, 'analysis', 'compression_cache.csv'), index=False)
    print(st.to_string(index=False)); print(ca.to_string(index=False))


def catalog(cfg, a):
    tk = load_tasks(cfg)
    cnt = pd.read_csv(work(cfg, 'tasks', 'task_counts.csv'))
    rows = []
    for spec in a.runs:
        name, d = spec.split('=', 1)
        for pdir in sorted(glob.glob(os.path.join(d, 'probe_*'))):
            for t in tk['targets']:
                f = os.path.join(pdir, f'{t}.json')
                if not os.path.exists(f):
                    continue
                r = load_json(f)
                rows.append({'run': name, 'probe': os.path.basename(pdir), 'task': t,
                             'main_text': t not in set(tk.get('not_in_main_text') or []),
                             'test_prevalence': r['n']['test_prevalence'], 'train_pos': r['n']['train_pos'],
                             'test_pos': r['n']['test_pos'], 'n_test': r['n']['test'],
                             **{f'{m}{k}': r[m].get(k, np.nan) for m in ('AUROC', 'AUPRC', 'Brier')
                                for k in ('mean', 'ci_low', 'ci_high', 'seed_std')}})
    df = pd.DataFrame(rows)
    out = work(cfg, 'analysis', 'k2_task_catalog.csv', mkdir=True)
    df.to_csv(out, index=False)
    cnt.to_csv(work(cfg, 'analysis', 'k2_task_counts.csv'), index=False)
    print(f'{len(df)} rows -> {out}')


def matched(cfg, a):
    import torch
    tk = load_tasks(cfg)
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    runs = {r.split('=', 1)[0]: r.split('=', 1)[1].split(',') for r in a.runs}
    site_of = pd.read_parquet(work(cfg, 'tasks', 'samples.parquet'), columns=['sample', 'site'])
    rows = []
    for t in tk['targets']:
        files = {n: [os.path.join(d, a.probe, f'{t}_probs.npz') for d in ds] for n, ds in runs.items()}
        if not all(os.path.exists(f) for fs in files.values() for f in fs):
            continue
        # the cached test set of the probe's test sites (kumc_ehr.matched; same rule, same result)
        z0 = np.load(next(iter(files.values()))[0])
        sites = sorted(site_of.loc[site_of['sample'].isin(z0['sample']), 'site'].unique())
        keep = matched_samples(cfg, t, 'test', sites, a.ratio)
        for n, fs in files.items():
            au, apv = [], []
            for f in fs:
                z = np.load(f)
                m = np.isin(z['sample'], keep)
                y = torch.as_tensor(z['y'][m], device=dev)
                for p in z['probs']:
                    r = weighted_auc_ap(y, torch.as_tensor(p[m], device=dev), torch.ones((1, int(m.sum())), device=dev))
                    au.append(float(r[0])); apv.append(float(r[1]))
            rows.append({'task': t, 'run': n, 'n_matched': int(m.sum()), 'pos': int(z['y'][m].sum()),
                         'AUROC_matched': float(np.mean(au)), 'AUPRC_matched': float(np.mean(apv))})
        dump_json({'task': t, 'ratio': a.ratio, 'samples': keep.tolist()}, work(cfg, 'analysis', 'k3_matched_sets', a.probe, f'{t}.json', mkdir=True))
    df = pd.DataFrame(rows)
    out = work(cfg, 'analysis', f'k3_matched_{a.probe}_r{a.ratio}.csv', mkdir=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


def topk(cfg, a):
    names = load_vocab(cfg, a.arm)
    atomic = load_vocab(cfg, 'atomic')
    rules = load_json(work(cfg, 'vocab', a.arm, 'merge_rules.json'))['rules']
    cname = {}
    if cfg['paths'].get('concept_csv'):
        cname = {int(k): v for k, v in read_concepts(cfg['paths']['concept_csv']).items() if k.isdigit()}
    freq = {}
    for d in cfg['tokenizer']['merge_domains']:
        f = work(cfg, 'merges', 'main', f'ehr_{d}.json')
        if os.path.exists(f):
            spec = load_json(f)
            for (_, _, new), fr in zip(spec['rules'], spec['freq']):
                freq[new] = fr
    rows = []
    for dom, rr in rules.items():
        for rank, (_, _, new) in enumerate(rr[:a.k]):
            comp = names[new][6:].split('_')
            codes = [atomic[int(x)] for x in comp]
            rows.append({'domain': DOMAIN_NAME[int(dom)], 'rank': rank + 1, 'n_codes': len(codes),
                         'train_frequency': freq.get(names[new][6:], np.nan), 'codes': ' | '.join(codes),
                         'names': ' | '.join(str(cname.get(int(c.split(':')[1]), '')) for c in codes),
                         'rater1_clinically_coherent(1-5)': '', 'rater2_clinically_coherent(1-5)': '', 'comment': ''})
    df = pd.DataFrame(rows)
    out = work(cfg, 'analysis', f'k5_top{a.k}_{a.arm}.csv', mkdir=True)
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'{len(df)} rows -> {out}')


def tokstats(cfg, a):
    """how merged tokens are used in the pretraining corpus (train patients of tokenizer.train_sites):
    occurrence counts of merged tokens (rarely seen merged tokens are poorly trained embeddings), the share of
    token positions that are merged, and BPE order variants (merged tokens with the same code set in a
    different order, e.g. A_B and B_A; set-aware EHR merges have none)."""
    tc = cfg['tokenizer']
    arms = ['atomic', f"ehr_tau{tc['main_tau']}", f"bpe_m{tc['main_tau']}", f"random_m{tc['random_match_tau']}",
            f"bpe_c{tc['main_tau']}"] + (a.arms or [])          # + compression-matched BPE (when built)
    pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'))
    sel = (pt.split == 'train') & pt.site.isin(tc['train_sites'])
    rows = []
    for arm in dict.fromkeys(arms):
        d = work(cfg, 'store', arm)
        if not os.path.isfile(os.path.join(d, 'offsets.npy')):
            continue
        names = load_vocab(cfg, arm)
        off = np.load(os.path.join(d, 'offsets.npy'))
        tok = np.load(os.path.join(d, 'tok.npy'), mmap_mode='r')
        keep = np.zeros(len(off) - 1, bool)
        keep[pt.loc[sel, 'pidx'].to_numpy()] = True
        cnt = np.zeros(len(names), np.int64)
        step = 20000
        for i in range(0, len(off) - 1, step):
            j = min(len(off) - 1, i + step)
            w = np.repeat(keep[i:j], np.diff(off[i:j + 1]))
            if w.any():
                cnt += np.bincount(np.asarray(tok[off[i]:off[j]])[w], minlength=len(names))
        merged = np.array([n.startswith('merge:') for n in names])
        dom_of = np.full(len(names), -1)
        rules = load_json(work(cfg, 'vocab', arm, 'merge_rules.json')).get('rules') or {}
        for dom, rr in rules.items():
            for _, _, new in rr:
                dom_of[new] = int(dom)
        parts = {i: names[i][6:].split('_') for i in np.nonzero(merged)[0]}
        for dom in [None] + sorted(set(dom_of[merged].tolist())):
            m = merged & ((dom_of == dom) if dom is not None else True)
            idx = np.nonzero(m)[0]
            c = cnt[idx]
            sets = {}
            for i in idx:
                sets.setdefault(tuple(sorted(parts[i])), []).append(i)
            var = [i for v in sets.values() if len(v) > 1 for i in v]
            q = lambda x: float(np.percentile(c, x)) if len(c) else np.nan
            rows.append({'arm': arm, 'domain': 'ALL' if dom is None else DOMAIN_NAME[dom],
                         'positions': int(cnt.sum()) if dom is None else int(c.sum()),
                         'merged_position_share': float(cnt[merged].sum() / max(1, cnt.sum())) if dom is None else np.nan,
                         'n_merged': int(len(idx)), 'merged_count_p10': q(10), 'merged_count_median': q(50), 'merged_count_p90': q(90),
                         'frac_merged_unused': float((c == 0).mean()) if len(c) else np.nan,
                         'frac_merged_lt100': float((c < 100).mean()) if len(c) else np.nan,
                         'frac_merged_lt1000': float((c < 1000).mean()) if len(c) else np.nan,
                         'codes_per_merged_occurrence': float((c * [len(parts[i]) for i in idx]).sum() / max(1, c.sum())) if len(c) else np.nan,
                         'n_code_sets': len(sets), 'n_order_variant_tokens': len(var),
                         'order_variant_occurrence_share': float(cnt[var].sum() / max(1, c.sum())) if len(c) else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(work(cfg, 'analysis', 'tokstats.csv', mkdir=True), index=False)
    print(df.to_string(index=False))


def main():
    ap = base_parser(__doc__)
    ap.add_argument('what', choices=['overlap', 'overlap_usage', 'compression', 'catalog', 'matched', 'topk', 'tokstats'])
    ap.add_argument('--runs', nargs='*', default=[], help="catalog: name=<emb dir>; matched: name=<emb>[,<emb>...]")
    ap.add_argument('--probe', default='probe_mean_selected')
    ap.add_argument('--ratio', type=int, default=4)
    ap.add_argument('--arm', default=None)
    ap.add_argument('--k', type=int, default=50)
    ap.add_argument('--arms', nargs='*', default=None, help='tokstats: extra arms besides atomic / main EHR / BPE / Random')
    ap.add_argument('--max-patients', type=int, default=20000, help='overlap_usage: test patients per site (0 = all)')
    ap.add_argument('--workers', type=int, default=16, help='overlap_usage: CPU processes')
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.what == 'topk' and a.arm is None:
        a.arm = f"ehr_tau{cfg['tokenizer']['main_tau']}"
    globals()[a.what](cfg, a)


if __name__ == '__main__':
    main()
