"""Step 8 — downstream sample table (diagnosis prediction, rules in configs/tasks_kumc.yaml).

Visits = visit_occurrence visits only (rows without a visit id are in the input but never define a
visit, so they do not count toward min_visits and are never prediction points); start/end = first/last
event day of the visit, ordered by (start, end, index). Prediction point = end day of a visit (from the
`first_pred_visit`-th visit on, after the end of the visit before it) that does not fall inside another,
still ongoing visit (no admission is cut open, so its later work-up cannot sit just before the prediction
point); the model input is every token with day <= pred_day (cut at a day boundary -> a merge group is
never split, and the target code, whose onset is > pred_day, can never be in the input).

Sampling (configs/tasks_kumc.yaml; other values of the setting in brackets):
  normal point   one random prediction point per patient with a later visit starting >= horizon days after
                 it (`followup_on: visit`) [any later event day: `event`]
  positive       one random prediction point with onset - horizon <= pred_day < onset; with
                 `positive_needs_followup: true` only patients that have a normal point (positives and
                 negatives come from the same follow-up condition) [any patient: false]
  negative       the normal point when the code's onset is > pred_day + horizon (no onset = never coded);
                 with `normal_of_positive: negative` this also holds for a patient who has a positive
                 point for the task (an onset more than a year after the normal point is a negative)
                 [excluded for such a patient: exclude]
  excluded       the code recorded on/before pred_day + horizon at the normal point (prevalent case)

One row per model input:
  sample int (= row of the token caches), pidx, site, person_id, split, pred_day, pred_visit (0-based),
  n_visits_before (visits ending on/before pred_day), age (years at pred_day), gender (concept id),
  obs_days (pred_day - first visit start), followup_days (last event day - pred_day),
  t_<task> float: 1 / 0 / NaN (NaN = sample not in that task)
Rows sharing (patient, prediction visit) are merged, so a patient has at most one positive and one negative
sample per task (probe validation split, bootstrap and CIs are all patient-level).

Samples are built for every site in tasks `sites`; tasks `eval_sets` says which sites a probe is trained
and tested on (external = Ansan -> Ansan, internal = Anam+Guro -> Anam+Guro, transfer = Anam+Guro -> Ansan).
task_counts.csv has one row per task x site x split.

Usage: python -m kumc_ehr.tasks --config configs/default.yaml
"""
import glob
import os

import numpy as np
import pandas as pd
import yaml

from .common import DOMAIN_ID, base_parser, dump_json, get_logger, load_config, work
from .store import Store


def load_tasks(cfg):
    with open(cfg['tasks_file']) as f:
        return yaml.safe_load(f)


def eval_sets(tk):
    """{name: {'train': [sites], 'test': [sites]}}; a tasks file without eval_sets = one set 'external'
    that trains and tests on all task sites."""
    es = tk.get('eval_sets') or {'external': {'train': list(tk['sites']), 'test': list(tk['sites'])}}
    for name, e in es.items():
        bad = set(e['train']) | set(e['test'])
        assert bad <= set(tk['sites']), f'eval set {name}: sites {bad - set(tk["sites"])} not in tasks sites'
    return es


def probe_suffix(name):
    """Output-dir suffix of an eval set: 'external' keeps the original names (probe_mean_selected ...)."""
    return '' if name == 'external' else f'_{name}'


def onsets(cfg, tk, sites):
    """(site, person_id, task) -> first day of any of the task's concept ids (condition domain)."""
    c2t = {}
    for t, ids in tk['targets'].items():
        for c in ids:
            c2t.setdefault(int(c), []).append(t)
    rows = []
    for site in sites:
        for p in sorted(glob.glob(work(cfg, 'events', site, 'shard_*.parquet'))):
            ev = pd.read_parquet(p, columns=['person_id', 'day', 'domain', 'concept_id'])
            ev = ev[(ev['domain'] == DOMAIN_ID['condition']) & ev['concept_id'].isin(list(c2t))]
            if len(ev):
                g = ev.groupby(['person_id', 'concept_id'])['day'].min().reset_index()
                g['site'] = site
                rows.append(g)
    if not rows:
        return {}
    g = pd.concat(rows)
    out = {}
    for (site, pid, c, day) in zip(g['site'], g['person_id'], g['concept_id'], g['day']):
        for t in c2t[int(c)]:
            k = (site, int(pid), t)
            out[k] = min(out.get(k, 1 << 40), int(day))
    return out


def visits_of(p):
    """-> arrays (start, end) of the patient's real visits in chronological order."""
    real = p['vreal'] == 1
    vis, day = p['vis'][real], p['day'][real]
    if len(vis) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    uv, inv = np.unique(vis, return_inverse=True)
    nv = len(uv)
    start = np.full(nv, np.iinfo(np.int64).max)
    end = np.full(nv, np.iinfo(np.int64).min)
    np.minimum.at(start, inv, day.astype(np.int64))
    np.maximum.at(end, inv, day.astype(np.int64))
    order = np.lexsort((uv, end, start))
    return start[order], end[order]


def main():
    a = base_parser(__doc__).parse_args()
    cfg = load_config(a.config)
    log = get_logger('tasks', cfg)
    tk = load_tasks(cfg)
    H, tasks = int(tk['horizon_days']), list(tk['targets'])
    global FIRST_PRED, FOLLOWUP, POS_NEEDS_FU, NORMAL_OF_POS
    FIRST_PRED = int(tk.get('first_pred_visit', 2))
    FOLLOWUP = tk.get('followup_on', 'event')
    POS_NEEDS_FU = bool(tk.get('positive_needs_followup', False))
    NORMAL_OF_POS = tk.get('normal_of_positive', 'exclude') == 'negative'
    assert FIRST_PRED >= 2 and FOLLOWUP in ('visit', 'event'), (FIRST_PRED, FOLLOWUP)
    assert FIRST_PRED <= int(tk['min_visits']), 'first_pred_visit > min_visits'
    pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'))
    pt = pt[pt.site.isin(tk['sites'])]
    ons = onsets(cfg, tk, tk['sites'])
    st = Store(cfg, 'atomic')
    rows = []
    n_elig = 0
    for r in pt.itertuples(index=False):
        p = st.get(r.pidx, keys=('day', 'vis', 'vreal'))
        start, end = visits_of(p)
        if len(start) < tk['min_visits']:
            continue
        n_elig += 1
        last = int(p['day'].max())
        rng = np.random.default_rng([int(tk['seed']), int(r.pidx)])
        inside = ((start[None, :] <= end[:, None]) & (end[None, :] > end[:, None])).any(1)
        k = FIRST_PRED - 1                             # 0-based index of the first possible prediction visit
        if len(end) <= k:
            continue
        cand = np.nonzero((np.arange(len(end)) >= k) & (end > end[k - 1]) & ~inside)[0]
        if len(cand) == 0:
            continue
        samples = {}                                   # pred visit index -> {task: label}
        normal = cand[end[cand] + H <= (start.max() if FOLLOWUP == 'visit' else last)]
        ni = int(rng.choice(normal)) if len(normal) else None
        if ni is None and POS_NEEDS_FU:
            continue                                   # no follow-up -> neither negatives nor positives
        if ni is not None:
            samples[ni] = {}
        for t in tasks:
            o = ons.get((r.site, int(r.person_id), t))
            pos = cand[(end[cand] >= o - H) & (end[cand] < o)] if o is not None else cand[:0]
            i = None
            if len(pos):
                i = int(rng.choice(pos))
                samples.setdefault(i, {})[t] = 1.0
            if ni is None or ni == i:
                continue
            if i is not None and not NORMAL_OF_POS:
                samples[ni][t] = np.nan              # one labelled sample per patient and task
            elif o is None or o > end[ni] + H:
                samples[ni][t] = 0.0                 # never coded, or onset more than a horizon later
            else:
                samples[ni][t] = np.nan              # code on/before pred_day + horizon: prevalent / in-window
        for i, lab in samples.items():
            labs = {t: lab.get(t, np.nan) for t in tasks}        # a positive-only row labels only its task(s)
            pd_ = int(end[i])
            rows.append(dict(pidx=int(r.pidx), site=r.site, person_id=int(r.person_id), split=r.split,
                             pred_day=pd_, pred_visit=int(i), n_visits_before=int((end <= pd_).sum()),
                             age=float((pd_ - int(r.birth_day)) / 365.25), gender_tok=int(r.gender_tok),
                             obs_days=int(pd_ - start[0]), followup_days=int(last - pd_),
                             is_normal=bool(ni is not None and i == ni),
                             **{f't_{t}': v for t, v in labs.items()}))
    s = pd.DataFrame(rows)
    s = s.sort_values(['site', 'pidx', 'pred_day']).reset_index(drop=True)
    s.insert(0, 'sample', np.arange(len(s)))
    out = work(cfg, 'tasks', 'samples.parquet', mkdir=True)
    s.to_parquet(out, index=False)
    cat = []
    for t in tasks:
        c = f't_{t}'
        for site in tk['sites']:
            for sp in ('train', 'test'):
                x = s.loc[(s.site == site) & (s.split == sp) & s[c].notna(), c]
                cat.append({'task': t, 'site': site, 'split': sp, 'n': int(len(x)), 'pos': int(x.sum()),
                            'prevalence': float(x.mean()) if len(x) else float('nan')})
    cat = pd.DataFrame(cat)
    cat.to_csv(work(cfg, 'tasks', 'task_counts.csv'), index=False)
    dump_json({'eligible_patients': n_elig, 'samples': len(s), 'horizon_days': H, 'sites': tk['sites'],
               'eval_sets': eval_sets(tk), 'tasks_file': cfg['tasks_file'],
               'sampling': {'first_pred_visit': FIRST_PRED, 'followup_on': FOLLOWUP,
                            'positive_needs_followup': POS_NEEDS_FU,
                            'normal_of_positive': 'negative' if NORMAL_OF_POS else 'exclude'}}, work(cfg, 'tasks', 'meta.json'))
    log.info(f'{len(s)} samples from {n_elig} eligible patients -> {out}\n{cat.to_string()}')


if __name__ == '__main__':
    main()
