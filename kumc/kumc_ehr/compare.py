"""Step 13 — paired patient-level bootstrap between arms.

Every run group 'name=emb1,emb2,...' (embedding dirs of different pretraining seeds) is scored as
mean over pretraining seeds of the mean over probe seeds. One set of 1,000 patient resamples is drawn
over ALL test patients of the probe's test sites (eval set) and shared by every task and arm, so per-task deltas and the
task-averaged delta (mean over tasks, main-text tasks by default) are paired and patient-clustered.

Also reported: task means within test-prevalence bins (bins via --bins),
AUROC deltas, relative deltas ((arm - ref) / ref, AUPRC and AUROC) and the AUROC shortfall removed
((arm - ref) / (1 - ref)), each with the paired bootstrap CI; resamples are scored in chunks (--boot_chunk).
The resample weights of a task are built once.
--matched scores every task on its matched-negative test set only (kumc_ehr.matched, the set of
the probe's test sites, config matched.ratio): the probes are unchanged, only the evaluation samples change, and the
paired patient bootstrap gives the CI. (Probes retrained on matched negatives are ordinary probe dirs, *_matched.)

Usage:
  python -m kumc_ehr.compare --config C --probe probe_mean_selected --ref element \
     --runs element=<run_root>/our_atomic_s42/emb/atomic,<...s1>,<...s2> ehr=<...> bpe=<...> --out table_main_selected.json
  a run dir written as <dir>::<probe dir> uses that probe dir instead of --probe (e.g. the count baseline:
  counts=<run_root>/baseline_counts::probe_counts_lr)
  (relative --out -> <result_root>/compare/; a .csv with the same name is written next to it)
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from .common import base_parser, dump_json, load_config, work
from .fastmetrics import weighted_auc_ap
from .matched import matched_ratio, matched_samples
from .tasks import load_tasks

BOOT_SEED = 20261123


def _ci(point, b):
    b = b[~np.isnan(b)]
    return {'mean': float(point), 'ci_low': float(np.percentile(b, 2.5)), 'ci_high': float(np.percentile(b, 97.5)),
            'p_le_0': float((b <= 0).mean())}


def contrasts(pt, pt_ref, bt, bt_ref):
    """arm vs reference, point + paired bootstrap CI: delta_<m> (arm - ref), rel_<m> ((arm - ref) / ref) for
    AUPRC and AUROC, and err_AUROC ((arm - ref) / (1 - ref) = share of the reference's AUROC shortfall removed;
). A task mean contrasts the task-mean metrics (rel = ratio of means)."""
    out = {}
    for m in ('AUPRC', 'AUROC'):
        d, db = pt[m] - pt_ref[m], bt[m] - bt_ref[m]
        out[f'delta_{m}'] = _ci(d, db)
        with np.errstate(divide='ignore', invalid='ignore'):
            out[f'rel_{m}'] = _ci(d / pt_ref[m], db / bt_ref[m])
            if m == 'AUROC':
                out['err_AUROC'] = _ci(d / (1 - pt_ref[m]), db / (1 - bt_ref[m]))
    return out


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--probe', default='probe_mean_selected')
    ap.add_argument('--tasks', nargs='*', default=None, help='default: tasks probed in every run')
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--boot_chunk', type=int, default=200, help='resamples per GPU batch (memory)')
    ap.add_argument('--bins', type=float, nargs='*', default=[0.01, 0.05], help='test-prevalence cut points')
    ap.add_argument('--matched', action='store_true', help='evaluate on the matched-negative test sets only')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=None, help='json path; a bare/relative name goes to <result_root>/compare/ '
                    '(default: cmp_<probe>_ref-<ref>.json)')
    a = ap.parse_args()
    cfg = load_config(a.config)
    tk = load_tasks(cfg)
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    runs = {r.split('=', 1)[0]: r.split('=', 1)[1].split(',') for r in a.runs}
    if a.out is None:
        a.out = f'cmp_{a.probe}_ref-{a.ref}.json'
    if not os.path.isabs(a.out):
        a.out = work(cfg, 'compare', a.out)
    assert a.ref in runs
    # a run dir may name its own probe dir as <dir>::<probe dir> (the count baseline, probe_counts_lr*)
    pdir = lambda d: os.path.join(*d.split('::', 1)) if '::' in d else os.path.join(d, a.probe)
    avail = None
    for dirs in runs.values():
        for d in dirs:
            have = {f[:-10] for f in os.listdir(pdir(d)) if f.endswith('_probs.npz')}
            avail = have if avail is None else avail & have
    tasks = [t for t in (a.tasks or list(tk['targets'])) if t in avail]
    main_tasks = [t for t in tasks if t not in set(tk.get('not_in_main_text') or [])]

    # bootstrap population = every test patient of the probe's test sites (eval set; = all test patients for
    # 'external', whose samples are all Ansan) — read off the test samples the probe was evaluated on
    s = pd.read_parquet(work(cfg, 'tasks', 'samples.parquet'), columns=['pidx', 'site', 'split'])
    z0 = np.load(os.path.join(pdir(next(iter(runs.values()))[0]), f'{tasks[0]}_probs.npz'))
    test_sites = sorted(s.loc[s.pidx.isin(z0['pidx']), 'site'].unique())
    test_p = np.unique(s.loc[(s.split == 'test') & s.site.isin(test_sites), 'pidx'])
    rng = np.random.RandomState(BOOT_SEED)
    counts = np.stack([np.bincount(rng.randint(0, len(test_p), len(test_p)), minlength=len(test_p))
                       for _ in range(a.n_boot)]).astype(np.float32)              # [B, n_patients]

    res, boots, point = {}, {}, {}
    for t in tasks:
        ref = None
        P = {}
        for name, dirs in runs.items():
            ps = []
            for d in dirs:
                z = np.load(os.path.join(pdir(d), f'{t}_probs.npz'))
                if ref is None:
                    ref = z
                assert (z['sample'] == ref['sample']).all(), f'{d}/{t}: test samples differ'
                ps.append(z['probs'])
            P[name] = ps
        if a.matched:                                   # same probes, matched-negative test samples only
            m = np.isin(ref['sample'], matched_samples(cfg, t, 'test', test_sites))
            ref = {k: ref[k][m] for k in ('sample', 'pidx', 'y')}
            P = {name: [pp[:, m] for pp in ps] for name, ps in P.items()}
        y = torch.as_tensor(ref['y'], device=dev)
        col = np.searchsorted(test_p, ref['pidx'])
        assert (test_p[np.minimum(col, len(test_p) - 1)] == ref['pidx']).all(), f'{t}: test patients outside {test_sites}'
        W1 = torch.ones((1, len(col)), device=dev)
        # resample weights built once per task
        Wc = [torch.as_tensor(counts[c0:c0 + a.boot_chunk, col], device=dev) for c0 in range(0, a.n_boot, a.boot_chunk)]
        res[t] = {'_n_test': int(len(col)), '_test_pos': int(ref['y'].sum()), '_prevalence': float(ref['y'].mean())}
        for name, ps in P.items():
            auc_b, ap_b, auc_p, ap_p = 0, 0, 0, 0
            k = 0
            for pp in ps:
                for p in pp:
                    pt = torch.as_tensor(p, device=dev)
                    au, apv = [], []
                    for W in Wc:                                    # resamples in chunks (GPU memory)
                        b_auc, b_ap = weighted_auc_ap(y, pt, W)
                        au.append(b_auc); apv.append(b_ap)
                    au, apv = torch.cat(au), torch.cat(apv)
                    a1, p1 = weighted_auc_ap(y, pt, W1)
                    auc_b, ap_b = auc_b + au, ap_b + apv
                    auc_p, ap_p = auc_p + a1, ap_p + p1
                    k += 1
            boots[(t, name)] = {'AUROC': (auc_b / k).cpu().numpy(), 'AUPRC': (ap_b / k).cpu().numpy()}
            point[(t, name)] = {'AUROC': float(auc_p / k), 'AUPRC': float(ap_p / k)}
        for name in runs:
            row = {'point': point[(t, name)]}
            if name != a.ref:
                row.update(contrasts(point[(t, name)], point[(t, a.ref)], boots[(t, name)], boots[(t, a.ref)]))
            res[t][name] = row

    def avg(group, label):
        out = {'tasks': group}
        mean_pt = lambda name: {m: float(np.mean([point[(t, name)][m] for t in group])) for m in ('AUPRC', 'AUROC')}
        mean_bt = lambda name: {m: np.nanmean([boots[(t, name)][m] for t in group], axis=0) for m in ('AUPRC', 'AUROC')}
        for name in runs:
            row = mean_pt(name)
            if name != a.ref:
                row.update(contrasts(row, mean_pt(a.ref), mean_bt(name), mean_bt(a.ref)))
            out[name] = row
        res[label] = out

    avg(main_tasks, '_mean_main')
    avg(tasks, '_mean_all')
    edges = [0.0] + list(a.bins) + [1.01]
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = [t for t in main_tasks if lo <= res[t]['_prevalence'] < hi]
        if g:
            avg(g, f'_mean_prev_{lo:g}_{hi:g}')
    res['_meta'] = {'format': 2, 'probe': a.probe, 'ref': a.ref, 'runs': runs, 'n_boot': a.n_boot, 'boot_seed': BOOT_SEED,
                    'n_test_patients': int(len(test_p)), 'test_sites': test_sites, 'bins': a.bins,
                    'matched_eval': matched_ratio(cfg) if a.matched else None}
    dump_json(res, a.out)
    rows = []
    cell = lambda d, f=1: f"{f * d['mean']:+.4f} [{f * d['ci_low']:+.4f},{f * d['ci_high']:+.4f}]" if d else ''
    for t in tasks + [k for k in res if k.startswith('_mean')]:
        for name in runs:
            r = res[t][name]
            pt = r['point'] if 'point' in r else r
            d = r.get('delta_AUPRC')
            rows.append({'task': t, 'arm': name, 'AUPRC': pt['AUPRC'], 'AUROC': pt['AUROC'],
                         'dAUPRC': d['mean'] if d else np.nan, 'dAUPRC_CI': cell(d),
                         'dAUROC': r['delta_AUROC']['mean'] if d else np.nan, 'dAUROC_CI': cell(r.get('delta_AUROC')),
                         'relAUPRC_pct_CI': cell(r.get('rel_AUPRC'), 100), 'relAUROC_pct_CI': cell(r.get('rel_AUROC'), 100),
                         'errAUROC_pct_CI': cell(r.get('err_AUROC'), 100)})
    df = pd.DataFrame(rows)
    df.to_csv(a.out.replace('.json', '.csv'), index=False)
    with pd.option_context('display.max_rows', 500, 'display.width', 200):
        print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
