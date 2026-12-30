"""Paired patient-level bootstrap between arms.

Task 'phenotype': macro AUPRC / AUROC over the 25 labels (fastmetrics.macro_boot, same resamples).
For every task, the difference (B - A) of the seed-mean AUPRC / AUROC is computed on the same
1,000 patient-level resamples (probe.boot_weights, fixed seed) for every pair of runs.
Runs can be grouped: `name=dir1,dir2,...` averages the metric over pretraining seeds first
(each resample: mean over pretraining seeds of the mean over probe seeds).

Usage:
  python -m ehrfm.downstream.compare --runs element=<dir_s42>,<dir_s1> ehr=<dir_s42>,<dir_s1> --ref element --out cmp.json
"""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .fastmetrics import macro_boot
from .probe import TASKS, boot_weights

METRICS = {'AUPRC': average_precision_score, 'AUROC': roc_auc_score}
PROBE = 'probe_mean'     # probe output subdirectory (--probe_dir)


def load(dirs, task):
    probs, ref = [], None
    for d in dirs:
        z = np.load(f'{d}/{PROBE}/{task}_probs.npz')
        if ref is None:
            ref = z
        assert (z['sample'] == ref['sample']).all(), f'{d}: test samples differ'
        probs.append(z['probs'])
    return ref['y'], ref['subject_id'], probs          # probs: list over pretrain seeds of [probe seeds, n]


def score(y, probs, w=None):
    keep = slice(None) if w is None else (w > 0)
    ww = None if w is None else w[keep]
    return {k: float(np.mean([np.mean([f(y[keep], p[keep], sample_weight=ww) for p in P]) for P in probs]))
            for k, f in METRICS.items()}


def pheno_point(y, probs):
    return {'AUPRC': float(np.mean([np.mean([average_precision_score(y, p, average='macro') for p in P]) for P in probs])),
            'AUROC': float(np.mean([np.mean([roc_auc_score(y, p, average='macro') for p in P]) for P in probs]))}


def pheno_boots(y, subj, probs, n_boot, dev):
    """macro metrics on the same patient-level resamples for every run (fixed boot_weights seed)."""
    per = [macro_boot(y, P, boot_weights(subj, n_boot), dev) for P in probs]     # per pretraining seed
    return {k: np.mean([b[k] for b in per], axis=0) for k in METRICS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='name=dir[,dir...]')
    ap.add_argument('--ref', required=True)
    ap.add_argument('--tasks', nargs='+', default=TASKS)
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default=None)
    ap.add_argument('--fast', action='store_true', help='binary-task bootstrap on GPU (fastmetrics)')
    ap.add_argument('--probe_dir', default='probe_mean')
    a = ap.parse_args()
    global PROBE
    PROBE = a.probe_dir
    runs = {r.split('=', 1)[0]: r.split('=', 1)[1].split(',') for r in a.runs}

    out = {}
    for task in a.tasks:
        data = {n: load(d, task) for n, d in runs.items()}
        y, subj, _ = data[a.ref]
        if task == 'phenotype':
            point = {n: pheno_point(y, P) for n, (_, _, P) in data.items()}
            boots = {n: pheno_boots(y, subj, P, a.n_boot, a.device) for n, (_, _, P) in data.items()}
        else:
            point = {n: score(y, P) for n, (_, _, P) in data.items()}
            boots = {n: {k: [] for k in METRICS} for n in runs}
            if a.fast:
                W = list(boot_weights(subj, a.n_boot))
                for n, (_, _, P) in data.items():
                    per = [macro_boot(y[:, None], np.asarray(Pp)[..., None], W, a.device) for Pp in P]
                    boots[n] = {k: np.mean([b[k] for b in per], axis=0) for k in METRICS}
            for w in ([] if a.fast else boot_weights(subj, a.n_boot)):
                if y[w > 0].min() == y[w > 0].max():
                    continue
                for n, (_, _, P) in data.items():
                    for k, v in score(y, P, w).items():
                        boots[n][k].append(v)
        out[task] = {'_n_test': int(len(y)), '_n_patients': int(len(np.unique(subj)))}
        for n in runs:
            row = {'point': point[n]}
            if n != a.ref:
                for k in METRICS:
                    dlt = np.array(boots[n][k]) - np.array(boots[a.ref][k])
                    dlt = dlt[~np.isnan(dlt)]
                    row[f'delta_{k}'] = {'mean': point[n][k] - point[a.ref][k],
                                         'ci_low': float(np.percentile(dlt, 2.5)),
                                         'ci_high': float(np.percentile(dlt, 97.5)),
                                         'p_le_0': float((dlt <= 0).mean())}
            out[task][n] = row
            msg = f"{task:12s} {n:12s} AUPRC {point[n]['AUPRC']:.4f}  AUROC {point[n]['AUROC']:.4f}"
            if n != a.ref:
                d = row['delta_AUPRC']
                msg += f"  dAUPRC {d['mean']:+.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}]"
            print(msg, flush=True)
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
