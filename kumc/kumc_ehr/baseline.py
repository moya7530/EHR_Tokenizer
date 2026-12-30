"""No-pretraining reference: L2 logistic regression on bag-of-codes counts of the model input.

features   = log1p(count of each token id) in a downstream cache row (default the atomic cache = exactly the
             tokens the element models see: the most recent max_len tokens; special tokens dropped).
             A token is one (visit, day, domain, code) group occurrence, so the count = number of groups with the code.
model      = sklearn LogisticRegression(liblinear, class_weight='balanced'); C chosen on validation AUPRC from
             --Cs; same train / validation / test split and skip rules as probe.py (task_split, min_train_pos),
             one fit per distinct train-site set, applied to every eval set with those train sites.
output     = <run_root>/baseline_counts/probe_counts_lr[_<set>]/{<task>.json, <task>_probs.npz, _skipped.json}
             (probe.py layout; probs [1, n]) -> compare.py arm 'counts=<run_root>/baseline_counts::probe_counts_lr'

Usage: python -m kumc_ehr.baseline --config C [--cache atomic] [--workers 8] [--tasks ...] [--eval_sets ...]
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .common import SPECIAL_TOKENS, base_parser, dump_json, load_config, root, work
from .probe import task_split
from .tasks import eval_sets as get_eval_sets, load_tasks, probe_suffix

G = {}


def features(cfg, cache, chunk=50000):
    c = work(cfg, 'cache', cache)
    ids = np.load(f'{c}/ids.npy', mmap_mode='r')
    length = np.load(f'{c}/length.npy').astype(np.int64)
    n, V = len(length), int(ids.max()) + 1
    parts = []
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        x = np.asarray(ids[a:b], dtype=np.int64)
        mask = (np.arange(x.shape[1])[None] < length[a:b, None]) & (x >= len(SPECIAL_TOKENS))
        r, col = np.nonzero(mask)
        m = sp.csr_matrix((np.ones(len(r), np.float32), (r, x[r, col])), shape=(b - a, V))
        m.sum_duplicates()
        parts.append(m)
    X = sp.vstack(parts).tocsr()
    X.data = np.log1p(X.data)
    return X


def fit_task(job):
    task, train_sites, names = job
    X, s, tk, pc, es, Cs = G['X'], G['s'], G['tk'], G['pc'], G['es'], G['Cs']
    col = f't_{task}'
    tr, va, _ = task_split(s, col, pc['val_ratio'], pc['split_seed'], train_sites=list(train_sites))
    npos_tr = int(tr[col].sum() + va[col].sum())
    tests, skipped = {}, {}
    for name in names:
        te = task_split(s, col, pc['val_ratio'], pc['split_seed'], test_sites=es[name]['test'])[2]
        if npos_tr < tk['min_train_pos'] or va[col].nunique() < 2:
            skipped[name] = {'train_pos': npos_tr, 'test_pos': int(te[col].sum()), 'reason': 'min_train_pos or one class in validation'}
        elif te[col].nunique() < 2:
            skipped[name] = {'train_pos': npos_tr, 'test_pos': int(te[col].sum()), 'reason': 'one class in test'}
        else:
            tests[name] = te
    if not tests:
        return task, {}, skipped
    rows = lambda d: X[d['sample'].to_numpy()]
    Xtr, ytr, Xva, yva = rows(tr), tr[col].to_numpy().astype(int), rows(va), va[col].to_numpy().astype(int)
    t0 = time.time()
    best = (-1.0, None, None)
    for C in Cs:
        m = LogisticRegression(C=C, solver='liblinear', class_weight='balanced', max_iter=200).fit(Xtr, ytr)
        v = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        if v > best[0]:
            best = (v, C, m)
    val_ap, C, m = best
    out = {}
    for name, te in tests.items():
        y = te[col].to_numpy().astype(int)
        p = m.predict_proba(rows(te))[:, 1].astype(np.float32)
        out[name] = {'te': te[['sample', 'pidx']].copy(), 'y': y, 'p': p,
                     'res': {'task': task, 'model': 'logistic regression on log1p bag-of-codes counts', 'cache': G['cache'],
                             'C': C, 'Cs': list(Cs), 'val_AUPRC': float(val_ap), 'eval_set': name,
                             'train_sites': list(train_sites), 'test_sites': list(es[name]['test']),
                             'n': {'train': len(tr), 'val': len(va), 'test': len(te), 'train_pos': int(ytr.sum()),
                                   'test_pos': int(y.sum()), 'test_patients': int(te.pidx.nunique()),
                                   'test_prevalence': float(y.mean())},
                             'AUROC': {'mean': float(roc_auc_score(y, p))}, 'AUPRC': {'mean': float(average_precision_score(y, p))},
                             'Brier': {'mean': float(brier_score_loss(y, p))}, 'minutes': round((time.time() - t0) / 60, 1)}}
    return task, out, skipped


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--cache', default='atomic')
    ap.add_argument('--Cs', type=float, nargs='*', default=[0.01, 0.1, 1.0])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tasks', nargs='*', default=None)
    ap.add_argument('--eval_sets', nargs='*', default=None)
    ap.add_argument('--out', default=None, help='default <run_root>/baseline_counts')
    a = ap.parse_args()
    cfg = load_config(a.config)
    tk = load_tasks(cfg)
    es = {k: v for k, v in get_eval_sets(tk).items() if a.eval_sets is None or k in a.eval_sets}
    s = pd.read_parquet(work(cfg, 'tasks', 'samples.parquet'))
    t0 = time.time()
    X = features(cfg, a.cache)
    assert X.shape[0] == len(s), 'cache rows != samples'
    print(f'features {X.shape} nnz {X.nnz} ({(time.time()-t0)/60:.1f} min)', flush=True)
    G.update(X=X, s=s, tk=tk, pc=cfg['probe'], es=es, Cs=a.Cs, cache=a.cache)
    out_root = a.out or os.path.join(root(cfg, 'run_root'), 'baseline_counts')
    outs = {n: os.path.join(out_root, 'probe_counts_lr' + probe_suffix(n)) for n in es}
    for d in outs.values():
        os.makedirs(d, exist_ok=True)
    groups = {}
    for name, e in es.items():
        groups.setdefault(tuple(sorted(e['train'])), []).append(name)
    jobs = [(t, ts, names) for ts, names in groups.items() for t in (a.tasks or list(tk['targets']))]
    skipped = {n: {} for n in es}
    with ProcessPoolExecutor(a.workers) as ex:            # fork: workers share X / s copy-on-write
        for task, out, sk in ex.map(fit_task, jobs):
            for n, v in sk.items():
                skipped[n][task] = v
            for n, r in out.items():
                dump_json(r['res'], os.path.join(outs[n], f'{task}.json'))
                np.savez_compressed(os.path.join(outs[n], f'{task}_probs.npz'), sample=r['te']['sample'].to_numpy(),
                                    pidx=r['te']['pidx'].to_numpy(), y=r['y'], probs=r['p'][None])
                print(f"{n:9s} {task:28s} AUPRC {r['res']['AUPRC']['mean']:.4f} | AUROC {r['res']['AUROC']['mean']:.4f} "
                      f"| C {r['res']['C']} ({r['res']['minutes']} min)", flush=True)
    for n in es:
        dump_json(skipped[n], os.path.join(outs[n], '_skipped.json'))
    dump_json({'cache': a.cache, 'Cs': a.Cs, 'n_features': int(X.shape[1]), 'minutes': round((time.time() - t0) / 60, 1)},
              os.path.join(out_root, 'meta.json'))
    print(f'done -> {out_root} ({(time.time()-t0)/60:.1f} min)')


if __name__ == '__main__':
    main()
