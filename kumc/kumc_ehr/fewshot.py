"""Few-shot probing on frozen embeddings.

  shots      = k positives + k negatives per task, k in config fewshot.ks (2 ... 1024), drawn from the probe-fit
               samples (train + validation patients of the eval set's train sites, the main probe's split);
               fewshot.draws draws per k. A draw depends only on (task, k, draw) and the sample table, so every
               arm and seed sees the same examples (paired). k is skipped when the fit set has fewer than k
               positives or negatives.
  classifier = StandardScaler + L2 logistic regression (EHRSHOT style); C from fewshot.Cs by stratified
               min(5, k)-fold CV inside the k-shot set (AUROC)
  evaluation = the whole test set of the eval set (natural prevalence): AUROC, AUPRC
  input      = fewshot.pool embedding (mean = emb_mean.npy, cls = emb.npy, concat = [mean ; cls] as
               probe --pool concat; main = the backbone's probe.main_pool)
Output: <emb>/fewshot_lr[_<set>]/results.json (mean; fewshot_<pool>_lr[_<set>] for cls / concat)  {task: {k: [{draw, AUROC, AUPRC, C}, ...]}}  (+ meta)
Eval sets whose results.json is newer than the embeddings are kept

Usage: python -m kumc_ehr.fewshot --config C --emb <run>/emb/<cache> [--workers 8] [--eval_sets external] [--tasks ...]
"""
import os
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .common import base_parser, dump_json, fewshot_dir, load_config, load_json, main_pool, work
from .probe import task_split
from .tasks import eval_sets as get_eval_sets, load_tasks, probe_suffix

G = {}


class Emb:
    """row lookup over the embedding map(s) of a pooling. concat = [mean ; CLS / last token] in the order of
    probe.py --pool concat; mean / cls return the rows of their one file unchanged."""
    FILES = {'mean': ['emb_mean.npy'], 'cls': ['emb.npy'], 'concat': ['emb_mean.npy', 'emb.npy']}

    def __init__(self, emb_dir, pool):
        assert pool in self.FILES, f'unknown pooling {pool!r} (mean / cls / concat)'
        self.arrs = [np.load(os.path.join(emb_dir, f), mmap_mode='r') for f in self.FILES[pool]]
        assert len({len(a) for a in self.arrs}) == 1, 'embedding files differ in rows'

    def __len__(self):
        return len(self.arrs[0])

    def __getitem__(self, i):
        return np.concatenate([np.asarray(a[i], dtype=np.float32) for a in self.arrs], 1)


def draw_idx(fit, col, task, k, draw):
    rng = np.random.RandomState(zlib.crc32(f'{task}|{k}|{draw}'.encode()) % (2 ** 31))
    pos = np.sort(fit.loc[fit[col] == 1, 'sample'].to_numpy())
    neg = np.sort(fit.loc[fit[col] == 0, 'sample'].to_numpy())
    return np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])


def run_task(job):
    task, train_sites, names = job
    s, fc, pc, es, emb = G['s'], G['fc'], G['pc'], G['es'], G['emb']
    col = f't_{task}'
    tr, va, _ = task_split(s, col, pc['val_ratio'], pc['split_seed'], train_sites=list(train_sites))
    fit = pd.concat([tr, va])
    npos, nneg = int((fit[col] == 1).sum()), int((fit[col] == 0).sum())
    tests = {}
    for n in names:
        te = task_split(s, col, pc['val_ratio'], pc['split_seed'], test_sites=es[n]['test'])[2]
        if te[col].nunique() == 2:
            tests[n] = (np.asarray(emb[te['sample'].to_numpy()], dtype=np.float32), te[col].to_numpy().astype(int))
    out = {n: {} for n in tests}
    if not tests:
        return task, out
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    with threadpool_limits(1):                     # one BLAS thread per worker (workers x threads <= cores)
        _shots(task, fit, col, npos, nneg, tests, out, fc, emb)
    return task, out


def _shots(task, fit, col, npos, nneg, tests, out, fc, emb):
    for k in fc['ks']:
        if k > npos or k > nneg:
            continue
        for d in range(fc['draws']):
            idx = draw_idx(fit, col, task, k, d)
            X = np.asarray(emb[idx], dtype=np.float32)
            y = np.r_[np.ones(k, int), np.zeros(k, int)]
            cv = StratifiedKFold(min(5, k), shuffle=True, random_state=0)
            gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                              {'logisticregression__C': fc['Cs']}, cv=cv, scoring='roc_auc', n_jobs=1).fit(X, y)
            for n, (Xte, yte) in tests.items():
                p = gs.predict_proba(Xte)[:, 1]
                out[n].setdefault(str(k), []).append({'draw': d, 'AUROC': float(roc_auc_score(yte, p)),
                                                      'AUPRC': float(average_precision_score(yte, p)),
                                                      'C': float(gs.best_params_['logisticregression__C'])})


def fewshot_pool(cfg, emb_dir):
    """fewshot.pool, 'main' = the backbone's main pooling (embedding meta.json)."""
    p = cfg['fewshot'].get('pool', 'mean')
    return main_pool(cfg, load_json(os.path.join(emb_dir, 'meta.json'))['backbone']) if p == 'main' else p


def done(emb_dir, names, pool='mean'):
    meta = os.path.join(emb_dir, 'meta.json')
    return all(os.path.isfile(f := os.path.join(emb_dir, fewshot_dir(pool) + probe_suffix(n), 'results.json'))
               and os.path.getmtime(f) > os.path.getmtime(meta) for n in names)


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--emb', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--eval_sets', nargs='*', default=None, help='default: config fewshot.eval_sets')
    ap.add_argument('--tasks', nargs='*', default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    fc = cfg['fewshot']
    tk = load_tasks(cfg)
    want = a.eval_sets or fc['eval_sets']
    es = {k: v for k, v in get_eval_sets(tk).items() if k in want}
    pool = fewshot_pool(cfg, a.emb)
    if done(a.emb, es, pool):
        print(f'[skip] few-shot done ({pool}): {a.emb}')
        return
    es = {k: v for k, v in es.items() if not done(a.emb, [k], pool)}     # only the missing eval sets
    print(f'eval sets to compute: {list(es)} (pool {pool})', flush=True)
    s = pd.read_parquet(work(cfg, 'tasks', 'samples.parquet'))
    emb = Emb(a.emb, pool)
    assert len(emb) == len(s), 'embedding rows != samples'
    G.update(s=s, fc=fc, pc=cfg['probe'], es=es, emb=emb)
    groups = {}
    for name, e in es.items():
        groups.setdefault(tuple(sorted(e['train'])), []).append(name)
    jobs = [(t, ts, names) for ts, names in groups.items() for t in (a.tasks or list(tk['targets']))]
    res = {n: {} for n in es}
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:            # fork: workers share the samples / embedding map
        for task, out in ex.map(run_task, jobs):
            for n, r in out.items():
                res[n][task] = r
            print(f"{task:28s} " + ' | '.join(f"{n} k={max(map(int, r), default='-')}" for n, r in out.items()) +
                  f' ({(time.time()-t0)/60:.1f} min)', flush=True)
    for n in es:
        d = os.path.join(a.emb, fewshot_dir(pool) + probe_suffix(n))
        os.makedirs(d, exist_ok=True)
        dump_json({'_meta': {'ks': fc['ks'], 'draws': fc['draws'], 'Cs': fc['Cs'], 'pool': pool, 'eval_set': n,
                             'emb': os.path.abspath(a.emb), 'minutes': round((time.time() - t0) / 60, 1)},
                   **res[n]}, os.path.join(d, 'results.json'))
    print(f'done -> {a.emb}/{fewshot_dir(pool)}* ({(time.time()-t0)/60:.1f} min)')


if __name__ == '__main__':
    main()
