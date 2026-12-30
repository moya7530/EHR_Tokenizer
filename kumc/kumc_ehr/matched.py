"""Matched-negative sample sets.

Rule: inside one pool of samples (a task's labelled samples of
one split and one site set) every positive gets up to `ratio` negatives of the same sex that are nearest on
z-scored (age, visits before the prediction point, observation length), without replacement, never from the
positive's own patient; positives are visited in one shuffled order (RandomState(seed)); a positive with no
negative left is dropped; ties are broken by the sample order. z-scores use the pool's own mean / SD.

Used for the test pool (compare --matched) and the TRAIN pool (probe retraining, kumc_ehr.probe --matched).
Fast exact implementation: per sex a KD-tree over the negatives that are still unused (rebuilt every `chunk` positives);
the k nearest candidates are re-ranked with the original distance formula and index tie-break, and only
candidates strictly inside the k-th distance are trusted (every negative closer than that is in the list); when
fewer than `ratio` usable ones remain, k is enlarged up to all negatives. `match_reference` is the original
O(positives x negatives) loop; `--check` compares the two.

Sets are cached once per (ratio, split, site set, task) and shared by every arm and backbone:
  <work_root>/tasks/matched_r<ratio>/<split>_<SITE+SITE>/<task>.npy   sorted sample ids (positives + their negatives)
  .../<task>.json   counts and build time;  .../<task>.npy.lock   build lock (concurrent probes wait, never rebuild)
A set older than samples.parquet is rebuilt.

Usage: python -m kumc_ehr.matched --config C [--workers 8] [--ratio 4] [--force] [--check [--check_max 2e9]]
       builds every set the eval sets need (train: the eval sets' train sites; test: their test sites) x tasks.
"""
import fcntl
import os
import time

import numpy as np
import pandas as pd

from .common import base_parser, dump_json, load_config, load_json, work
from .tasks import eval_sets, load_tasks

FEATS = ['age', 'n_visits_before', 'obs_days']
COLS = ['sample', 'pidx', 'site', 'split', 'gender_tok'] + FEATS


def matched_ratio(cfg, ratio=None):
    return int(ratio or (cfg.get('matched') or {}).get('ratio', 4))


def match_reference(te, col, ratio, seed=0):
    """The loop (kumc_ehr.analysis.matched_set), kept as the reference of the fast version."""
    pos, neg = te[te[col] == 1], te[te[col] == 0].copy()
    mu, sd = te[FEATS].mean(), te[FEATS].std().replace(0, 1)
    rng = np.random.RandomState(seed)
    used = np.zeros(len(neg), bool)
    keep = []
    Z = ((neg[FEATS] - mu) / sd).to_numpy()
    for _, p in pos.sample(frac=1, random_state=rng).iterrows():
        z = ((p[FEATS] - mu) / sd).to_numpy(dtype=float)
        ok = (~used) & (neg['gender_tok'].to_numpy() == p['gender_tok']) & (neg['pidx'].to_numpy() != p['pidx'])
        if ok.sum() == 0:
            continue
        dist = np.where(ok, ((Z - z) ** 2).sum(1), np.inf)
        pick = np.argsort(dist, kind='stable')[:ratio]
        pick = pick[np.isfinite(dist[pick])]
        used[pick] = True
        keep += [int(p['sample'])] + neg['sample'].to_numpy()[pick].tolist()
    return np.array(sorted(keep), dtype=np.int64)


def match(te, col, ratio, seed=0, chunk=None, k0=None, workers=1, info=None):
    """Same result as match_reference (see the module docstring). te: the pool (rows in sample order)."""
    from scipy.spatial import cKDTree
    pos, neg = te[te[col] == 1], te[te[col] == 0]
    if info is not None:
        info.update(n=int(len(te)), pos=int(len(pos)), neg=int(len(neg)), pos_dropped=0, pos_short=0, requeries=0)
    if len(pos) == 0 or len(neg) == 0:
        if info is not None:
            info['pos_dropped'] = int(len(pos))
        return np.zeros(0, np.int64)
    mu, sd = te[FEATS].mean(), te[FEATS].std().replace(0, 1)
    Zn = ((neg[FEATS] - mu) / sd).to_numpy()
    pos = pos.sample(frac=1, random_state=np.random.RandomState(seed))
    Zp = ((pos[FEATS].astype(np.float64) - mu) / sd).to_numpy()
    if not (np.isfinite(Zn).all() and np.isfinite(Zp).all()):        # KD-trees need finite coordinates
        print(f'[matched] {col}: non-finite age / visits / observation length -> reference loop (slow)', flush=True)
        return match_reference(te, col, ratio, seed)
    neg_g, neg_p, neg_s = neg['gender_tok'].to_numpy(), neg['pidx'].to_numpy(), neg['sample'].to_numpy()
    pos_g, pos_p, pos_s = pos['gender_tok'].to_numpy(), pos['pidx'].to_numpy(), pos['sample'].to_numpy()
    k0 = k0 or max(16, 8 * ratio)
    chunk = chunk or max(2048, -(-len(pos) // 8))                    # at most 8 tree rebuilds on large pools
    used = np.zeros(len(neg), bool)
    keep = []
    n_drop = n_short = n_req = 0
    for c0 in range(0, len(pos), chunk):
        c1 = min(len(pos), c0 + chunk)
        trees, first = {}, {}
        for g in np.unique(pos_g[c0:c1]):
            idx = np.nonzero((neg_g == g) & ~used)[0]                # ascending = sample order (tie-break)
            if len(idx) == 0:
                continue
            trees[g] = (cKDTree(Zn[idx], balanced_tree=False, compact_nodes=False), idx)    # fast build, exact queries
            rows = np.nonzero(pos_g[c0:c1] == g)[0] + c0
            k = min(len(idx), k0)
            j = trees[g][0].query(Zp[rows], k=np.arange(1, k + 1), workers=workers)[1]
            first.update(zip(rows.tolist(), j))
        for i in range(c0, c1):
            if pos_g[i] not in trees:                                # no negative of this sex left
                n_drop += 1
                continue
            tree, idx = trees[pos_g[i]]
            j = first[i]
            while True:
                c = idx[j]
                d2 = ((Zn[c] - Zp[i]) ** 2).sum(1)                   # the reference's distance, same arithmetic
                ok = ~used[c] & (neg_p[c] != pos_p[i])
                if len(c) < len(idx):                                # negatives beyond the k-th distance are unseen
                    ok &= d2 < d2.max() * (1 - 1e-9)
                    if ok.sum() < ratio:
                        n_req += 1
                        k = min(len(idx), 4 * len(c))
                        j = tree.query(Zp[i], k=np.arange(1, k + 1))[1]
                        continue
                break
            c, d2 = c[ok], d2[ok]
            if len(c) == 0:
                n_drop += 1
                continue
            pick = c[np.lexsort((c, d2))[:ratio]]                    # distance, then sample order
            n_short += len(pick) < ratio
            used[pick] = True
            keep += [int(pos_s[i])] + neg_s[pick].tolist()
    if info is not None:
        info.update(pos_dropped=int(n_drop), pos_short=int(n_short), requeries=int(n_req), matched=int(len(keep)),
                    matched_pos=int(len(pos) - n_drop))
    return np.array(sorted(keep), dtype=np.int64)


def pool_of(s, task, split, sites):
    """The pool a set is matched in: the task's labelled samples of one split and site set, in sample order."""
    col = f't_{task}'
    return s.loc[(s.split == split) & s.site.isin(list(sites)) & s[col].notna(), COLS + [col]]


def set_path(cfg, task, split, sites, ratio=None):
    return work(cfg, 'tasks', f'matched_r{matched_ratio(cfg, ratio)}', f"{split}_{'+'.join(sorted(sites))}", f'{task}.npy')


def _fresh(f, src):
    return os.path.isfile(f) and os.path.getmtime(f) >= os.path.getmtime(src)


def matched_samples(cfg, task, split, sites, ratio=None, s=None, force=False, workers=1):
    """Sorted sample ids of the matched set (cached; built under a file lock when missing or older than samples.parquet)."""
    ratio = matched_ratio(cfg, ratio)
    f = set_path(cfg, task, split, sites, ratio)
    src = work(cfg, 'tasks', 'samples.parquet')
    if not force and _fresh(f, src):
        return np.load(f)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not force and _fresh(f, src):                             # built while waiting for the lock
            return np.load(f)
        if s is None:
            s = pd.read_parquet(src, columns=COLS + [f't_{task}'])
        t0, info = time.time(), {}
        keep = match(pool_of(s, task, split, sites), f't_{task}', ratio, workers=workers, info=info)
        tmp = f'{f}.tmp{os.getpid()}.npy'
        np.save(tmp, keep)
        os.replace(tmp, f)
        dump_json(dict(info, task=task, split=split, sites=sorted(sites), ratio=ratio, seconds=round(time.time() - t0, 2)),
                  f[:-4] + '.json')
    return keep


def needed_sets(cfg):
    """[(split, sites)] the eval sets need: every distinct train-site set and test-site set."""
    es = eval_sets(load_tasks(cfg))
    out = []
    for split in ('train', 'test'):
        for e in es.values():
            k = (split, tuple(sorted(e[split])))
            if k not in out:
                out.append(k)
    return out


_S = None


def _one(job):
    cfg, task, split, sites, ratio, force = job
    keep = matched_samples(cfg, task, split, sites, ratio, s=_S, force=force)
    f = set_path(cfg, task, split, sites, ratio)[:-4] + '.json'
    info = load_json(f) if os.path.isfile(f) else {}
    return {'split': split, 'sites': '+'.join(sites), 'task': task, 'matched': int(len(keep)),
            **{k: info.get(k) for k in ('n', 'pos', 'neg', 'pos_dropped', 'pos_short', 'requeries', 'seconds')}}


def main():
    global _S
    ap = base_parser(__doc__)
    ap.add_argument('--ratio', type=int, default=None, help='default: config matched.ratio (4)')
    ap.add_argument('--workers', type=int, default=8, help='sets built in parallel (one process each)')
    ap.add_argument('--force', action='store_true', help='rebuild existing sets')
    ap.add_argument('--tasks', nargs='*', default=None)
    ap.add_argument('--check', action='store_true', help='compare every set with the reference loop (slow on real data)')
    ap.add_argument('--check_max', type=float, default=2e9, help='--check: only pools with positives x negatives up to this')
    a = ap.parse_args()
    cfg = load_config(a.config)
    ratio = matched_ratio(cfg, a.ratio)
    tasks = a.tasks or list(load_tasks(cfg)['targets'])
    src = work(cfg, 'tasks', 'samples.parquet')
    jobs = [(cfg, t, split, sites, ratio, False) for split, sites in needed_sets(cfg) for t in tasks]
    todo = [j[:5] + (a.force,) for j in jobs if a.force or not _fresh(set_path(cfg, j[1], j[2], j[3], ratio), src)]
    t0 = time.time()
    if todo or a.check:
        _S = pd.read_parquet(src, columns=COLS + [f't_{t}' for t in tasks])
    if len(todo) > 1 and a.workers > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(a.workers, len(todo))) as pool:    # _S is shared with the forked workers
            pool.map(_one, todo, chunksize=1)
    else:
        for j in todo:
            _one(j)
    df = pd.DataFrame([_one(j) for j in jobs])                        # every set exists now: read back
    with pd.option_context('display.max_rows', 1000, 'display.width', 200):
        print(df.to_string(index=False))
    print(f'{len(todo)} of {len(jobs)} sets built in {time.time() - t0:.1f} s (ratio {ratio}; the others were up to date) '
          f"-> {work(cfg, 'tasks', f'matched_r{ratio}')}")
    if a.check:
        bad = 0
        for _, t, split, sites, _, _ in jobs:
            te = pool_of(_S, t, split, sites)
            col = f't_{t}'
            if float((te[col] == 1).sum()) * float((te[col] == 0).sum()) > a.check_max:
                print(f'check skipped (pool too large): {split} {"+".join(sites)} {t}')
                continue
            t1 = time.time()
            ref = match_reference(te, col, ratio)
            t2 = time.time()
            new = match(te, col, ratio)
            same = np.array_equal(ref, new) and np.array_equal(new, np.load(set_path(cfg, t, split, sites, ratio)))
            bad += not same
            print(f"check {'OK  ' if same else 'DIFF'} {split} {'+'.join(sites)} {t}: {len(ref)} samples, "
                  f'reference {t2 - t1:.2f} s, fast {time.time() - t2:.2f} s')
        assert bad == 0, f'{bad} matched sets differ from the reference'
        print('check: every set equals the reference loop')


if __name__ == '__main__':
    main()
