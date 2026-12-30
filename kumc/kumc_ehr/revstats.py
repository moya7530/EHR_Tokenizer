"""Analyses on finished runs; read the existing outputs, no new training (CPU).

  brier      Per-sample Brier of two or more runs on the same test samples, binned on a
             COMMON basis = the element (atomic) model input of each sample: n-gram repetition rate of the input
             (RR_n = 1 - distinct n-grams / n-grams, n = 1..4) and input length (tokens before the 512 truncation;
             untruncated bins + truncated). Raw probe probabilities (no rescaling); per-sample Brier = mean over
             pretraining seeds and probe seeds of (p - y)^2, pooled over the main-text tasks; paired patient
             bootstrap of Brier(arm) - Brier(ref) and Brier(arm) / Brier(ref) per bin. Also the own-input basis
             (each arm binned on its OWN input; not paired within a bin) and fine bins for the figures.
  ngram      tokens per input and RR_1..4 per arm on the same test samples (main-text tasks):
             the whole history up to the prediction day ('full') and the <=512-token model input ('input').
             also the NUMBER of repeated n-gram positions per sample (REP_n = n-grams - distinct n-grams,
             the numerator of RR_n) and distinct tokens per sample; --main_only = atomic, main EHR, matched BPE only;
             --out <name>.csv keeps the existing table2_ngram.csv
  flops      encoding cost of the Our encoder (theoretical FLOPs) per downstream cache: model input
             and the untruncated history
  orderinfo  timestamps inside merge groups (visit x day x domain): share of multi-code groups and of
             merged-token occurrences whose codes carry one timestamp (or none) — no order is recorded among them

Usage:
  python -m kumc_ehr.revstats brier --config C --probe probe_mean_selected --ref element \
      --runs element=<emb>,<emb> ehr=<emb>,... --out our_main__probe_mean_selected.json
  python -m kumc_ehr.revstats ngram|flops|orderinfo --config C
"""
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .common import DOMAIN_ID, DOMAIN_NAME, base_parser, dump_json, load_config, load_json, work
from .store import Store, load_vocab
from .tasks import load_tasks

BOOT_SEED = 20261214
NS = (1, 2, 3, 4)
FEAT_VERSION = 2                                   # bump when cache_features changes (stored features are recomputed)
N_SPECIAL = 5                                      # PAD CLS MASK EOS UNK = ids 0..4; UNK counts as a token


def main_tasks(cfg):
    tk = load_tasks(cfg)
    return [t for t in tk['targets'] if t not in set(tk.get('not_in_main_text') or [])]


# ── repetition rate ──────────────────────────────────────────────────────────

def rr_rows(ids, valid, base):
    """ids [B, L], valid [B, L] (body tokens, contiguous) -> RR_n [B, len(NS)] (nan if fewer than n tokens)."""
    assert float(base) ** max(NS) < 2 ** 62
    B, L = ids.shape
    x = ids.astype(np.int64)
    out = np.full((B, len(NS)), np.nan)
    for j, n in enumerate(NS):
        if L < n:
            continue
        w = L - n + 1
        h = np.zeros((B, w), np.int64)
        ok = np.ones((B, w), bool)
        for k in range(n):
            h = h * base + x[:, k:k + w]
            ok &= valid[:, k:k + w]
        h = np.where(ok, h, -1)
        h.sort(axis=1)
        tot = ok.sum(1)
        distinct = ((h[:, 1:] != h[:, :-1]) & (h[:, 1:] >= 0)).sum(1) + (h[:, 0] >= 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[:, j] = np.where(tot > 0, 1 - distinct / tot, np.nan)
    return out


def rr_1d(tok, base):
    tok = np.asarray(tok, np.int64)
    out = []
    for n in NS:
        if len(tok) < n:
            out.append(np.nan)
            continue
        h = np.zeros(len(tok) - n + 1, np.int64)
        for k in range(n):
            h = h * base + tok[k:len(tok) - n + 1 + k]
        out.append(1 - len(np.unique(h)) / len(h))
    return out


def gender_ids(names):
    return np.array([i for i, n in enumerate(names) if n.startswith('gender:')], np.int64)


def cache_features(cfg, cache):
    """RR_1..4 of the model input body, n_tok (gender + body before truncation) and the truncation flag for every
    TEST sample of a downstream cache; stored in <work>/analysis/brier/feat_<cache>.npz (recomputed when older
    than the cache)."""
    d = work(cfg, 'cache', cache)
    out = work(cfg, 'analysis', 'brier', f'feat_{cache}.npz', mkdir=True)
    if os.path.isfile(out) and os.path.getmtime(out) > os.path.getmtime(os.path.join(d, 'ids.npy')):
        z = np.load(out)
        if 'ver' in z.files and int(z['ver']) == FEAT_VERSION:
            return {k: z[k] for k in z.files}
    m = load_json(os.path.join(d, 'meta.json'))
    arm = m.get('arm') or cache.split('_k')[0].replace('_dec', '').replace('_oldest', '')
    names = load_vocab(cfg, arm)
    gid = gender_ids(names)
    s = pd.read_parquet(work(cfg, 'tasks', 'samples.parquet'), columns=['sample', 'split'])
    smp = np.sort(s.loc[s.split == 'test', 'sample'].to_numpy())
    ids = np.load(os.path.join(d, 'ids.npy'), mmap_mode='r')
    nt = np.load(os.path.join(d, 'n_tok.npy'))
    room = cfg['sequence']['max_len'] - (2 if m.get('decoder') else 3) + 1
    rr = np.full((len(smp), len(NS)), np.nan)
    for i in range(0, len(smp), 20000):
        x = np.asarray(ids[smp[i:i + 20000]])
        rr[i:i + 20000] = rr_rows(x, (x >= N_SPECIAL - 1) & ~np.isin(x, gid), len(names))   # UNK (4) counts, as in ngram
    res = {'sample': smp, 'rr': rr, 'n_tok': nt[smp].astype(np.int64), 'trunc': nt[smp] > room, 'room': np.int64(room),
           'ver': np.int64(FEAT_VERSION)}
    np.savez(out, **res)
    return res


# ── brier ────────────────────────────────────────────────────────────────────

def brier(cfg, a):
    t0 = time.time()
    runs = {r.split('=', 1)[0]: r.split('=', 1)[1].split(',') for r in a.runs}
    assert a.ref in runs
    names = list(runs)
    tasks = [t for t in (a.tasks or main_tasks(cfg))
             if all(os.path.isfile(os.path.join(d, a.probe, f'{t}_probs.npz')) for ds in runs.values() for d in ds)]
    if not tasks:
        raise SystemExit(f'no task has {a.probe} probabilities in every run')
    cols = {k: [] for k in ['task', 'sample', 'pidx', 'y'] + [f'sq_{n}' for n in names] + [f'p_{n}' for n in names]}
    for ti, t in enumerate(tasks):
        ref = None
        for name, ds in runs.items():
            sq, pm = 0, 0
            for d in ds:
                z = np.load(os.path.join(d, a.probe, f'{t}_probs.npz'))
                if ref is None:
                    ref = z
                    y = z['y'].astype(np.float64)
                assert (z['sample'] == ref['sample']).all(), f'{d}/{t}: test samples differ'
                p = z['probs'].astype(np.float64)                     # [probe seeds, n]
                sq = sq + ((p - y) ** 2).mean(0) / len(ds)
                pm = pm + p.mean(0) / len(ds)
            cols[f'sq_{name}'].append(sq)
            cols[f'p_{name}'].append(pm)
        cols['task'].append(np.full(len(y), ti))
        cols['sample'].append(ref['sample'])
        cols['pidx'].append(ref['pidx'])
        cols['y'].append(y)
    df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})

    # features: common basis (atomic cache), own basis (each run's cache)
    def feats(cache, prefix):
        f = cache_features(cfg, cache)
        pos = np.searchsorted(f['sample'], df['sample'].to_numpy())
        assert (f['sample'][np.minimum(pos, len(f['sample']) - 1)] == df['sample'].to_numpy()).all(), f'{cache}: samples missing'
        for j, n in enumerate(NS):
            df[f'{prefix}rr{n}'] = f['rr'][pos, j]
        df[f'{prefix}len'] = f['n_tok'][pos]
        df[f'{prefix}trunc'] = f['trunc'][pos]
        rooms[prefix] = int(f['room'])
        return int(f['room'])
    rooms = {}
    common = a.common_cache if os.path.isfile(work(cfg, 'cache', a.common_cache, 'ids.npy')) else \
        os.path.basename(runs[a.ref][0].rstrip('/'))
    room = feats(common, 'c_')
    own = {}
    for name, ds in runs.items():
        c = os.path.basename(ds[0].rstrip('/'))
        own[name] = c
        if c != common:
            feats(c, f'o_{name}_')

    # bins
    len_edges = [0, 64, 128, 256, room]
    bins = [('all', 'all', 'all', np.ones(len(df), bool), np.nan)]

    def qlabels(x, e):
        """bin labels from the (deduplicated) edges: value range of each bin; ties never split a bin."""
        lo = [np.nanmin(x)] + list(e)
        hi = list(e) + [np.nanmax(x)]
        return [f'[{a:.3f}, {b:.3f})' if k < len(e) else f'[{a:.3f}, {b:.3f}]' for k, (a, b) in enumerate(zip(lo, hi))]

    # RR bins only on inputs with >= rr_min_len element tokens; shorter inputs have only a few n-grams, so
    # their RR takes a handful of exact values (0, 1/3, 1/2, 2/3) and piles up low-risk short-history samples there
    rr_keep = df['c_len'].to_numpy() >= a.rr_min_len

    def add_quantile(basis, feat, col, q):
        x = np.where(rr_keep, df[col].to_numpy(), np.nan)
        e = np.unique(np.nanquantile(x, np.linspace(0, 1, q + 1)[1:-1]))   # ties (e.g. RR4 = 0) merge bins
        b = np.searchsorted(e, x, side='right')
        for k, lab in enumerate(qlabels(x, e)):
            m = (b == k) & ~np.isnan(x)
            if m.any():
                bins.append((basis, feat, lab, m, float(np.nanmean(x[m]))))
        return e

    def add_length(basis, prefix):
        ln, tr = df[f'{prefix}len'].to_numpy(), df[f'{prefix}trunc'].to_numpy()
        for lo, hi in zip(len_edges[:-1], len_edges[1:]):
            m = (ln > lo) & (ln <= hi) & ~tr
            if m.any():
                bins.append((basis, 'length', f'{lo + 1}-{hi}', m, float(ln[m].mean())))
        if tr.any():
            bins.append((basis, 'length', f'>{room} (truncated)', tr, float(ln[tr].mean())))

    edges = {}
    for n in NS:
        edges[n] = add_quantile('common', f'RR{n}', f'c_rr{n}', 5)
    add_length('common', 'c_')
    for n in NS:                                                       # fine bins for the figures
        add_quantile('fine', f'RR{n}', f'c_rr{n}', a.fine_bins)
    ut = ~df['c_trunc'].to_numpy()
    x = df['c_len'].to_numpy().astype(float)
    e = np.unique(np.quantile(x[ut], np.linspace(0, 1, a.fine_bins + 1)[1:-1])) if ut.any() else np.zeros(0)
    b = np.searchsorted(e, x, side='right')
    for k, lab in enumerate(qlabels(x[ut], e) if ut.any() else []):
        m = (b == k) & ut
        if m.any():
            bins.append(('fine', 'length', lab, m, float(x[m].mean())))
    if (~ut).any():
        bins.append(('fine', 'length', 'truncated', ~ut, float(x[~ut].mean())))
    # own-input basis: each arm binned on its own input with the common edges (rows differ between arms)
    own_rows = []
    for name in names:
        pre = 'c_' if own[name] == common else f'o_{name}_'
        x2 = df[f'{pre}rr2'].to_numpy()
        b2 = np.searchsorted(edges[2], x2, side='right')
        ln, tr = df[f'{pre}len'].to_numpy(), df[f'{pre}trunc'].to_numpy()
        ro = rooms[pre]                                                # decoder caches: 511
        groups = [(lab, 'RR2', (b2 == k) & ~np.isnan(x2) & rr_keep)
                  for k, lab in enumerate(qlabels(np.where(rr_keep, df['c_rr2'].to_numpy(), np.nan), edges[2]))]
        le = len_edges[:-1] + [ro]
        groups += [(f'{lo + 1}-{hi}', 'length', (ln > lo) & (ln <= hi) & ~tr) for lo, hi in zip(le[:-1], le[1:])]
        groups += [(f'>{ro} (truncated)', 'length', tr)]
        for lab, feat, m in groups:
            own_rows.append({'basis': 'own', 'feature': feat, 'bin': lab, 'arm': name, 'n': int(m.sum()),
                             'brier': float(df.loc[m, f'sq_{name}'].mean()) if m.any() else np.nan,
                             'p_mean': float(df.loc[m, f'p_{name}'].mean()) if m.any() else np.nan})

    # paired patient bootstrap
    pid = df['pidx'].to_numpy()
    up, pcol = np.unique(pid, return_inverse=True)
    rng = np.random.RandomState(BOOT_SEED)
    K = len(bins) * len(names)
    S = np.zeros((len(up), K), np.float32)
    N = np.zeros((len(up), len(bins)), np.float32)
    for i, (_, _, _, m, _) in enumerate(bins):
        N[:, i] = np.bincount(pcol[m], minlength=len(up))
        for j, name in enumerate(names):
            S[:, i * len(names) + j] = np.bincount(pcol[m], weights=df[f'sq_{name}'].to_numpy()[m], minlength=len(up))
    boots = []
    for c0 in range(0, a.n_boot, 100):
        W = np.stack([np.bincount(rng.randint(0, len(up), len(up)), minlength=len(up))
                      for _ in range(min(100, a.n_boot - c0))]).astype(np.float32)
        num, den = W @ S, W @ N
        with np.errstate(invalid='ignore', divide='ignore'):
            boots.append(num.reshape(len(W), len(bins), len(names)) / np.where(den > 0, den, np.nan)[:, :, None])
    boots = np.concatenate(boots)                                       # [B, bins, arms]
    r = names.index(a.ref)
    ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    rows = []
    for i, (basis, feat, lab, m, xm) in enumerate(bins):
        row = {'basis': basis, 'feature': feat, 'bin': lab, 'n': int(m.sum()), 'patients': int(len(np.unique(pcol[m]))),
               'x_mean': xm, 'prevalence': float(df.loc[m, 'y'].mean())}
        for j, name in enumerate(names):
            row[f'brier_{name}'] = float(df.loc[m, f'sq_{name}'].mean())
            row[f'p_mean_{name}'] = float(df.loc[m, f'p_{name}'].mean())
        for j, name in enumerate(names):
            if j == r:
                continue
            d = row[f'brier_{name}'] - row[f'brier_{a.ref}']
            row[f'delta_{name}'] = d
            row[f'delta_{name}_lo'], row[f'delta_{name}_hi'] = ci(boots[:, i, j] - boots[:, i, r])
            row[f'ratio_{name}'] = row[f'brier_{name}'] / row[f'brier_{a.ref}']
            row[f'ratio_{name}_lo'], row[f'ratio_{name}_hi'] = ci(boots[:, i, j] / boots[:, i, r])
        rows.append(row)
    res = pd.DataFrame(rows)
    out = a.out if os.path.isabs(a.out) else work(cfg, 'analysis', 'brier', a.out, mkdir=True)
    res.to_csv(out.replace('.json', '.csv'), index=False)
    pd.DataFrame(own_rows).to_csv(out.replace('.json', '_own.csv'), index=False)
    dump_json({'_meta': {'format': 4, 'rr_min_len': a.rr_min_len, 'rr_excluded_frac': float(1 - rr_keep.mean()),
                         'probe': a.probe, 'ref': a.ref, 'runs': runs, 'tasks': tasks, 'common_cache': common,
                         'own_cache': own, 'n_boot': a.n_boot, 'boot_seed': BOOT_SEED, 'rows': int(len(df)),
                         'patients': int(len(up)), 'minutes': round((time.time() - t0) / 60, 1)},
               'bins': rows, 'own': own_rows}, out)
    with pd.option_context('display.max_rows', 500, 'display.width', 250):
        print(res[res.basis != 'fine'].to_string(index=False, float_format=lambda v: f'{v:.4f}'))


# ── Table II: tokens and n-gram repetition per arm ───────────────────────────

_NG = None


def _ng_init(cfg, arm, base):
    global _NG
    _NG = (Store(cfg, arm), cfg['sequence']['max_len'] - 3, base)


def _ng_work(rows):
    st, room, base = _NG
    out = []
    for pidx, pred_day in rows:
        p = st.get(int(pidx), keys=('tok', 'day'))
        tok = p['tok'][p['day'] <= pred_day]
        inp = tok[-room:]
        out.append([len(tok), len(inp)] + rr_1d(tok, base) + rr_1d(inp, base))
    return out


def ngram(cfg, a):
    tc = cfg['tokenizer']
    arms = ['atomic', f"ehr_tau{tc['main_tau']}", f"bpe_m{tc['main_tau']}", f"random_m{tc['random_match_tau']}"]
    arms += sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(work(cfg, 'store', 'ehr_tau*', 'offsets.npy')))
    arms += sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(work(cfg, 'store', 'bpe_c*', 'offsets.npy')))
    if a.main_only:
        arms = arms[:3]
    arms += a.arms or []
    arms = [x for x in dict.fromkeys(arms) if os.path.isfile(work(cfg, 'store', x, 'offsets.npy'))]
    import pyarrow.parquet as pq
    f = work(cfg, 'tasks', 'samples.parquet')
    lab = [c for c in (f't_{t}' for t in main_tasks(cfg)) if c in pq.read_schema(f).names]
    if not lab:
        raise SystemExit('no main-text task label column in samples.parquet')
    s = pd.read_parquet(f, columns=['pidx', 'pred_day', 'split'] + lab)
    s = s[(s.split == 'test') & s[lab].notna().any(axis=1)].drop_duplicates(['pidx', 'pred_day'])
    if len(s) > a.max_samples:
        s = s.sample(a.max_samples, random_state=0)
    rows = list(zip(s.pidx.to_numpy(), s.pred_day.to_numpy()))
    chunks = [rows[i:i + 500] for i in range(0, len(rows), 500)]
    base = max(len(load_vocab(cfg, x)) for x in arms)
    recs = []
    for arm in arms:
        t0 = time.time()
        with Pool(a.workers, initializer=_ng_init, initargs=(cfg, arm, base)) as pool:
            v = np.array([r for c in pool.map(_ng_work, chunks) for r in c], np.float64)
        for scope, ln, rr in (('full', v[:, 0], v[:, 2:6]), ('input', v[:, 1], v[:, 6:10])):
            rec = {'arm': arm, 'scope': scope, 'samples': len(v), 'mean_tokens': float(ln.mean()),
                   'median_tokens': float(np.median(ln)), 'tokens_total': float(ln.sum())}
            for j, n in enumerate(NS):
                rec[f'RR{n}'] = float(np.nanmean(rr[:, j]))
                # RR_n = 1 - distinct / (L - n + 1)  ->  repeated positions = RR_n * (L - n + 1); samples with fewer
                # than n tokens are left out, as for RR_n (same rule as the MIMIC counts)
                rec[f'REP{n}'] = float(np.nanmean(np.rint(rr[:, j] * (ln - n + 1))))
            rec['distinct_tokens'] = float(np.nanmean(ln - np.rint(rr[:, 0] * ln)))
            recs.append(rec)
        print(f'{arm}: {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(recs)
    for scope in ('full', 'input'):
        at = df[(df.arm == 'atomic') & (df.scope == scope)]
        if len(at):
            m = df.scope == scope
            df.loc[m, 'token_ratio'] = df.loc[m, 'tokens_total'] / float(at['tokens_total'].iloc[0])
            for n in NS:
                df.loc[m, f'RR{n}_reduction'] = 1 - df.loc[m, f'RR{n}'] / float(at[f'RR{n}'].iloc[0])
                df.loc[m, f'REP{n}_reduction'] = 1 - df.loc[m, f'REP{n}'] / float(at[f'REP{n}'].iloc[0])
    df = df.drop(columns='tokens_total')
    df.to_csv(work(cfg, 'analysis', a.out if (a.out or '').endswith('.csv') else 'table2_ngram.csv', mkdir=True), index=False)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))


# ── encoding FLOPs ───────────────────────────────────────────────────────────

def flops(cfg, a):
    from .model import BERT_CONFIG
    d, f, nl = BERT_CONFIG['hidden_size'], BERT_CONFIG['intermediate_size'], BERT_CONFIG['num_hidden_layers']
    fl = lambda L: nl * 2.0 * (4 * L * d * d + 2 * L * L * d + 2 * L * d * f)
    rows = []
    for mf in sorted(glob.glob(work(cfg, 'cache', '*', 'meta.json'))):
        c = os.path.dirname(mf)
        name = os.path.basename(c)
        m = load_json(mf)
        if m.get('decoder') or m.get('last_k_visits') or '_k' in name or name.endswith('_oldest') or name.endswith('_dec'):
            continue
        ln = np.load(os.path.join(c, 'length.npy')).astype(np.float64)
        nt = np.load(os.path.join(c, 'n_tok.npy')).astype(np.float64)
        room = cfg['sequence']['max_len'] - 2
        for scope, L in (('model input (<=512)', ln), ('whole history (untruncated)', nt + 2)):
            rows.append({'cache': name, 'scope': scope, 'mean_tokens': float(L.mean()), 'median_tokens': float(np.median(L)),
                         'GFLOPs': float(fl(L).mean() / 1e9), 'truncated_frac': float((nt > room).mean())})
    df = pd.DataFrame(rows)
    if len(df):
        for scope in df.scope.unique():
            ref = df[(df.cache == 'atomic') & (df.scope == scope)]
            if len(ref):
                df.loc[df.scope == scope, 'rel_vs_atomic'] = df.loc[df.scope == scope, 'GFLOPs'] / float(ref['GFLOPs'].iloc[0])
    df['model'] = f'Our encoder ({nl} layers, d={d}, FFN {f}); FLOPs = 2 x multiply-adds, all samples'
    df.to_csv(work(cfg, 'analysis', 'flops.csv', mkdir=True), index=False)
    print(df.drop(columns='model').to_string(index=False, float_format=lambda x: f'{x:.4f}'))


# ── timestamps inside merge groups ─────────────────────────────────────

def _atomic_rows(cfg, path, persons):
    """events of the given persons -> atomic-store rows (same de-duplication and order as store._atomic_shard)
    with the event time (sec of the first copy in source order)."""
    names = load_vocab(cfg, 'atomic')
    vt = [(DOMAIN_ID[n.split(':')[0]], int(n.split(':')[1]), i) for i, n in enumerate(names)
          if ':' in n and not n.startswith('gender:')]
    vt = pd.DataFrame(vt, columns=['domain', 'concept_id', 'tok']).astype({'domain': 'int8', 'concept_id': 'int64', 'tok': 'int64'})
    dom_rank = np.zeros(len(DOMAIN_ID), np.int64)
    for r, d in enumerate(cfg['sequence']['domain_order']):
        dom_rank[DOMAIN_ID[d]] = r
    ev = pd.read_parquet(path, filters=[('person_id', 'in', persons)])   # keeps the file order (sorted by person)
    ev = ev.merge(vt, how='left', on=['domain', 'concept_id'])
    ev['tok'] = ev['tok'].fillna(N_SPECIAL - 1).astype(np.int64)     # UNK
    # a code recorded with and without a time in one group counts as timed (latest time kept; rows unchanged)
    ev['sec'] = ev.groupby(['person_id', 'day', 'visit_id', 'domain', 'tok'], sort=False)['sec'].transform('max')
    ev = ev.drop_duplicates(['person_id', 'day', 'visit_id', 'domain', 'tok'], keep='first')
    ev['drank'] = dom_rank[ev['domain'].to_numpy()]
    ev = ev.sort_values(['person_id', 'day', 'visit_id', 'drank', 'tok'], kind='stable')
    pid = ev['person_id'].to_numpy()
    newp = np.r_[True, pid[1:] != pid[:-1]]
    g = ev[['person_id', 'day', 'visit_id', 'domain']].to_numpy()
    newg = np.r_[True, (g[1:] != g[:-1]).any(1)]
    gid = np.cumsum(newg) - 1
    ev['grp'] = gid - np.repeat(gid[newp], np.diff(np.r_[np.nonzero(newp)[0], len(ev)]))
    return ev[['person_id', 'grp', 'domain', 'tok', 'sec']]


def _expand(rules):
    """merged token id -> sorted atomic component ids (merge rules applied recursively)."""
    kids = {int(new): (int(x), int(y)) for rr in rules.values() for x, y, new in rr}
    memo = {}

    def go(t):
        if t not in kids:
            return [t]
        if t not in memo:
            memo[t] = sorted(go(kids[t][0]) + go(kids[t][1]))
        return memo[t]
    return {t: go(t) for t in kids}


def orderinfo(cfg, a):
    tc = cfg['tokenizer']
    pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'), columns=['pidx', 'site', 'person_id'])
    parts = []
    for site in sorted(pt.site.unique()):
        files = sorted(glob.glob(work(cfg, 'events', site, 'shard_*.parquet')))
        if not files:
            continue
        persons = pd.read_parquet(files[0], columns=['person_id'])['person_id'].unique()[:a.max_patients]
        ev = _atomic_rows(cfg, files[0], persons.tolist())
        ev = ev.merge(pt[pt.site == site][['person_id', 'pidx']], on='person_id')
        parts.append(ev)
    ev = pd.concat(parts, ignore_index=True)
    st = Store(cfg, 'atomic')
    chk = 0
    for p in ev.pidx.unique()[:200]:                                    # alignment with the atomic store
        x = st.get(int(p), keys=('tok', 'grp'))
        e = ev[ev.pidx == p]
        chk += int(len(x['tok']) != len(e) or (x['tok'] != e['tok'].to_numpy()).any() or (x['grp'] != e['grp'].to_numpy()).any())
    rows = [{'level': 'check', 'item': 'patients whose rebuilt rows differ from the atomic store (of 200)', 'value': chk}]
    has_t = ev['sec'].to_numpy() >= 0
    rows.append({'level': 'events', 'item': 'share of events with a time of day', 'value': float(has_t.mean())})
    for dom, g in ev.groupby('domain'):
        rows.append({'level': 'events', 'item': f'share with a time of day · {DOMAIN_NAME[dom]}', 'value': float((g.sec >= 0).mean())})
    grp = ev.groupby(['pidx', 'grp'])['sec'].agg(n='size', nmin='min', nmax='max', nuniq='nunique')
    multi = grp[grp.n > 1]
    rows += [{'level': 'groups', 'item': 'multi-code groups (share of groups)', 'value': float(len(multi) / max(1, len(grp)))},
             {'level': 'groups', 'item': 'multi-code groups: no time recorded', 'value': float((multi.nmax < 0).mean())},
             {'level': 'groups', 'item': 'multi-code groups: one timestamp', 'value': float(((multi.nmin >= 0) & (multi.nuniq == 1)).mean())},
             {'level': 'groups', 'item': 'multi-code groups: >= 2 timestamps or partly untimed', 'value': float(((multi.nuniq > 1) | ((multi.nmin < 0) & (multi.nmax >= 0))).mean())}]
    # merged-token occurrences
    key = lambda p, g, t: (p.astype(np.int64) << 36) | (g.astype(np.int64) << 15) | t.astype(np.int64)
    assert ev.pidx.max() < 2 ** 27 and ev.grp.max() < 2 ** 21 and ev.tok.max() < 2 ** 15
    ka = key(ev.pidx.to_numpy(), ev.grp.to_numpy(), ev.tok.to_numpy())
    o = np.argsort(ka)
    ka, sa = ka[o], ev.sec.to_numpy()[o]
    for arm in (f"ehr_tau{tc['main_tau']}", f"bpe_m{tc['main_tau']}"):
        if not os.path.isfile(work(cfg, 'store', arm, 'offsets.npy')):
            continue
        comp = _expand((load_json(work(cfg, 'vocab', arm, 'merge_rules.json')).get('rules') or {}))
        if not comp:
            continue
        assert max(max(v) for v in comp.values()) < 2 ** 15
        sm = Store(cfg, arm)
        occ_p, occ_g, occ_t = [], [], []
        merged = np.array(sorted(comp), np.int64)
        for p in ev.pidx.unique():
            x = sm.get(int(p), keys=('tok', 'grp'))
            m = np.isin(x['tok'], merged)
            occ_p.append(np.full(m.sum(), p)); occ_g.append(x['grp'][m]); occ_t.append(x['tok'][m])
        occ_p, occ_g, occ_t = map(np.concatenate, (occ_p, occ_g, occ_t))
        if not len(occ_t):
            continue
        lens = np.array([len(comp[int(t)]) for t in occ_t])
        cp = np.repeat(occ_p, lens); cg = np.repeat(occ_g, lens)
        ct = np.concatenate([comp[int(t)] for t in occ_t])
        kc = key(cp, cg, ct)
        pos = np.searchsorted(ka, kc)
        found = (pos < len(ka)) & (ka[np.minimum(pos, len(ka) - 1)] == kc)
        sec = np.where(found, sa[np.minimum(pos, len(ka) - 1)], -2)
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        mn, mx = np.minimum.reduceat(sec, starts), np.maximum.reduceat(sec, starts)
        same = (mn >= 0) & (mn == mx)
        none = mx == -1
        rows += [{'level': arm, 'item': 'merged-token occurrences (sampled patients)', 'value': int(len(occ_t))},
                 {'level': arm, 'item': 'components found in the rebuilt group', 'value': float(found.mean())},
                 {'level': arm, 'item': 'codes share one timestamp', 'value': float(same.mean())},
                 {'level': arm, 'item': 'no time recorded for any code', 'value': float(none.mean())},
                 {'level': arm, 'item': 'one timestamp or none (no recorded order)', 'value': float((same | none).mean())}]
    rows.append({'level': 'sample', 'item': 'patients (first events shard of each site)', 'value': int(ev.pidx.nunique())})
    df = pd.DataFrame(rows)
    df.to_csv(work(cfg, 'analysis', 'orderinfo.csv', mkdir=True), index=False)
    print(df.to_string(index=False))


def main():
    ap = base_parser(__doc__)
    ap.add_argument('what', choices=['brier', 'ngram', 'flops', 'orderinfo'])
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--ref', default='element')
    ap.add_argument('--probe', default='probe_mean_selected')
    ap.add_argument('--tasks', nargs='*', default=None, help='brier: default = main-text tasks')
    ap.add_argument('--common_cache', default='atomic', help='brier: cache whose input defines the common bins')
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--fine_bins', type=int, default=20)
    ap.add_argument('--rr_min_len', type=int, default=0,
                    help='brier: RR bins only for samples whose element input has >= this many tokens')
    ap.add_argument('--out', default=None)
    ap.add_argument('--max_samples', type=int, default=50000, help='ngram: test samples (same for every arm)')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--arms', nargs='*', default=None, help='ngram: extra arms')
    ap.add_argument('--main_only', action='store_true', help='ngram: element, main EHR and merge-matched BPE only')
    ap.add_argument('--max_patients', type=int, default=5000, help='orderinfo: patients per site')
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.what == 'brier' and a.out is None:
        a.out = f'brier_{a.probe}_ref-{a.ref}.json'
    globals()[a.what](cfg, a)


if __name__ == '__main__':
    main()
