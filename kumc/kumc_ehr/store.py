"""Steps 3 and 7 — atomic vocabulary and token stores.

A token store holds every patient's whole timeline (all sites, all splits) as flat arrays + offsets:
  <work>/store/<arm>/tok.npy  int32  token id
                     day.npy  int32  event day (days since 1970-01-01)
                     dom.npy  int8   domain id (common.DOMAIN_ID)
                     grp.npy  int32  patient-local merge-group index  (group = visit x day x domain)
                     vis.npy  int32  patient-local visit index (visit_occurrence_id; rows without a
                                     visit form one pseudo-visit per day)
                     offsets.npy int64 [n_patients + 1]
  <work>/store/patients.parquet  pidx, site, person_id, split, gender_tok, birth_day,
                                 n_visits (visit_occurrence visits with >= 1 clinical event)
The atomic store also has rawpos.npy (int32, rank inside the group in source-record order), used by
the adjacent (BPE / Random) merges and their training corpus, and vreal.npy (int8, 1 = the token belongs
to a visit_occurrence row, 0 = pseudo-visit of rows without a visit), used by the task definition.

Layout inside a patient (the 'sorted' pipeline of the MIMIC main results): groups ordered by
(day, visit_id, domain_order); tokens inside a group by token id (a merged token has a larger id
than any atomic token, so it follows the unmerged codes of its group). De-duplication: one copy of
each token per group (first in source order) — the KUMC analogue of the MIMIC (window, item) rule.

A merge never crosses a group and a group never crosses a (visit, day), so cutting a history at a
(visit, day) boundary after merging gives exactly the same tokens as cutting before merging.

Usage:
  python -m kumc_ehr.store vocab  --config C      # atomic vocab from tokenizer.train_sites train patients
  python -m kumc_ehr.store atomic --config C      # atomic store
  python -m kumc_ehr.store arm --arm ehr_tau5000 --config C   # apply an assembled arm's merges
"""
import glob
import heapq
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .common import (DOMAIN_ID, SPECIAL_TOKENS, arm_dir, base_parser, dump_json, get_logger, load_config,
                     load_json, work)

FIELDS = {'tok': np.int32, 'day': np.int32, 'dom': np.int8, 'grp': np.int32, 'vis': np.int32}
UNK = SPECIAL_TOKENS.index('UNK')


# ── vocabulary ───────────────────────────────────────────────────────────────

def token_name(domain_id, concept_id):
    from .common import DOMAIN_NAME
    return f'{DOMAIN_NAME[int(domain_id)]}:{int(concept_id)}'


def _count_shard(path, train_ids):
    ev = pd.read_parquet(path, columns=['person_id', 'day', 'visit_id', 'domain', 'concept_id'])
    ev = ev[ev['person_id'].isin(train_ids)]
    ev = ev.drop_duplicates(['person_id', 'day', 'visit_id', 'domain', 'concept_id'])
    return ev.groupby(['domain', 'concept_id']).size()


def build_vocab(cfg, log):
    sp = pd.read_parquet(work(cfg, 'splits.parquet'))
    counts = []
    for site in cfg['tokenizer']['train_sites']:
        ids = set(sp[(sp.site == site) & (sp.split == 'train')]['person_id'])
        files = sorted(glob.glob(work(cfg, 'events', site, 'shard_*.parquet')))
        with ProcessPoolExecutor(cfg['preprocess']['workers']) as ex:
            counts += list(ex.map(_count_shard, files, [ids] * len(files)))
    c = pd.concat(counts).groupby(level=[0, 1]).sum()
    keep = c[c >= cfg['tokenizer']['atomic_min_count']].sort_index()
    names = SPECIAL_TOKENS + ['gender:0', 'gender:8507', 'gender:8532'] + [token_name(d, k) for d, k in keep.index]
    vocab = {n: i for i, n in enumerate(names)}
    out = arm_dir(cfg, 'atomic')
    os.makedirs(out, exist_ok=True)
    dump_json({'names': names}, os.path.join(out, 'vocab.json'))
    dump_json({'mode': None, 'rules': {}}, os.path.join(out, 'merge_rules.json'))
    pd.DataFrame({'token': [token_name(d, k) for d, k in keep.index], 'count': keep.to_numpy()}).to_csv(
        os.path.join(out, 'atomic_counts.csv'), index=False)
    meta = {'n_tokens': len(names), 'n_codes': int(len(keep)), 'n_codes_below_min_count': int((c < cfg['tokenizer']['atomic_min_count']).sum()),
            'train_sites': cfg['tokenizer']['train_sites'], 'min_count': cfg['tokenizer']['atomic_min_count'],
            'per_domain': {str(k): int(v) for k, v in keep.groupby(level=0).size().items()}}
    dump_json(meta, os.path.join(out, 'meta.json'))
    log.info(f'atomic vocab {meta}')
    return vocab


def load_vocab(cfg, arm):
    names = load_json(os.path.join(arm_dir(cfg, arm), 'vocab.json'))['names']
    return names


# ── atomic store ─────────────────────────────────────────────────────────────

def _atomic_shard(args):
    path, site, cfg, part_dir = args
    names = load_vocab(cfg, 'atomic')
    vt = [(DOMAIN_ID[n.split(':')[0]], int(n.split(':')[1]), i) for i, n in enumerate(names)
          if ':' in n and not n.startswith('gender:')]
    vt = pd.DataFrame(vt, columns=['domain', 'concept_id', 'tok']).astype({'domain': 'int8', 'concept_id': 'int64', 'tok': 'int64'})
    dom_rank = np.zeros(len(DOMAIN_ID), np.int64)
    for r, d in enumerate(cfg['sequence']['domain_order']):
        dom_rank[DOMAIN_ID[d]] = r
    ev = pd.read_parquet(path)                      # sorted by person, day, visit, domain, sec, rec
    ev = ev.merge(vt, how='left', on=['domain', 'concept_id'])      # left merge keeps the row order
    ev['tok'] = ev['tok'].fillna(UNK).astype(np.int64)
    tok = ev['tok'].to_numpy()
    # source order inside the group = (sec, rec), already the row order; de-duplicate (group, token)
    ev['raw'] = ev.groupby(['person_id', 'day', 'visit_id', 'domain'], sort=False).cumcount()
    ev = ev.drop_duplicates(['person_id', 'day', 'visit_id', 'domain', 'tok'], keep='first')
    ev['rawpos'] = ev.groupby(['person_id', 'day', 'visit_id', 'domain'], sort=False)['raw'].rank(method='first').astype(np.int64) - 1
    ev['drank'] = dom_rank[ev['domain'].to_numpy()]
    ev = ev.sort_values(['person_id', 'day', 'visit_id', 'drank', 'tok'], kind='stable')
    pid = ev['person_id'].to_numpy()
    newp = np.r_[True, pid[1:] != pid[:-1]]
    g = ev[['person_id', 'day', 'visit_id', 'domain']].to_numpy()
    newg = np.r_[True, (g[1:] != g[:-1]).any(1)]
    gid = np.cumsum(newg) - 1
    pstart_g = gid[newp]
    grp = gid - np.repeat(pstart_g, np.diff(np.r_[np.nonzero(newp)[0], len(ev)]))
    # visits: visit_id, or one pseudo-visit per day for rows without a visit; index by first appearance
    vkey = np.where(ev['visit_id'].to_numpy() == -1, -(ev['day'].to_numpy().astype(np.int64) + 1), ev['visit_id'].to_numpy())
    vis = np.zeros(len(ev), np.int64)
    starts = np.r_[np.nonzero(newp)[0], len(ev)]
    for a, b in zip(starts[:-1], starts[1:]):
        _, first, inv = np.unique(vkey[a:b], return_index=True, return_inverse=True)
        rank = np.argsort(np.argsort(first, kind='stable'), kind='stable')
        vis[a:b] = rank[inv]
    persons = pd.unique(pid)
    counts = np.diff(starts)
    # visit_occurrence visits with at least one clinical (non visit-type) event -> pretrain / tokenizer min_visits
    real = (ev['visit_id'].to_numpy() != -1) & (ev['domain'].to_numpy() != DOMAIN_ID['visit'])
    nvis = (pd.DataFrame({'p': pid[real], 'v': ev['visit_id'].to_numpy()[real]}).drop_duplicates()
            .groupby('p').size().reindex(persons, fill_value=0).to_numpy(np.int32))
    out = os.path.join(part_dir, os.path.basename(path).replace('.parquet', f'_{site}.npz'))
    np.savez(out, site=site, person_id=persons, n=counts, n_visits=nvis, tok=ev['tok'].to_numpy(np.int32), day=ev['day'].to_numpy(np.int32),
             dom=ev['domain'].to_numpy(np.int8), grp=grp.astype(np.int32), vis=vis.astype(np.int32),
             rawpos=ev['rawpos'].to_numpy(np.int32), vreal=(ev['visit_id'].to_numpy() != -1).astype(np.int8))
    return out, int(len(ev)), int((tok == UNK).sum())


def build_atomic(cfg, log):
    sp = pd.read_parquet(work(cfg, 'splits.parquet'))
    names = load_vocab(cfg, 'atomic')
    gtok = {0: names.index('gender:0'), 8507: names.index('gender:8507'), 8532: names.index('gender:8532')}
    part_dir = work(cfg, 'store', '_parts_atomic', mkdir=True)
    jobs = [(p, site, cfg, part_dir) for site in cfg['sites']
            for p in sorted(glob.glob(work(cfg, 'events', site, 'shard_*.parquet')))]
    t0 = time.time()
    with ProcessPoolExecutor(cfg['preprocess']['workers']) as ex:
        res = list(ex.map(_atomic_shard, jobs))
    log.info(f'atomic parts done ({(time.time()-t0)/60:.1f} min), unk rows {sum(r[2] for r in res)} / {sum(r[1] for r in res)}')
    # patient table: every person of persons.parquet (patients without events get n = 0)
    rows = []
    for (path, site, _, _), (part, _, _) in zip(jobs, res):
        z = np.load(part)
        rows.append(pd.DataFrame({'site': site, 'person_id': z['person_id'], 'n': z['n'], 'n_visits': z['n_visits'],
                                  'part': part}))
    pt = pd.concat(rows, ignore_index=True)
    persons = pd.concat([pd.read_parquet(work(cfg, 'events', s, 'persons.parquet')).assign(site=s) for s in cfg['sites']])
    pt = persons.merge(pt, on=['site', 'person_id'], how='left').merge(sp, on=['site', 'person_id'], how='left')
    pt['n'] = pt['n'].fillna(0).astype(np.int64)
    pt['n_visits'] = pt['n_visits'].fillna(0).astype(np.int32)
    pt['gender_tok'] = pt['gender_concept_id'].map(gtok).fillna(gtok[0]).astype(np.int32)
    # patient order = (site, shard, person_id): each part (site, shard) is one contiguous block
    pt['_site'] = pt['site'].map({s: i for i, s in enumerate(cfg['sites'])})
    pt['_shard'] = pt['person_id'] % cfg['preprocess']['n_shards']
    pt = pt.sort_values(['_site', '_shard', 'person_id']).reset_index(drop=True)
    pt['pidx'] = np.arange(len(pt))
    total = int(pt['n'].sum())
    d = work(cfg, 'store', 'atomic', mkdir=True)
    arrs = {k: np.lib.format.open_memmap(os.path.join(d, f'{k}.npy'), 'w+', t, (total,))
            for k, t in dict(FIELDS, rawpos=np.int32, vreal=np.int8).items()}
    offsets = np.zeros(len(pt) + 1, np.int64)
    offsets[1:] = np.cumsum(pt['n'].to_numpy())
    for part, g in pt[pt['part'].notna()].groupby('part', sort=False):
        z = np.load(part)
        assert np.array_equal(g.loc[g['n'] > 0, 'person_id'].to_numpy(), z['person_id']), part
        a = offsets[g['pidx'].iloc[0]]
        m = int(z['n'].sum())
        for k in arrs:
            arrs[k][a:a + m] = z[k]
    for v in arrs.values():
        v.flush()
    np.save(os.path.join(d, 'offsets.npy'), offsets)
    pt[['pidx', 'site', 'person_id', 'split', 'gender_tok', 'birth_day', 'n_visits']].to_parquet(
        work(cfg, 'store', 'patients.parquet'), index=False)
    dump_json({'arm': 'atomic', 'n_patients': len(pt), 'n_tokens': total,
               'n_unk': int(sum(r[2] for r in res)), 'minutes': round((time.time() - t0) / 60, 1)},
              os.path.join(d, 'meta.json'))
    import shutil
    shutil.rmtree(part_dir, ignore_errors=True)
    log.info(f'atomic store: {len(pt)} patients, {total} tokens -> {d}')


# ── merged stores ────────────────────────────────────────────────────────────

def load_rules(cfg, arm):
    spec = load_json(os.path.join(arm_dir(cfg, arm), 'merge_rules.json'))
    mode, rules = spec['mode'], {}
    for dom, rr in spec['rules'].items():
        if mode == 'set':
            partners = {}
            for rank, (a, b, new) in enumerate(rr):
                partners.setdefault(a, []).append((b, rank, new))
                partners.setdefault(b, []).append((a, rank, new))
            rules[int(dom)] = partners
        elif mode == 'adjacent':
            rules[int(dom)] = {(a, b): (rank, new) for rank, (a, b, new) in enumerate(rr)}
    return mode, rules


def merge_set(items, partners):
    """Unordered group: repeatedly apply the earliest-learned rule whose two operands are present
    (identical to the MIMIC pipeline converter, mimic/ehrfm/converter.py _merge_set)."""
    alive = set(items)
    heap = [(rank, t, other, new) for t in items for other, rank, new in partners.get(t, ())
            if other in alive and t < other]
    heapq.heapify(heap)
    while heap:
        _, a, b, new = heapq.heappop(heap)
        if a not in alive or b not in alive:
            continue
        alive.discard(a)
        alive.discard(b)
        alive.add(new)
        for other, r2, n2 in partners.get(new, ()):
            if other in alive:
                heapq.heappush(heap, (r2, min(new, other), max(new, other), n2))
    return sorted(alive)


def merge_adjacent(items, rules):
    """Ordered group: standard BPE — repeatedly merge all occurrences of the earliest-learned adjacent pair."""
    while len(items) >= 2:
        best = None
        for i in range(len(items) - 1):
            r = rules.get((items[i], items[i + 1]))
            if r is not None and (best is None or r[0] < best[0]):
                best = (r[0], r[1], items[i], items[i + 1])
        if best is None:
            break
        _, new, a, b = best
        out, i = [], 0
        while i < len(items):
            if i < len(items) - 1 and items[i] == a and items[i + 1] == b:
                out.append(new)
                i += 2
            else:
                out.append(items[i])
                i += 1
        items = out
    return items


class Store:
    """Read-only view of a token store."""

    def __init__(self, cfg, arm):
        d = work(cfg, 'store', arm)
        self.arm = arm
        self.offsets = np.load(os.path.join(d, 'offsets.npy'))
        self.a = {k: np.load(os.path.join(d, f'{k}.npy'), mmap_mode='r') for k in FIELDS}
        for extra in ('rawpos', 'vreal'):            # atomic store only
            if os.path.exists(os.path.join(d, f'{extra}.npy')):
                self.a[extra] = np.load(os.path.join(d, f'{extra}.npy'), mmap_mode='r')

    def __len__(self):
        return len(self.offsets) - 1

    def get(self, i, keys=('tok', 'day', 'dom', 'grp', 'vis')):
        a, b = self.offsets[i], self.offsets[i + 1]
        return {k: np.asarray(self.a[k][a:b]) for k in keys}


def apply_merges_patient(p, mode, rules):
    """p: atomic arrays of one patient -> merged arrays (same layout)."""
    tok, grp = p['tok'], p['grp']
    n = len(tok)
    if n == 0 or not rules:
        return {k: p[k] for k in FIELDS}
    bounds = np.r_[0, np.nonzero(grp[1:] != grp[:-1])[0] + 1, n]
    out = {k: [] for k in FIELDS}
    for a, b in zip(bounds[:-1], bounds[1:]):
        d = int(p['dom'][a])
        r = rules.get(d)
        if r is None or b - a < 2:
            items = tok[a:b].tolist()
        elif mode == 'set':
            items = merge_set(tok[a:b].tolist(), r)
        else:
            seq = tok[a:b][np.argsort(p['rawpos'][a:b], kind='stable')]   # source order for adjacent merges
            # UNK (code outside the Anam+Guro vocab) is never in the training lines, so it must not
            # break adjacency at application either: merge the known codes, keep the UNKs
            items = sorted(merge_adjacent(seq[seq != UNK].tolist(), r) + seq[seq == UNK].tolist())
        k = len(items)
        out['tok'].append(np.asarray(items, np.int32))
        for f in ('day', 'dom', 'grp', 'vis'):
            out[f].append(np.full(k, p[f][a], FIELDS[f]))
    return {k: np.concatenate(v) for k, v in out.items()}


def _arm_chunk(args):
    cfg, arm, lo, hi, part = args
    mode, rules = load_rules(cfg, arm)
    st = Store(cfg, 'atomic')
    res = {k: [] for k in FIELDS}
    n = np.zeros(hi - lo, np.int64)
    for j, i in enumerate(range(lo, hi)):
        p = st.get(i, keys=('tok', 'day', 'dom', 'grp', 'vis', 'rawpos'))
        m = apply_merges_patient(p, mode, rules)
        n[j] = len(m['tok'])
        for k in FIELDS:
            res[k].append(m[k])
    np.savez(part, n=n, **{k: (np.concatenate(v) if v else np.zeros(0, FIELDS[k])) for k, v in res.items()})
    return part


def build_arm(cfg, arm, log, workers=None):
    t0 = time.time()
    st = Store(cfg, 'atomic')
    N = len(st)
    part_dir = work(cfg, 'store', f'_parts_{arm}', mkdir=True)
    step = max(1, N // ((workers or cfg['preprocess']['workers']) * 8))
    jobs = [(cfg, arm, lo, min(N, lo + step), os.path.join(part_dir, f'{lo:09d}.npz')) for lo in range(0, N, step)]
    with ProcessPoolExecutor(workers or cfg['preprocess']['workers']) as ex:
        parts = list(ex.map(_arm_chunk, jobs))
    ns = np.concatenate([np.load(p)['n'] for p in parts])
    offsets = np.r_[0, np.cumsum(ns)].astype(np.int64)
    d = work(cfg, 'store', arm, mkdir=True)
    arrs = {k: np.lib.format.open_memmap(os.path.join(d, f'{k}.npy'), 'w+', t, (int(offsets[-1]),)) for k, t in FIELDS.items()}
    o = 0
    for p in parts:
        z = np.load(p)
        m = int(z['n'].sum())
        for k in FIELDS:
            arrs[k][o:o + m] = z[k]
        o += m
    for v in arrs.values():
        v.flush()
    np.save(os.path.join(d, 'offsets.npy'), offsets)
    ratio = float(offsets[-1] / max(1, st.offsets[-1]))
    dump_json({'arm': arm, 'n_tokens': int(offsets[-1]), 'atomic_tokens': int(st.offsets[-1]),
               'token_ratio_vs_atomic': ratio, 'minutes': round((time.time() - t0) / 60, 1)}, os.path.join(d, 'meta.json'))
    import shutil
    shutil.rmtree(part_dir, ignore_errors=True)
    log.info(f'{arm}: {int(offsets[-1])} tokens (ratio {ratio:.3f} vs atomic) -> {d}')


def main():
    ap = base_parser(__doc__)
    ap.add_argument('what', choices=['vocab', 'atomic', 'arm'])
    ap.add_argument('--arm', default=None)
    ap.add_argument('--workers', type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    log = get_logger('store', cfg)
    if a.what == 'vocab':
        build_vocab(cfg, log)
    elif a.what == 'atomic':
        build_atomic(cfg, log)
    else:
        assert a.arm and a.arm != 'atomic'
        build_arm(cfg, a.arm, log, a.workers)


if __name__ == '__main__':
    main()
