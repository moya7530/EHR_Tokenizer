"""Steps 4–6 — merge-training corpus, merge training, vocabulary assembly.

corpus : one line per merge group (visit x day x domain) of the TRAIN patients of tokenizer sites,
         per merge domain; 'sorted' (token-id order) and 'raw' (source-record order) versions of the
         same groups. Domains with more than tokenizer.max_group_lines groups are subsampled once
         (random.Random(0).sample, as the MIMIC pipeline trainer did with 1M lines), and the same
         subsample is used by every trainer, so tau keeps the MIMIC meaning (frequency in <= 1M groups).
train  : EHR (set-aware) merges on the ehr_order lines (raw = source order), up to merge_cap, stop below min(taus);
         BPE (adjacent, frequency) and Random (adjacent, uniform) on the bpe_order lines with the
         SAME per-domain number of merges as EHR at min(taus).
assemble: arms (vocab.json + merge_rules.json in <work>/vocab/<arm>/):
           ehr_tau<t>  EHR merges learned with frequency >= t (= training with stopping threshold t)
           bpe_m<t>    first n_d BPE merges, n_d = per-domain merge count of ehr_tau<t> (merge-matched, Table V)
           random_m<t> first n_d Random merges, t = tokenizer.random_match_tau
         Atomic ids are kept; merged tokens get new ids after the atomic vocabulary.
compmatch: bpe_c<main_tau> = compression-matched BPE. Per merge domain, the shortest prefix of the BPE
         merge order whose token count on the merge corpus lines is <= that of ehr_tau<main_tau> (counted with
         the store encoders merge_set / merge_adjacent). When the learned BPE list is too short, BPE is trained
         further on the same lines (deterministic, so the learned list is a prefix of the longer one; up to
         compression_match.max_merges). Table: <work>/merges/main/compmatch.json.

Usage:
  python -m kumc_ehr.merges corpus   --config C [--set main|overlap]
  python -m kumc_ehr.merges train    --config C [--set main|overlap] [--domains drug ...]
  python -m kumc_ehr.merges assemble --config C [--set main|overlap]
  python -m kumc_ehr.merges compmatch --config C
'main' uses tokenizer.train_sites; 'overlap' uses tokenizer.overlap_sites (EHR only, arms ehr3_tau<t>; vocab
overlap). Both use the Anam+Guro atomic vocabulary, so the overlap is measured over codes of that vocabulary
(codes seen only at Ansan are UNK and never merged).
"""
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .common import DOMAIN_ID, arm_dir, base_parser, dump_json, get_logger, load_config, load_json, work
from .store import UNK, Store, load_vocab, merge_adjacent, merge_set
from .trainers import AdjacentBPETokenizer, EHRMergeTrainer


def set_sites(cfg, which):
    return cfg['tokenizer']['train_sites'] if which == 'main' else cfg['tokenizer']['overlap_sites']


def _chunk_groups(st, pidx):
    """Atomic arrays of the given patients + merge-group boundaries (groups never cross patients)."""
    lo, hi = st.offsets[pidx], st.offsets[pidx + 1]
    n = hi - lo
    idx = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi)]) if n.sum() else np.zeros(0, np.int64)
    tok = np.asarray(st.a['tok'][idx]); dom = np.asarray(st.a['dom'][idx])
    grp = np.asarray(st.a['grp'][idx]); raw = np.asarray(st.a['rawpos'][idx])
    pstart = np.zeros(len(idx), bool)
    pos = np.cumsum(np.r_[0, n[:-1]])[n > 0]
    pstart[pos] = True
    gstart = np.r_[True, grp[1:] != grp[:-1]] | pstart if len(idx) else np.zeros(0, bool)
    starts = np.nonzero(gstart)[0]
    ends = np.r_[starts[1:], len(idx)]
    return tok, raw, starts, ends, dom[starts]


def build_corpus(cfg, which, log, chunk=20000):
    """Two passes over patient chunks (bounded memory): count groups per domain, draw the subsample of
    group ordinals (random.Random(0).sample, kept in sampled order as the MIMIC trainer), then write it."""
    pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'))
    base = pt[(pt.split == 'train') & pt.site.isin(set_sites(cfg, which))]
    mv = int(cfg['tokenizer'].get('min_visits') or 0)   # same patient rule as pretraining (original KUMC corpus)
    sel = base.loc[base['n_visits'] >= mv, 'pidx'].to_numpy() if 'n_visits' in base else base['pidx'].to_numpy()
    log.info(f'corpus {which}: {len(base):,} train patients -> {len(sel):,} with >= {mv} visits with events')
    st = Store(cfg, 'atomic')
    doms = cfg['tokenizer']['merge_domains']
    did = {d: DOMAIN_ID[d] for d in doms}
    chunks = [sel[i:i + chunk] for i in range(0, len(sel), chunk)]
    total = {d: 0 for d in doms}
    for c in chunks:
        gdom = _chunk_groups(st, c)[4]
        for d in doms:
            total[d] += int((gdom == did[d]).sum())
    cap = int(cfg['tokenizer'].get('max_group_lines') or 0)
    slot = {}
    for d in doms:
        n = total[d]
        order = random.Random(0).sample(range(n), cap) if cap and n > cap else range(n)
        slot[d] = np.full(n, -1, np.int64)
        slot[d][np.asarray(order, np.int64)] = np.arange(len(order))
    lines = {d: [None] * int((slot[d] >= 0).sum()) for d in doms}
    sizes = {d: [] for d in doms}
    seen = {d: 0 for d in doms}
    for c in chunks:
        tok, raw, starts, ends, gdom = _chunk_groups(st, c)
        for d in doms:
            gi = np.nonzero(gdom == did[d])[0]
            pos = slot[d][seen[d]:seen[d] + len(gi)]
            seen[d] += len(gi)
            for g, k in zip(gi[pos >= 0], pos[pos >= 0]):
                x, y = starts[g], ends[g]
                t, r = tok[x:y], raw[x:y]
                keep = t != UNK                     # codes outside the atomic vocab never enter merges
                t, r = t[keep], r[keep]
                lines[d][k] = (' '.join(map(str, t)), ' '.join(map(str, t[np.argsort(r, kind='stable')])))
                sizes[d].append(len(t))
    out = work(cfg, 'corpus', which, mkdir=True)
    meta = {'sites': set_sites(cfg, which), 'patients': int(len(sel)), 'domains': {}}
    for d in doms:
        with open(os.path.join(out, f'sorted_{d}.txt'), 'w') as fs, open(os.path.join(out, f'raw_{d}.txt'), 'w') as fr:
            for ls, lr in lines[d]:
                fs.write(ls + '\n')
                fr.write(lr + '\n')
        z = np.asarray(sizes[d], np.int64)
        meta['domains'][d] = {'groups_total': total[d], 'groups_used': int(len(z)), 'groups_ge2': int((z >= 2).sum()),
                              'group_size_mean': float(z.mean()) if len(z) else 0.0,
                              'group_size_p99': float(np.percentile(z, 99)) if len(z) else 0.0,
                              'group_size_max': int(z.max()) if len(z) else 0,
                              'initial_pairs_sum': int((z * (z - 1) // 2).sum())}
        log.info(f'corpus[{which}] {d}: {meta["domains"][d]}')
    dump_json(meta, os.path.join(out, 'meta.json'))


def _read(path):
    with open(path) as f:
        return [l.rstrip('\n') for l in f if l.strip()]


def _train_domain(args):
    cfg, which, d = args
    tc = cfg['tokenizer']
    cdir = work(cfg, 'corpus', which)
    mdir = work(cfg, 'merges', which, mkdir=True)
    logs = []
    log = lambda m: logs.append(m)
    t0 = time.time()
    # every trainer reads the source-order lines (tokenizer.ehr_order / bpe_order: raw). The EHR trainer counts
    # unordered pairs, so the line order only changes which pair wins a frequency tie.
    ehr = EHRMergeTrainer(domain=d, log=log).train(_read(os.path.join(cdir, f'{tc.get("ehr_order", "raw")}_{d}.txt')),
                                                    tc['merge_cap'], min_freq=min(tc['taus']))
    n = len(ehr.merge_pairs)
    dump_json({'rules': ehr.merge_pairs, 'freq': [ehr.vocab[r[2]] for r in ehr.merge_pairs]},
              os.path.join(mdir, f'ehr_{d}.json'))
    res = {'domain': d, 'ehr_merges': n, 'ehr_sec': round(time.time() - t0)}
    if which == 'main':
        lines = _read(os.path.join(cdir, f'{tc["bpe_order"]}_{d}.txt'))
        for kind, strat in (('bpe', 'frequency'), ('random', 'random')):
            t1 = time.time()
            tok = AdjacentBPETokenizer(domain=d, selection_strategy=strat, seed=tc['random_seed'], log=log)
            tok.train_adjacent(lines, target_merges=n)
            dump_json({'rules': tok.merge_pairs, 'freq': [tok.adj_vocab[r[2]] for r in tok.merge_pairs]},
                      os.path.join(mdir, f'{kind}_{d}.json'))
            res[f'{kind}_merges'] = len(tok.merge_pairs)
            res[f'{kind}_sec'] = round(time.time() - t1)
    res['log'] = logs[-5:]
    dump_json(res, os.path.join(mdir, f'meta_{d}.json'))
    return res


def train(cfg, which, domains, log):
    domains = domains or cfg['tokenizer']['merge_domains']
    with ProcessPoolExecutor(int(cfg['tokenizer'].get('merge_workers') or len(domains))) as ex:
        for r in ex.map(_train_domain, [(cfg, which, d) for d in domains]):
            log.info(f'train[{which}] {r}')


def _assemble_one(cfg, which, arm, kind, keep_n, log):
    """keep_n: {domain: number of learned merges to keep (prefix of the learned order)}."""
    names = load_vocab(cfg, 'atomic')
    n_atomic = len(names)
    name2id = {str(i): i for i in range(n_atomic)}
    merged, rules_id, per_dom, shared = [], {}, {}, 0
    for d in cfg['tokenizer']['merge_domains']:
        spec = load_json(work(cfg, 'merges', which, f'{kind}_{d}.json'))
        out = []
        if len(spec['rules']) < keep_n[d]:
            raise ValueError(f'{arm}/{d}: only {len(spec["rules"])} {kind} merges learned, {keep_n[d]} needed '
                             f'(trainer ran out of pairs) — the arms would not be merge-matched')
        for a, b, new in spec['rules'][:keep_n[d]]:
            if new in name2id:            # adjacent BPE can reach one code span through two merge orders
                shared += 1
            else:
                name2id[new] = n_atomic + len(merged)
                merged.append(new)
            out.append([name2id[a], name2id[b], name2id[new]])
        rules_id[str(DOMAIN_ID[d])] = out
        per_dom[d] = len(out)
    d = arm_dir(cfg, arm)
    os.makedirs(d, exist_ok=True)
    dump_json({'names': names + [f'merge:{m}' for m in merged]}, os.path.join(d, 'vocab.json'))
    dump_json({'mode': 'set' if kind == 'ehr' else 'adjacent', 'rules': rules_id}, os.path.join(d, 'merge_rules.json'))
    meta = {'arm': arm, 'kind': kind, 'merge_set': which, 'n_tokens': n_atomic + len(merged), 'n_atomic': n_atomic,
            'n_merged': len(merged), 'per_domain_rules': per_dom, 'rules_sharing_a_token': shared}
    dump_json(meta, os.path.join(d, 'meta.json'))
    log.info(f'assemble {meta}')
    return per_dom


def assemble(cfg, which, log):
    tc = cfg['tokenizer']
    pre = '' if which == 'main' else 'ehr3_'
    counts = {}
    for t in tc['taus']:
        keep = {}
        for d in tc['merge_domains']:
            f = load_json(work(cfg, 'merges', which, f'ehr_{d}.json'))['freq']
            assert all(x >= y for x, y in zip(f, f[1:])), f'{d}: EHR merge frequency not monotone'
            keep[d] = sum(1 for x in f if x >= t)
        counts[t] = keep
        _assemble_one(cfg, which, f'{pre}tau{t}' if pre else f'ehr_tau{t}', 'ehr', keep, log)
    if which == 'main':
        for t in tc['taus']:
            _assemble_one(cfg, which, f'bpe_m{t}', 'bpe', counts[t], log)
        _assemble_one(cfg, which, f'random_m{tc["random_match_tau"]}', 'random', counts[tc['random_match_tau']], log)
    dump_json({str(t): c for t, c in counts.items()}, work(cfg, 'merges', which, 'ehr_counts_by_tau.json'))


def _set_tokens(lines, rules):
    """Tokens of the corpus lines (Counter) under EHR rules, with the store encoder (merge_set)."""
    partners = {}
    for rank, (a, b, new) in enumerate(rules):
        partners.setdefault(a, []).append((b, rank, new))
        partners.setdefault(b, []).append((a, rank, new))
    return sum(c * (len(merge_set(l.split(), partners)) if ' ' in l else 1) for l, c in lines.items())


def _adj_tokens(lines, rules, n):
    """Tokens of the corpus lines under the first n adjacent rules, with the store encoder (merge_adjacent)."""
    r = {(a, b): (k, new) for k, (a, b, new) in enumerate(rules[:n])}
    return sum(c * (len(merge_adjacent(l.split(), r)) if ' ' in l else 1) for l, c in lines.items())


def _compmatch_domain(args):
    cfg, d, n_ehr = args
    tc, cm = cfg['tokenizer'], cfg.get('compression_match') or {}
    t0 = time.time()
    mdir = work(cfg, 'merges', 'main')
    text = _read(os.path.join(work(cfg, 'corpus', 'main'), f'{tc["bpe_order"]}_{d}.txt'))
    lines = Counter(text)
    n0 = sum(c * len(l.split()) for l, c in lines.items())
    target = _set_tokens(lines, load_json(os.path.join(mdir, f'ehr_{d}.json'))['rules'][:n_ehr])
    spec = load_json(os.path.join(mdir, f'bpe_{d}.json'))
    learned, rules, freq = len(spec['rules']), spec['rules'], spec['freq']
    cache = {}

    def f(n):
        if n not in cache:
            cache[n] = _adj_tokens(lines, rules, n)
        return cache[n]

    max_merges, extended, prefix_ok, tries = int(cm.get('max_merges', 20000)), False, True, 0
    while f(len(rules)) > target and len(rules) < max_merges and tries < 10:
        # train further on the same lines (deterministic: the learned list is a prefix of the longer one). First try:
        # until the summed pair frequency (~ token reduction) reaches the needed reduction; then +20% merges per try
        # (later merges reduce little, so a reduction margin would add many merges)
        tok = AdjacentBPETokenizer(domain=d, selection_strategy='frequency', seed=tc['random_seed'], log=lambda m: None)
        if tries == 0:
            tok.train_adjacent(text, target_merges=max_merges, stop_reduction=max(n0 - target, sum(freq)) + 1)
        else:
            tok.train_adjacent(text, target_merges=min(max_merges, int(len(rules) * 1.2) + 10))
        tries += 1
        if len(tok.merge_pairs) <= len(rules):
            break                                  # no more pairs
        prefix_ok = tok.merge_pairs[:learned] == spec['rules']
        rules, freq, extended = tok.merge_pairs, [tok.adj_vocab[r[2]] for r in tok.merge_pairs], True
        cache.clear()
    L = len(rules)
    if n0 <= target:
        n = 0
    elif f(L) > target:
        n = L                                      # not reachable: keep every merge
    else:
        cum = np.cumsum(freq)
        lo, hi = 0, min(L, int(np.searchsorted(cum, n0 - target)) + 1)   # pair-count estimate as the start
        while f(hi) > target:
            lo, hi = hi, min(L, int(hi * 1.25) + 1)
        while hi - lo > 1:                         # f is non-increasing in n; f(lo) > target >= f(hi)
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if f(mid) <= target else (mid, hi)
        n = hi
    dump_json({'rules': rules, 'freq': freq}, os.path.join(mdir, f'bpe_cm_{d}.json'))
    return {'domain': d, 'corpus_tokens': int(n0), 'ehr_merges': int(n_ehr), 'ehr_tokens': int(target),
            'bpe_learned': learned, 'bpe_extended_to': L if extended else None, 'prefix_consistent': prefix_ok,
            'bpe_merges': int(n), 'bpe_tokens': int(f(n)), 'reached': bool(f(n) <= target),
            'evaluations': len(cache), 'sec': round(time.time() - t0)}


def compmatch(cfg, log):
    """Compression-matched BPE arm bpe_c<main_tau> (see the module docstring)."""
    tc = cfg['tokenizer']
    t, doms = tc['main_tau'], tc['merge_domains']
    f = work(cfg, 'merges', 'main', 'ehr_counts_by_tau.json')
    if os.path.isfile(f) and str(t) in load_json(f):
        counts = load_json(f)[str(t)]
    else:
        counts = {d: sum(1 for x in load_json(work(cfg, 'merges', 'main', f'ehr_{d}.json'))['freq'] if x >= t)
                  for d in doms}
    with ProcessPoolExecutor(int(tc.get('merge_workers') or len(doms))) as ex:
        res = list(ex.map(_compmatch_domain, [(cfg, d, counts[d]) for d in doms]))
    for r in res:
        log.info(f'compmatch {r}')
        if not r['prefix_consistent']:
            log.warning(f"{r['domain']}: the longer BPE run does not start with the learned BPE merges")
        if not r['reached']:
            log.warning(f"{r['domain']}: BPE does not reach the EHR token count with {r['bpe_merges']} merges")
    tot = {k: sum(r[k] for r in res) for k in ('corpus_tokens', 'ehr_tokens', 'bpe_tokens', 'ehr_merges', 'bpe_merges')}
    log.info(f'compmatch total {tot}')
    _assemble_one(cfg, 'main', f'bpe_c{t}', 'bpe_cm', {r['domain']: r['bpe_merges'] for r in res}, log)
    dump_json({'main_tau': t, 'domains': res, 'total': tot}, work(cfg, 'merges', 'main', 'compmatch.json'))


def main():
    ap = base_parser(__doc__)
    ap.add_argument('what', choices=['corpus', 'train', 'assemble', 'compmatch'])
    ap.add_argument('--set', default='main', choices=['main', 'overlap'])
    ap.add_argument('--domains', nargs='*', default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    log = get_logger(f'merges_{a.what}', cfg)
    if a.what == 'corpus':
        build_corpus(cfg, a.set, log)
    elif a.what == 'train':
        train(cfg, a.set, a.domains, log)
    elif a.what == 'compmatch':
        compmatch(cfg, log)
    else:
        assemble(cfg, a.set, log)


if __name__ == '__main__':
    main()
