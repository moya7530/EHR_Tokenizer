"""Step 9 — tokenized downstream inputs for one arm (aligned with tasks/samples.parquet rows).

Input of a sample = every token of the patient with day <= pred_day (optionally only the last k
visits), gender token kept, most recent tokens kept so that CLS + gender + body + EOS <= 512.
--truncate oldest (sensitivity analysis, cache <name>_oldest): keep the FIRST tokens instead; EOS is cut when truncated.

--trunc_first (cache <name>_tf, the "truncate, then merge" control): the ELEMENT
input of the sample is cut first (the most recent atomic tokens that fit, exactly the body of the atomic cache)
and the arm's merges are applied to those tokens only, so the arm sees the same events as the element arm for
every sample, truncated or not. The one group cut by the length limit is merged over the codes that remain.
n_tok is the atomic count before the cut (same truncated samples as the atomic cache).

Output <work>/cache/<arm>[_k<k>][_dec][_oldest][_tf]/:
  ids.npy int32 [N, L], vdate.npy int32 [N, L], dom.npy int8 [N, L]   (PAD = 0 filled)
  length.npy int16 [N]   real tokens incl. CLS and EOS
  n_tok.npy int32 [N]    gender + body tokens before truncation (n_tok <= max_len - 2 -> untruncated)
  n_vis.npy int16 [N]    visits with day <= pred_day (after the last-k cut, before the 512 truncation)
  meta.json

Usage: python -m kumc_ehr.cache --config C --arm ehr_tau5000 [--last_k_visits 5] [--decoder] [--truncate oldest] [--trunc_first]
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .common import base_parser, dump_json, get_logger, load_config, work
from .seq import assemble, recent_body
from .store import Store, apply_merges_patient, load_rules

_ST, _PT, _A, _TF = None, None, None, None


def _init(cfg, arm, args):
    global _ST, _PT, _A, _TF
    if args[3]:                                   # trunc_first: atomic tokens in, the arm's merges applied per sample
        _ST = Store(cfg, 'atomic')
        _TF = load_rules(cfg, arm)
    else:
        _ST = Store(cfg, arm)
    _PT = pd.read_parquet(work(cfg, 'store', 'patients.parquet')).set_index('pidx')
    _A = (cfg['sequence']['max_len'], args)


def cut(p, pred_day, k=None):
    m = p['day'] <= pred_day
    if k:
        v = p['vis'][m]
        if len(v):
            keep_v = np.unique(v)[-k:]
            m &= np.isin(p['vis'], keep_v)
    return {f: x[m] for f, x in p.items()}


def _work(rows):
    L, (k, decoder, trunc, tf) = _A
    out = []
    for sample, pidx, pred_day in rows:
        pr = _PT.loc[pidx]
        if tf:
            p = cut(_ST.get(pidx, keys=('tok', 'day', 'dom', 'grp', 'vis', 'rawpos')), pred_day, k)
            n_tok, n_vis = 1 + len(p['tok']), len(np.unique(p['vis']))
            room = L - (2 if decoder else 3)      # body positions of the element input (seq.recent_body)
            if len(p['tok']) > room:
                p = {f: x[-room:] for f, x in p.items()}
            m = apply_merges_patient(p, *_TF)
            ids, vd, dm = assemble(int(pr.gender_tok), m['tok'], m['day'], m['dom'], int(pr.birth_day), L, cls=not decoder)
            out.append((sample, ids, vd, dm, n_tok, n_vis))
            continue
        p = cut(_ST.get(pidx), pred_day, k)
        n_tok = 1 + len(p['tok'])
        if trunc == 'oldest':
            tok, day, dom = p['tok'], p['day'], p['dom']   # assemble keeps the first max_len positions
        else:
            tok, day, dom = recent_body(p['tok'], p['day'], p['dom'], L, cls=not decoder)
        ids, vd, dm = assemble(int(pr.gender_tok), tok, day, dom, int(pr.birth_day), L, cls=not decoder)
        out.append((sample, ids, vd, dm, n_tok, len(np.unique(p['vis']))))
    return out


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--last_k_visits', type=int, default=0)
    ap.add_argument('--decoder', action='store_true', help='no CLS (GPT-2 / LLaMA3 input)')
    ap.add_argument('--truncate', default='recent', choices=['recent', 'oldest'],
                    help='which end of a too-long input is kept (oldest = sensitivity analysis, cache <name>_oldest)')
    ap.add_argument('--trunc_first', action='store_true',
                    help='cut the element (atomic) input first, then apply the merges (cache <name>_tf)')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    assert not (a.trunc_first and (a.truncate == 'oldest' or a.arm == 'atomic')), \
        '--trunc_first is for a merged arm with the recent-token input (the atomic arm is the element input itself)'

    cfg = load_config(a.config)
    log = get_logger('cache', cfg)
    L = cfg['sequence']['max_len']
    s = pd.read_parquet(work(cfg, 'tasks', 'samples.parquet'), columns=['sample', 'pidx', 'pred_day'])
    name = (a.arm + (f'_k{a.last_k_visits}' if a.last_k_visits else '') + ('_dec' if a.decoder else '')
            + ('_oldest' if a.truncate == 'oldest' else '') + ('_tf' if a.trunc_first else ''))
    d = work(cfg, 'cache', name, mkdir=True)
    N = len(s)
    mm = lambda n, t, sh: np.lib.format.open_memmap(os.path.join(d, f'{n}.npy'), 'w+', t, sh)
    ids, vd, dom = mm('ids', np.int32, (N, L)), mm('vdate', np.int32, (N, L)), mm('dom', np.int8, (N, L))
    length, n_tok, n_vis = mm('length', np.int16, (N,)), mm('n_tok', np.int32, (N,)), mm('n_vis', np.int16, (N,))
    rows = list(zip(s['sample'], s['pidx'], s['pred_day']))
    chunks = [rows[i:i + 2000] for i in range(0, N, 2000)]
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(cfg, a.arm, (a.last_k_visits or None, a.decoder, a.truncate, a.trunc_first))) as pool:
        for res in pool.imap_unordered(_work, chunks):
            for sample, x, v, dm, nt, nv in res:
                n = len(x)
                ids[sample, :n], vd[sample, :n], dom[sample, :n] = x, v, dm
                length[sample], n_tok[sample], n_vis[sample] = n, nt, nv
    for x in (ids, vd, dom, length, n_tok, n_vis):
        x.flush()
    room = L - (2 if a.decoder else 3) + 1                   # gender + body that fit
    meta = {'arm': a.arm, 'last_k_visits': a.last_k_visits, 'decoder': a.decoder, 'truncate': a.truncate,
            'trunc_first': a.trunc_first, 'samples': N,
            'truncated_frac': float((np.asarray(n_tok) > room).mean()), 'mean_length': float(np.asarray(length).mean()),
            'minutes': round((time.time() - t0) / 60, 1)}
    dump_json(meta, os.path.join(d, 'meta.json'))
    log.info(f'{name}: {meta}')


if __name__ == '__main__':
    main()
