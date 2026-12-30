"""Step 11 — frozen embeddings of every downstream sample.

our, cehr  : emb.npy = CLS output, emb_mean.npy = mean over real tokens with CLS excluded (primary pooling)
gpt, llama : emb.npy = last real token,  emb_mean.npy = mean over real tokens (cache built with --decoder)

Usage: python -m kumc_ehr.extract --config C --run <work>/runs/our_ehr_tau5000_s42 --arm ehr_tau5000 [--cache_name ehr_tau5000_k5]
Output: <run>/emb/<cache_name>/{emb.npy, emb_mean.npy, meta.json}
"""
import os
import time

import numpy as np
import torch

from .common import DECODERS, base_parser, cache_name, dump_json, load_config, load_json, work
from .model import build, hidden_size


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--run', required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--cache_name', default=None, help='default: <arm> (our, cehr) or <arm>_dec (gpt, llama)')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--ckpt', default=None, help='default <run>/final/pytorch_model.bin')
    a = ap.parse_args()
    cfg = load_config(a.config)
    meta_run = load_json(os.path.join(a.run, 'final', 'meta.json'))
    bb = meta_run['backbone']
    assert meta_run['arm'] == a.arm, f"run arm {meta_run['arm']} != --arm {a.arm}"
    cname = a.cache_name or cache_name(bb, a.arm)
    c = work(cfg, 'cache', cname)
    ids = np.load(f'{c}/ids.npy', mmap_mode='r')
    vd = np.load(f'{c}/vdate.npy', mmap_mode='r')
    dom = np.load(f'{c}/dom.npy', mmap_mode='r')
    length = np.load(f'{c}/length.npy').astype(np.int64)
    n = len(length)
    model = build(bb, meta_run['vocab_size'], cfg['sequence']['max_len'])
    sd = torch.load(a.ckpt or os.path.join(a.run, 'final', 'pytorch_model.bin'), map_location='cpu', weights_only=False)
    missing, _ = model.load_state_dict(sd, strict=False)
    assert not missing, f'missing weights: {missing[:5]}'
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    model.to(dev).eval()
    out = os.path.join(a.run, 'emb', cname)
    os.makedirs(out, exist_ok=True)
    H = hidden_size(bb)
    emb = np.lib.format.open_memmap(f'{out}/emb.npy', 'w+', np.float16, (n, H))
    emb_mean = np.lib.format.open_memmap(f'{out}/emb_mean.npy', 'w+', np.float16, (n, H))
    order = np.argsort(length, kind='stable')
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, n, a.batch_size):
            idx = np.sort(order[b:b + a.batch_size])
            L = int(length[idx].max())
            x = torch.from_numpy(ids[idx, :L].astype(np.int64)).to(dev)
            assert int(x.max()) < meta_run['vocab_size'], 'token id beyond the checkpoint vocabulary'
            m = (torch.arange(L, device=dev)[None] < torch.from_numpy(length[idx]).to(dev)[:, None]).long()
            if bb not in DECODERS:
                v = torch.from_numpy(vd[idx, :L].astype(np.int64)).to(dev)
                d = torch.from_numpy(dom[idx, :L].astype(np.int64)).to(dev)
                seq = model.encode(x, m, v, d)
                emb[idx] = seq[:, 0].float().cpu().numpy().astype(np.float16)
                w = m.float()
                w[:, 0] = 0
            else:
                seq = model.encode(x, m)
                last = (m.sum(1) - 1).clamp_min(0)
                emb[idx] = seq[torch.arange(len(idx), device=dev), last].float().cpu().numpy().astype(np.float16)
                w = m.float()
            mean = (seq * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)
            emb_mean[idx] = mean.float().cpu().numpy().astype(np.float16)
    emb.flush(); emb_mean.flush()
    assert np.isfinite(emb[:]).all() and np.isfinite(emb_mean[:]).all(), 'non-finite embeddings'
    dump_json({'run': os.path.abspath(a.run), 'arm': a.arm, 'backbone': bb, 'cache': cname, 'n': n,
               'poolings': {'emb.npy': 'last real token' if bb in DECODERS else 'cls',
                            'emb_mean.npy': 'mean over real tokens' + ('' if bb in DECODERS else ' (CLS excluded)')},
               'minutes': round((time.time() - t0) / 60, 1)}, f'{out}/meta.json')
    print(f'{out}: {n} samples ({(time.time()-t0)/60:.1f} min)')


if __name__ == '__main__':
    main()
