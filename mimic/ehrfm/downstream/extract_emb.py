"""Embeddings of every downstream sample from one frozen pretrained checkpoint.

emb_mean.npy = mean over the real tokens (CLS excluded), emb.npy = CLS (encoders) or the last real token (decoders).

Usage: python -m ehrfm.downstream.extract_emb --backbone our --arm ehr_tau5000 --ckpt runs/<run>/checkpoint-<step> --out runs/<run>/emb
"""
import argparse
import json
import os

import numpy as np
import torch

from ..models import build_model
from ..paths import data

EMBEDDING_KEY = {'our': 'bert.embeddings.word_embeddings.weight',
                 'cehr': 'bert.cehr_bert_embeddings.concept_embeddings.weight',
                 'gpt': 'model.transformer.wte.weight', 'llama': 'model.model.embed_tokens.weight'}


def encode(model, backbone, x, v, d, m):
    """-> hidden states [B, L, H] and the mask of the tokens that are averaged."""
    if backbone in ('gpt', 'llama'):                        # pretrained without CLS
        x, m = x[:, 1:], m[:, 1:]
        return model.base(input_ids=x, attention_mask=m).last_hidden_state, m
    if backbone == 'cehr':
        seg, z = m * 2, torch.zeros_like(x)
        seg[:, 0] = 0
        h = model.bert(input_ids=x, attention_mask=m, ages=z, dates=v, visit_concept_orders=z, concept_values=z.float(),
                       concept_value_masks=z.float(), visit_segments=seg).last_hidden_state
    else:
        h, _ = model.bert(x, v, d, m, output_all_encoded_layers=False)
    w = m.clone()
    w[:, 0] = 0
    return h, w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', choices=list(EMBEDDING_KEY), required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--history', action='store_true')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=128)
    a = ap.parse_args()
    cache = data('cache', a.arm + ('_history' if a.history else ''))
    ids, vd, dom = (np.load(f'{cache}/{k}.npy', mmap_mode='r') for k in ('ids', 'vdate', 'dom'))
    length = np.load(f'{cache}/length.npy')
    sd = torch.load(os.path.join(a.ckpt, 'pytorch_model.bin'), map_location='cpu', weights_only=False)
    vocab_size = sd[EMBEDDING_KEY[a.backbone]].shape[0]
    model = build_model(a.backbone, vocab_size)
    missing = [k for k in model.load_state_dict(sd, strict=False).missing_keys if not k.startswith('cls.')]
    assert not missing, f'missing weights: {missing[:5]}'
    model.to(a.device).eval()
    os.makedirs(a.out, exist_ok=True)
    order, emb, emb_mean = np.argsort(length, kind='stable'), None, None
    put = lambda arr, idx: torch.from_numpy(arr[idx].astype(np.int64)).to(a.device)
    with torch.no_grad():
        for b in range(0, len(order), a.batch_size):
            idx = np.sort(order[b:b + a.batch_size])
            L = int(length[idx].max())
            x, v, d = (put(arr[:, :L], idx) for arr in (ids, vd, dom))
            m = (torch.arange(L, device=x.device)[None] < put(length, idx)[:, None]).long()
            h, w = encode(model, a.backbone, x, v, d, m)
            first = h[:, 0] if a.backbone in ('our', 'cehr') else h[torch.arange(len(idx)), (w.sum(1) - 1).clamp_min(0)]
            mean = (h * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)
            if emb is None:
                mm = lambda f: np.lib.format.open_memmap(f'{a.out}/{f}', 'w+', np.float16, (len(length), h.shape[-1]))
                emb, emb_mean = mm('emb.npy'), mm('emb_mean.npy')
            emb[idx], emb_mean[idx] = first.float().cpu().numpy(), mean.float().cpu().numpy()
    emb.flush()
    emb_mean.flush()
    assert np.isfinite(emb).all() and np.isfinite(emb_mean).all(), 'non-finite embeddings'
    with open(f'{a.out}/meta.json', 'w') as f:
        json.dump({'backbone': a.backbone, 'arm': a.arm, 'ckpt': a.ckpt, 'samples': len(length)}, f)


if __name__ == '__main__':
    main()
