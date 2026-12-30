# Same module as mimic/ehrfm/downstream/fastmetrics.py.
"""Batched, sample-weighted AUROC / average precision on GPU (for the 25-label bootstrap).

Identical to sklearn roc_auc_score / average_precision_score with sample_weight: scores are
sorted once, tied scores form one threshold, and every bootstrap resample is a weight vector
(count of the patient's draws; zero weight = not drawn), so a batch of B resamples is one
cumulative sum over a [B, n] matrix.  Verified against sklearn in test_fastmetrics().
"""
import numpy as np
import torch


def weighted_auc_ap(y, p, W):
    """y [n] {0,1}, p [n] scores, W [B, n] non-negative weights (torch, same device).
    Returns (auroc [B], ap [B]) as float64 tensors (NaN where a resample has one class only)."""
    order = torch.argsort(p, descending=True, stable=True)
    ps, ys = p[order], y[order].to(torch.float64)
    last = torch.ones_like(ps, dtype=torch.bool)
    last[:-1] = ps[1:] != ps[:-1]                          # last element of each tie group
    Wo = W[:, order].to(torch.float64)
    tp = torch.cumsum(Wo * ys, 1)[:, last]
    fp = torch.cumsum(Wo * (1 - ys), 1)[:, last]
    P, N = tp[:, -1:], fp[:, -1:]
    tpr, fpr = tp / P, fp / N
    z = torch.zeros_like(P)
    tpr0, fpr0 = torch.cat([z, tpr], 1), torch.cat([z, fpr], 1)
    auc = ((fpr0[:, 1:] - fpr0[:, :-1]) * (tpr0[:, 1:] + tpr0[:, :-1]) / 2).sum(1)
    prec = torch.where(tp + fp > 0, tp / (tp + fp).clamp_min(1e-300), torch.zeros_like(tp))
    rec0 = torch.cat([z, tp / P], 1)
    ap = ((rec0[:, 1:] - rec0[:, :-1]) * prec).sum(1)
    bad = (P[:, 0] == 0) | (N[:, 0] == 0)
    auc[bad], ap[bad] = float('nan'), float('nan')
    return auc, ap


def macro_boot(Y, probs, weights, dev, batch=100):
    """Y [n, K] 0/1, probs [S, n, K] (probe seeds), weights iterable of [n] count vectors.
    Returns dict metric -> np.array [n_boot] of the seed-mean macro AUROC / AUPRC."""
    Yt = torch.as_tensor(np.asarray(Y), device=dev)
    Pt = torch.as_tensor(np.asarray(probs, dtype=np.float32), device=dev)
    out = {'AUROC': [], 'AUPRC': []}
    buf = []

    def flush():
        W = torch.as_tensor(np.stack(buf), device=dev)
        auc = torch.zeros(len(buf), dtype=torch.float64, device=dev)
        ap = torch.zeros_like(auc)
        for s in range(Pt.shape[0]):
            for k in range(Yt.shape[1]):
                a, b = weighted_auc_ap(Yt[:, k], Pt[s, :, k], W)
                auc += a
                ap += b
        n = Pt.shape[0] * Yt.shape[1]
        out['AUROC'].append((auc / n).cpu().numpy())
        out['AUPRC'].append((ap / n).cpu().numpy())
        buf.clear()

    for w in weights:
        buf.append(w.astype(np.float32))
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return {k: np.concatenate(v) for k, v in out.items()}


def test_fastmetrics(dev='cpu'):
    from sklearn.metrics import roc_auc_score, average_precision_score
    rng = np.random.RandomState(0)
    n = 3000
    y = (rng.rand(n) < 0.1).astype(int)
    p = np.round(rng.rand(n) * 0.5 + y * 0.3, 2).astype(np.float32)      # many ties
    W = rng.poisson(1.0, size=(20, n)).astype(np.float32)
    auc, ap = weighted_auc_ap(torch.tensor(y, device=dev), torch.tensor(p, device=dev), torch.tensor(W, device=dev))
    for b in range(len(W)):
        k = W[b] > 0
        ra = roc_auc_score(y[k], p[k], sample_weight=W[b][k])
        rp = average_precision_score(y[k], p[k], sample_weight=W[b][k])
        assert abs(ra - auc[b].item()) < 1e-9 and abs(rp - ap[b].item()) < 1e-9, (b, ra, auc[b], rp, ap[b])
    print('fastmetrics matches sklearn (AUROC, AP with ties and zero weights)')


if __name__ == '__main__':
    test_fastmetrics()
    if torch.cuda.is_available():
        test_fastmetrics('cuda')
