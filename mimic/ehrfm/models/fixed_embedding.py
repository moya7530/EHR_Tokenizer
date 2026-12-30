"""Frozen input embeddings for the MedTok baseline.

The input embedding matrix is replaced by a precomputed [vocab, 768] matrix (MedTok code embeddings projected to the
hidden size) and is not trained. The MLM decoder, normally tied to the input embedding, becomes a separate trainable
weight. It is saved as `cls.predictions.decoder.untied_weight`, so a standard model loads the encoder unchanged.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class UntiedDecoder(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.untied_weight = nn.Parameter(weight)

    def forward(self, x):
        return F.linear(x, self.untied_weight)


def apply_fixed_word_embeddings(model, path, initializer_range=0.02, logger=None):
    W = torch.from_numpy(np.load(path)).float()
    emb = model.bert.embeddings.word_embeddings
    assert tuple(W.shape) == tuple(emb.weight.shape), f"fixed embedding {tuple(W.shape)} != model {tuple(emb.weight.shape)}"
    with torch.no_grad():
        emb.weight.copy_(W)
    emb.weight.requires_grad_(False)
    model.cls.predictions.decoder = UntiedDecoder(torch.empty_like(W).normal_(0.0, initializer_range))
    assert 'cls.predictions.decoder.weight' not in model.state_dict()
    msg = (f"fixed word embeddings loaded from {path} {tuple(W.shape)} (frozen, rms={W.pow(2).mean().sqrt():.3f}); "
           f"MLM decoder untied and trainable. trainable params: "
           f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(msg)
    if logger is not None:
        logger.info(msg)
    return model
