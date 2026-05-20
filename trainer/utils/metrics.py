# metrics.py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

def AP(output: np.ndarray, target: np.ndarray) -> float:
    if len(target) == 0 or np.all(target == 0):
        return -1.0
    epsilon = 1e-8

    indices = output.argsort()[::-1]
    sorted_target = target[indices]
    
    is_positive = sorted_target > 0
    cumulative_pos = np.cumsum(is_positive)
    cumulative_total = np.arange(1, len(output) + 1)
    
    precision_at_k = cumulative_pos / cumulative_total
    relevant_precisions = precision_at_k[is_positive]
    
    if len(relevant_precisions) == 0:
        return 0.0
        
    return np.sum(relevant_precisions) / (cumulative_pos[-1] + epsilon)

def mAP(targs: np.ndarray, preds: np.ndarray) -> float:
    if np.size(preds) == 0:
        return 0.0
    
    num_classes = preds.shape[1]
    ap_scores = np.zeros(num_classes)
    
    iterator = range(num_classes)
    if num_classes > 100:
        iterator = tqdm(iterator, desc="Calculating mAP")

    for k in iterator:
        scores = preds[:, k]
        targets = targs[:, k]
        valid_idx = targets >= 0
        ap_scores[k] = AP(scores[valid_idx], targets[valid_idx])
        
    valid_ap = ap_scores[ap_scores >= 0]
    return 100 * valid_ap.mean() if len(valid_ap) > 0 else 0.0

class TwoWayLoss(nn.Module):
    def __init__(self, Tp: float = 4.0, Tn: float = 1.0):
        super(TwoWayLoss, self).__init__()
        self.Tp = Tp
        self.Tn = Tn
        self.nINF = -float('inf')

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if not (y > 0).any():
            return torch.tensor(0.0, device=x.device)

        sample_mask = (y > 0).any(dim=1)
        
        pmask = y.masked_fill(y <= 0, self.nINF).masked_fill(y > 0, 0.0)
        plogit_sample = torch.logsumexp(-x / self.Tp + pmask, dim=1).mul(self.Tp)[sample_mask]
    
        nmask = y.masked_fill(y != 0, self.nINF).masked_fill(y == 0, 0.0)
        nlogit_sample = torch.logsumexp(x / self.Tn + nmask, dim=1).mul(self.Tn)[sample_mask]

        loss_sample = F.softplus(nlogit_sample + plogit_sample).mean()
        
        return loss_sample