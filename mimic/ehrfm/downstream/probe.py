"""Linear probing on frozen embeddings, one protocol for every arm and backbone.

  split       samples.parquet `split`; validation = 10% of the training patients, used for early stopping (AUPRC)
  probe       LayerNorm -> Dropout -> Linear, AdamW, cosine schedule, batch min(8192, max(256, n / 20))
  settings    main     --lr 1e-2 --epochs 100 --patience 10 --dropout 0
              second   --lr 1e-3 --epochs 40  --patience 6  --dropout 0.1
  balance     pos_weight (BCE weighted by neg / pos) | undersample (1:1, redrawn per seed) | none (Brier score)
  estimate    mean over 5 probe seeds; 95% CI from 1,000 patient-level bootstrap resamples, the same for every arm
  diagnosis   task 'phenotype': one probe with 25 outputs, macro AUPRC / AUROC and per-label results

Output: <run>/probe_<pool>[_<balance>][_short]<tag>/<task>.json and <task>_probs.npz

Usage: python -m ehrfm.downstream.probe --run <dir with emb_mean.npy> --lr 1e-2 --epochs 100 --patience 10 --dropout 0
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

from ..paths import PKG, data
from .fastmetrics import macro_boot

SAMPLES = data('tasks', 'samples.parquet')
TASKS = ['mortality', 'los', 'readmission', 'mortality_24h', 'readmission_30d', 'phenotype']
PHENO_YAML = os.path.join(PKG, 'tasks', 'hcup_ccs_2015_definitions.yaml')


def pheno_cols(s):
    return [c for c in s.columns if c.startswith('ph_')]


def pheno_names():
    y = yaml.safe_load(open(PHENO_YAML))
    return {f"ph_{e['id']}": n for n, e in y.items() if e.get('use_in_benchmark')}


# ACES inhospital_mortality.yaml requires >= 5 events in the input window; applied on our own
# inputs (raw rows up to the cutoff; arm-independent, read from the element_history cache).
MIN_EVENTS = {'mortality_24h': 5}
N_RAW = data('cache', 'element_history', 'n_raw.npy')
ELEMENT_NTOK = data('cache', 'element', 'n_tok.npy')
BOOT_SEED = 20261111


class LinearProbe(nn.Module):
    def __init__(self, d, dropout, k=1):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, k))

    def forward(self, x):
        out = self.net(x)
        return out.squeeze(-1) if self.k == 1 else out


TRAIN_FRAC, FRAC_SEED = 1.0, 0


def task_split(s, task, val_ratio, split_seed):
    x = s[s[pheno_cols(s)[0] if task == 'phenotype' else task].notna()]
    if task in MIN_EVENTS:
        n_raw = np.load(N_RAW, mmap_mode='r')
        x = x[n_raw[x['sample'].to_numpy()] >= MIN_EVENTS[task]]
    tr, te = x[x.split == 'train'], x[x.split == 'test']
    subj = np.sort(tr.subject_id.unique())
    rng = np.random.RandomState(split_seed)
    val_subj = set(rng.choice(subj, int(round(len(subj) * val_ratio)), replace=False))
    is_val = tr.subject_id.isin(val_subj).to_numpy()
    fit = tr[~is_val]
    if TRAIN_FRAC < 1.0:        # label efficiency: patient-level fraction of the probe training set
        fs = np.sort(fit.subject_id.unique())                       # (val/test unchanged; same draw for every arm)
        keep = np.random.RandomState(1000 + FRAC_SEED).choice(fs, max(1, int(round(len(fs) * TRAIN_FRAC))), replace=False)
        fit = fit[fit.subject_id.isin(set(keep))]
    return fit, tr[is_val], te


def train_probe(Xtr, ytr, Xva, yva, Xte, seed, a, dev):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if a.balance == 'undersample':
        g = torch.Generator(device='cpu').manual_seed(seed)
        pos_i = torch.nonzero(ytr > 0.5).squeeze(1).cpu()
        neg_i = torch.nonzero(ytr < 0.5).squeeze(1).cpu()
        keep = torch.cat([pos_i, neg_i[torch.randperm(len(neg_i), generator=g)[:len(pos_i)]]]).to(dev)
        Xtr, ytr = Xtr[keep], ytr[keep]
    bs = min(a.batch_size, max(256, len(ytr) // 20))
    k = 1 if ytr.dim() == 1 else ytr.shape[1]
    m = LinearProbe(Xtr.shape[1], a.dropout, k).to(dev)
    pos = ytr.sum(0)                                        # scalar, or per label for k > 1
    if a.balance == 'pos_weight':
        crit = nn.BCEWithLogitsLoss(pos_weight=((len(ytr) - pos) / pos.clamp_min(1.0)).to(dev))
    else:
        crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    yva_np = yva.cpu().numpy()
    best, best_state, bad, best_ep = -1.0, None, 0, -1
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(ytr), device=dev)
        for i in range(0, len(ytr), bs):
            bi = perm[i:i + bs]
            opt.zero_grad()
            crit(m(Xtr[bi]), ytr[bi]).backward()
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            pva = torch.sigmoid(m(Xva)).cpu().numpy()
        sc = average_precision_score(yva_np, pva, average='macro')     # = AP for one label
        if sc > best:
            best, bad, best_ep = sc, 0, ep
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        pte = torch.sigmoid(m(Xte)).cpu().numpy()
    return pte, best, best_ep


def boot_weights(subjects, n_boot, seed=BOOT_SEED):
    """Per-sample weights for patient-level bootstrap resamples (count of the patient's draws)."""
    uniq, inv = np.unique(subjects, return_inverse=True)
    rng = np.random.RandomState(seed)
    for _ in range(n_boot):
        cnt = np.bincount(rng.randint(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield cnt[inv]


def summarize(vals):
    vals = np.asarray(vals)
    return {'ci_low': float(np.percentile(vals, 2.5)), 'ci_high': float(np.percentile(vals, 97.5)),
            'boot_std': float(vals.std())}


def run_phenotype(s, emb, a, dev, out_dir):
    t0 = time.time()
    PH = pheno_cols(s)
    names = pheno_names()
    tr, va, te = task_split(s, 'phenotype', a.val_ratio, a.split_seed)
    X = lambda d: torch.from_numpy(np.asarray(emb[d['sample'].to_numpy()], dtype=np.float32)).to(dev)
    Y = lambda d: torch.from_numpy(d[PH].to_numpy(np.float32)).to(dev)
    Xtr, Xva, Xte, ytr, yva = X(tr), X(va), X(te), Y(tr), Y(va)
    yte = te[PH].to_numpy().astype(int)

    probs, per_seed = [], []
    for sd in a.seeds:
        p, val_ap, ep = train_probe(Xtr, ytr, Xva, yva, Xte, sd, a, dev)
        probs.append(p)
        per_seed.append({'seed': sd,
                         'AUROC': float(roc_auc_score(yte, p, average='macro')),
                         'AUROC_micro': float(roc_auc_score(yte, p, average='micro')),
                         'AUPRC': float(average_precision_score(yte, p, average='macro')),
                         'Brier': float(np.mean((p - yte) ** 2)),
                         'val_AUPRC': float(val_ap), 'best_epoch': ep, 'n_fit': len(tr)})
    probs = np.stack(probs)                                    # [seeds, n, 25]

    per_class = {}
    for j, c in enumerate(PH):
        per_class[c] = {'name': names[c], 'test_prevalence': float(yte[:, j].mean()),
                        'AUROC': float(np.mean([roc_auc_score(yte[:, j], p[:, j]) for p in probs])),
                        'AUPRC': float(np.mean([average_precision_score(yte[:, j], p[:, j]) for p in probs]))}
    bs = macro_boot(yte, probs, boot_weights(te.subject_id.to_numpy(), a.n_boot), dev) if a.n_boot > 0 else {}

    res = {'task': 'phenotype', 'run': os.path.abspath(a.run), 'config': vars(a),
           'n': {'train': len(tr), 'val': len(va), 'test': len(te), 'labels': len(PH),
                 'test_patients': int(te.subject_id.nunique())},
           'per_seed': per_seed, 'per_class': per_class}
    for k in ('AUROC', 'AUROC_micro', 'AUPRC', 'Brier'):
        v = [r[k] for r in per_seed]
        res[k] = {'mean': float(np.mean(v)), 'seed_std': float(np.std(v))}
        if k in bs:
            res[k].update(summarize(bs[k][~np.isnan(bs[k])]))
    json.dump(res, open(f'{out_dir}/phenotype.json', 'w'), indent=1)
    np.savez_compressed(f'{out_dir}/phenotype_probs.npz', sample=te['sample'].to_numpy(),
                        subject_id=te.subject_id.to_numpy(), y=yte.astype(np.int8),
                        probs=probs.astype(np.float32), labels=np.array(PH))
    if a.n_boot == 0:
        print(f"phenotype    val macro AUPRC {np.mean([r['val_AUPRC'] for r in per_seed]):.4f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    else:
        print(f"phenotype    macro AUPRC {res['AUPRC']['mean']:.4f} [{res['AUPRC']['ci_low']:.4f},{res['AUPRC']['ci_high']:.4f}] "
              f"| macro AUROC {res['AUROC']['mean']:.4f} [{res['AUROC']['ci_low']:.4f},{res['AUROC']['ci_high']:.4f}] "
              f"| micro AUROC {res['AUROC_micro']['mean']:.4f}  ({(time.time()-t0)/60:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='directory with emb.npy (output of extract_emb.py)')
    ap.add_argument('--tasks', nargs='+', default=TASKS)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--val_ratio', type=float, default=0.1)
    ap.add_argument('--split_seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch_size', type=int, default=8192)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--balance', choices=['pos_weight', 'undersample', 'none'], default='pos_weight')
    ap.add_argument('--partial', action='store_true', help='drop samples with an all-zero embedding')
    ap.add_argument('--short_only', action='store_true',
                    help='only samples whose element input fits in 512 tokens (untruncated in every arm)')
    ap.add_argument('--fast_boot', action='store_true',
                    help='binary tasks: patient bootstrap on GPU (fastmetrics, identical to sklearn) instead of the CPU loop')
    ap.add_argument('--tag', default='', help='suffix for the output dir')
    ap.add_argument('--train_frac', type=float, default=1.0,
                    help='label efficiency: patient-level fraction of the probe train set (val/test unchanged)')
    ap.add_argument('--frac_seed', type=int, default=0, help='which patient subsample for --train_frac')
    ap.add_argument('--pool', choices=['cls', 'mean'], default='mean',
                    help='mean = emb_mean.npy; cls = emb.npy (CLS, or the last token of a decoder)')
    a = ap.parse_args()
    dev = torch.device(a.device)
    global TRAIN_FRAC, FRAC_SEED
    TRAIN_FRAC, FRAC_SEED = a.train_frac, a.frac_seed

    s = pd.read_parquet(SAMPLES)
    emb = np.load(f'{a.run}/{"emb_mean.npy" if a.pool == "mean" else "emb.npy"}', mmap_mode='r')
    assert len(emb) == len(s)
    if a.partial:
        s = s[np.abs(np.asarray(emb[:], dtype=np.float32)).sum(1) > 0]
    if a.short_only:
        # no arm truncates these inputs (merges only shorten them), so every arm sees the same events
        s = s[np.load(ELEMENT_NTOK)[s['sample'].to_numpy()] <= 510]
    out_dir = (f'{a.run}/probe_{a.pool}'
               + ('' if a.balance == 'pos_weight' else f'_{a.balance}') + ('_short' if a.short_only else '')
               + a.tag)
    os.makedirs(out_dir, exist_ok=True)

    for task in a.tasks:
        t0 = time.time()
        if task == 'phenotype':
            if a.balance == 'undersample':
                print('phenotype    skipped: undersampling is not defined for 25 labels', flush=True)
                continue
            run_phenotype(s, emb, a, dev, out_dir)
            continue
        tr, va, te = task_split(s, task, a.val_ratio, a.split_seed)
        X = lambda d: torch.from_numpy(np.asarray(emb[d['sample'].to_numpy()], dtype=np.float32)).to(dev)
        Y = lambda d: torch.from_numpy(d[task].to_numpy(np.float32)).to(dev)
        Xtr, Xva, Xte, ytr, yva = X(tr), X(va), X(te), Y(tr), Y(va)
        yte = te[task].to_numpy().astype(int)

        probs, per_seed = [], []
        for sd in a.seeds:
            p, val_ap, ep = train_probe(Xtr, ytr, Xva, yva, Xte, sd, a, dev)
            probs.append(p)
            n_fit = int(2 * ytr.sum().item()) if a.balance == 'undersample' else len(tr)
            per_seed.append({'seed': sd, 'AUROC': float(roc_auc_score(yte, p)),
                             'AUPRC': float(average_precision_score(yte, p)),
                             'Brier': float(brier_score_loss(yte, p)),
                             'val_AUPRC': float(val_ap), 'best_epoch': ep, 'n_fit': n_fit})
        probs = np.stack(probs)

        bs = {'AUROC': [], 'AUPRC': []}
        if a.fast_boot and a.n_boot > 0:
            fb = macro_boot(yte[:, None], probs[:, :, None], boot_weights(te.subject_id.to_numpy(), a.n_boot), dev)
            bs = {k: list(v[~np.isnan(v)]) for k, v in fb.items()}
        for w in (boot_weights(te.subject_id.to_numpy(), a.n_boot) if not a.fast_boot else []):
            keep = w > 0
            yy, ww = yte[keep], w[keep]
            if yy.min() == yy.max():
                continue
            bs['AUROC'].append(np.mean([roc_auc_score(yy, p[keep], sample_weight=ww) for p in probs]))
            bs['AUPRC'].append(np.mean([average_precision_score(yy, p[keep], sample_weight=ww) for p in probs]))

        res = {'task': task, 'run': os.path.abspath(a.run), 'config': vars(a),
               'n': {'train': len(tr), 'val': len(va), 'test': len(te),
                     'test_pos': int(yte.sum()), 'test_patients': int(te.subject_id.nunique())},
               'per_seed': per_seed}
        for k in ('AUROC', 'AUPRC', 'Brier'):
            v = [r[k] for r in per_seed]
            res[k] = {'mean': float(np.mean(v)), 'seed_std': float(np.std(v))}
            if k in bs and len(bs[k]):
                res[k].update(summarize(bs[k]))
        json.dump(res, open(f'{out_dir}/{task}.json', 'w'), indent=1)
        np.savez_compressed(f'{out_dir}/{task}_probs.npz', sample=te['sample'].to_numpy(),
                            subject_id=te.subject_id.to_numpy(), y=yte, probs=probs.astype(np.float32))
        if a.n_boot == 0:
            print(f"{task:12s} val AUPRC {np.mean([r['val_AUPRC'] for r in per_seed]):.4f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
        else:
            print(f"{task:12s} AUPRC {res['AUPRC']['mean']:.4f} [{res['AUPRC']['ci_low']:.4f},{res['AUPRC']['ci_high']:.4f}] "
                  f"sd {res['AUPRC']['seed_std']:.4f} | AUROC {res['AUROC']['mean']:.4f} "
                  f"[{res['AUROC']['ci_low']:.4f},{res['AUROC']['ci_high']:.4f}]  ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == '__main__':
    main()
