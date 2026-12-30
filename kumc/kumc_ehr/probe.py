"""Step 12 — linear probing on frozen embeddings (same protocol as mimic/ehrfm/downstream/probe.py).

  eval sets      = tasks `eval_sets`: external = Ansan train -> Ansan test (no suffix),
                   internal = Anam+Guro train -> Anam+Guro test (_internal), transfer = the internal probe applied
                   to Ansan test (_transfer). Sets with the same train sites share one probe fit.
  train / test   = samples.split within the set's train / test sites (test patients held out everywhere)
  validation     = val_ratio of TRAIN patients (patient-level, split_seed), early stopping on val AUPRC
  probe          = LayerNorm -> Dropout -> Linear; AdamW; cosine schedule; batch min(8192, max(256, n/20))
  settings       = configs probe.settings: 'selected' (lr 1e-2, 100 ep, patience 10, wd 1e-4, dropout 0)
                   and 'base' (lr 1e-3, 40 ep, patience 6, wd 1e-4, dropout 0.1) — both always reported;
                   'ms' = alternative KUMC probe: CLS / last-token
                   embedding, 1:1 undersampled train set, plain Linear (no LayerNorm), Adam lr 1e-4, batch 64,
                   constant lr, <= 300 epochs, early stopping on val AUROC (patience 10). A setting may set
                   batch_size, optimizer (adamw|adam), schedule (cosine|constant), select (auprc|auroc),
                   layernorm, and the defaults of --balance / --pool.
  balance        = pos_weight (main) | undersample (1:1, redrawn per probe seed) | none (Brier)
  probe seeds    = 5; point estimate = mean over seeds
  logistic reg.  = setting 'lr' (kind: logreg): L2 logistic regression, full-batch L-BFGS on train-standardised
                   features, class-balanced weights (= sklearn class_weight='balanced'), C from the setting's Cs by
                   validation AUPRC; deterministic -> one fit (probe seed 0 only).
                   --pool concat = [mean ; CLS / last token] (2 x hidden). --train_frac F --draw D = keep a random
                   fraction F of the TRAIN patients (validation / test unchanged; the draw depends only on
                   task, F and D, so every arm and seed gets the same patients) -> dir suffix _frac<F>_d<D>
                   (label-efficiency analysis).
  95% CI         = patient-level bootstrap of the seed-mean metric, 1,000 resamples with a fixed RNG
                   (identical resamples for every arm -> paired comparisons in compare.py)
  tasks with < min_train_pos train positives are skipped and listed in _skipped.json
        --matched      = the probe is trained AND
                   evaluated with matched negatives. Train + validation = the matched set of the fit's train sites
                   (every positive + config matched.ratio negatives of the same sex, nearest on age, visits before
                   the prediction point and observation length; kumc_ehr.matched), split into train / validation by
                   the usual patient-level split; each eval set's test = the matched set of its test sites (transfer
                   = the Ansan set). The sets are the same for every arm and backbone -> dir suffix _matched.

Usage: python -m kumc_ehr.probe --config C --emb <run>/emb/<cache> [--setting selected|base]
         [--balance pos_weight] [--pool mean|cls] [--short_only --ntok_cache atomic] [--matched] [--tasks ...]
         [--eval_sets external internal transfer]   (default: every set in the tasks file)
Output: <emb>/probe_<pool>_<setting>[_<balance> if not the setting's default][_short][_matched][_<set>]/<task>.json, <task>_probs.npz  (no _<set> for external)
"""
import json
import os
import time
import zlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .common import base_parser, dump_json, load_config, work
from .fastmetrics import macro_boot
from .matched import matched_ratio, matched_samples
from .tasks import eval_sets as get_eval_sets, load_tasks, probe_suffix

BOOT_SEED = 20261111


class LinearProbe(nn.Module):
    def __init__(self, d, dropout, layernorm=True):
        super().__init__()
        self.net = nn.Sequential(*([nn.LayerNorm(d)] if layernorm else []), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def task_split(s, col, val_ratio, split_seed, train_sites=None, test_sites=None):
    x = s[s[col].notna()]
    tr, te = x[x.split == 'train'], x[x.split == 'test']
    if train_sites is not None:
        tr = tr[tr.site.isin(train_sites)]
    if test_sites is not None:
        te = te[te.site.isin(test_sites)]
    subj = np.sort(tr.pidx.unique())
    rng = np.random.RandomState(split_seed)
    val = set(rng.choice(subj, int(round(len(subj) * val_ratio)), replace=False))
    is_val = tr.pidx.isin(val).to_numpy()
    return tr[~is_val], tr[is_val], te


def train_probe(Xtr, ytr, Xva, yva, Xte, seed, hp, balance, dev):
    """Xte: one tensor or a list of tensors (one fitted probe, several test sets) -> matching prediction(s)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if balance == 'undersample':
        g = torch.Generator(device='cpu').manual_seed(seed)
        pos_i = torch.nonzero(ytr > 0.5).squeeze(1).cpu()
        neg_i = torch.nonzero(ytr < 0.5).squeeze(1).cpu()
        keep = torch.cat([pos_i, neg_i[torch.randperm(len(neg_i), generator=g)[:len(pos_i)]]]).to(dev)
        Xtr, ytr = Xtr[keep], ytr[keep]
    bs = int(hp.get('batch_size') or min(8192, max(256, len(ytr) // 20)))
    m = LinearProbe(Xtr.shape[1], hp['dropout'], hp.get('layernorm', True)).to(dev)
    pos = ytr.sum()
    crit = (nn.BCEWithLogitsLoss(pos_weight=((len(ytr) - pos) / pos.clamp_min(1.0)).to(dev))
            if balance == 'pos_weight' else nn.BCEWithLogitsLoss())
    Opt = {'adamw': torch.optim.AdamW, 'adam': torch.optim.Adam}[hp.get('optimizer', 'adamw')]
    opt = Opt(m.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp['epochs'])
             if hp.get('schedule', 'cosine') == 'cosine' else None)
    score = {'auprc': average_precision_score, 'auroc': roc_auc_score}[hp.get('select', 'auprc')]
    yva_np = yva.cpu().numpy()
    best, best_state, bad, best_ep = -1.0, None, 0, -1
    for ep in range(hp['epochs']):
        m.train()
        perm = torch.randperm(len(ytr), device=dev)
        for i in range(0, len(ytr), bs):
            bi = perm[i:i + bs]
            opt.zero_grad()
            crit(m(Xtr[bi]), ytr[bi]).backward()
            opt.step()
        if sched is not None:
            sched.step()
        m.eval()
        with torch.no_grad():
            pva = torch.sigmoid(m(Xva)).cpu().numpy()
        sc = score(yva_np, pva)
        if sc > best:
            best, bad, best_ep = sc, 0, ep
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= hp['patience']:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        if isinstance(Xte, (list, tuple)):
            pte = [torch.sigmoid(m(x)).cpu().numpy() for x in Xte]
        else:
            pte = torch.sigmoid(m(Xte)).cpu().numpy()
    return pte, best, best_ep


def train_logreg(Xtr, ytr, Xva, yva, Xte, hp, balance, dev):
    """L2 logistic regression = sklearn's objective (||w||^2 / 2 + C * sum_i w_i loss_i) divided by C * n:
    weighted mean log-loss + ||w||^2 / (2 C n). Features standardised with the train mean / SD; full-batch L-BFGS,
    C over hp['Cs'] from strong to weak (warm start), the C with the best validation AUPRC is kept.
    Returns (test prediction(s), best val AUPRC, best C)."""
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    z = lambda x: (x - mu) / sd
    Ztr, Zva = z(Xtr), z(Xva)
    n, pos = len(ytr), ytr.sum()
    w = (torch.ones_like(ytr) if balance == 'none' else
         torch.where(ytr > 0.5, n / (2 * pos.clamp_min(1.0)), n / (2 * (n - pos).clamp_min(1.0))))
    W = torch.zeros(Ztr.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    yva_np = yva.cpu().numpy()
    best = (-1.0, None, None)
    for C in sorted(hp['Cs']):
        lam = 1.0 / (C * n)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=int(hp.get('max_iter', 500)), history_size=20,
                                line_search_fn='strong_wolfe', tolerance_grad=1e-7, tolerance_change=1e-10)

        def closure():
            opt.zero_grad()
            loss = (w * F.binary_cross_entropy_with_logits(Ztr @ W + b, ytr, reduction='none')).mean() \
                + 0.5 * lam * (W * W).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            v = average_precision_score(yva_np, torch.sigmoid(Zva @ W + b).cpu().numpy())
        if v > best[0]:
            best = (v, C, (W.detach().clone(), b.detach().clone()))
    val_ap, C, (Wb, bb) = best
    with torch.no_grad():
        f = lambda x: torch.sigmoid(z(x) @ Wb + bb).cpu().numpy()
        pte = [f(x) for x in Xte] if isinstance(Xte, (list, tuple)) else f(Xte)
    return pte, val_ap, C


def frac_draw(tr, task, frac, draw):
    """random fraction of the train patients; depends only on (task, frac, draw) and the patients."""
    rng = np.random.RandomState(zlib.crc32(f'{task}|{frac:g}|{draw}'.encode()) % (2 ** 31))
    subj = np.sort(tr.pidx.unique())
    keep = rng.choice(subj, max(1, int(round(len(subj) * frac))), replace=False)
    return tr[tr.pidx.isin(keep)]


def boot_weights(subjects, n_boot, seed=BOOT_SEED):
    uniq, inv = np.unique(subjects, return_inverse=True)
    rng = np.random.RandomState(seed)
    for _ in range(n_boot):
        cnt = np.bincount(rng.randint(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield cnt[inv]


def summarize(vals):
    vals = np.asarray(vals)
    vals = vals[~np.isnan(vals)]
    return {'ci_low': float(np.percentile(vals, 2.5)), 'ci_high': float(np.percentile(vals, 97.5)),
            'boot_std': float(vals.std())}


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--emb', required=True, help='directory with emb.npy / emb_mean.npy')
    ap.add_argument('--setting', default='selected')
    ap.add_argument('--balance', default=None, choices=['pos_weight', 'undersample', 'none'],
                    help="default: the setting's balance (pos_weight unless set)")
    ap.add_argument('--pool', default=None, choices=['mean', 'cls', 'concat'],
                    help="default: the setting's pool, else probe.pool; concat = [mean ; cls]")
    ap.add_argument('--train_frac', type=float, default=None, help='keep this fraction of the train patients')
    ap.add_argument('--draw', type=int, default=0, help='patient draw of --train_frac')
    ap.add_argument('--tasks', nargs='*', default=None)
    ap.add_argument('--short_only', action='store_true', help='only samples untruncated in --ntok_cache')
    ap.add_argument('--ntok_cache', default='atomic')
    ap.add_argument('--matched', action='store_true', help=' train and evaluate with matched negatives '
                    '(kumc_ehr.matched, config matched.ratio) -> dir suffix _matched')
    ap.add_argument('--eval_sets', nargs='*', default=None, help='default: every eval set of the tasks file')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n_boot', type=int, default=None)
    ap.add_argument('--seeds', type=int, nargs='*', default=None, help='default: probe.seeds')
    a = ap.parse_args()
    cfg = load_config(a.config)
    pc = cfg['probe']
    hp = pc['settings'][a.setting]
    bal_default = hp.get('balance', 'pos_weight')
    a.balance = a.balance or bal_default
    pool = a.pool or hp.get('pool') or pc['pool']
    logreg = hp.get('kind') == 'logreg'
    seeds = [0] if logreg else (pc['seeds'] if a.seeds is None else a.seeds)
    n_boot = pc['n_boot'] if a.n_boot is None else a.n_boot
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    tk = load_tasks(cfg)
    es = get_eval_sets(tk)
    es = {k: v for k, v in es.items() if a.eval_sets is None or k in a.eval_sets}
    assert es, f'no eval set selected (available: {list(get_eval_sets(tk))})'
    s = pd.read_parquet(work(cfg, 'tasks', 'samples.parquet'))
    load = lambda f: np.load(os.path.join(a.emb, f), mmap_mode='r')
    embs = [load('emb_mean.npy'), load('emb.npy')] if pool == 'concat' else \
        [load('emb_mean.npy' if pool == 'mean' else 'emb.npy')]
    assert all(len(e) == len(s) for e in embs), 'embedding rows != samples'
    if a.short_only:
        L = cfg['sequence']['max_len']
        nt = np.load(work(cfg, 'cache', a.ntok_cache, 'n_tok.npy'))
        s = s[nt[s['sample'].to_numpy()] <= L - 2]
    assert not (a.matched and (a.short_only or a.train_frac)), '--matched is not combined with --short_only / --train_frac'
    ratio = matched_ratio(cfg) if a.matched else None
    base = f'probe_{pool}_{a.setting}' + ('' if a.balance == bal_default else f'_{a.balance}') + ('_short' if a.short_only else '') \
        + ('_matched' if a.matched else '') + (f'_frac{a.train_frac:g}_d{a.draw}' if a.train_frac else '')
    outs = {name: os.path.join(a.emb, base + probe_suffix(name)) for name in es}
    for d in outs.values():
        os.makedirs(d, exist_ok=True)
    groups = {}                                    # one probe fit per distinct train-site set
    for name, e in es.items():
        groups.setdefault(tuple(sorted(e['train'])), []).append(name)
    tasks = a.tasks or list(tk['targets'])
    skipped = {name: {} for name in es}
    def X(d):
        i = d['sample'].to_numpy()
        return torch.from_numpy(np.concatenate([np.asarray(e[i], dtype=np.float32) for e in embs], 1)).to(dev)
    for train_sites, names in groups.items():
        print(f'== probe fit on {list(train_sites)} -> eval sets {names}', flush=True)
        for task in tasks:
            t0 = time.time()
            col = f't_{task}'
            tr, va, _ = task_split(s, col, pc['val_ratio'], pc['split_seed'], train_sites=list(train_sites))
            if a.matched:                              # matched within the fit's train sites, then the usual split
                keep = matched_samples(cfg, task, 'train', train_sites, ratio, s=s)
                tr, va = tr[tr['sample'].isin(keep)], va[va['sample'].isin(keep)]
            npos_tr = int(tr[col].sum() + va[col].sum())       # skip rule on the full train set (same tasks for every F)
            if a.train_frac:
                tr = frac_draw(tr, task, a.train_frac, a.draw)
            tests = {}
            for name in names:
                te = task_split(s, col, pc['val_ratio'], pc['split_seed'], test_sites=es[name]['test'])[2]
                if a.matched:
                    te = te[te['sample'].isin(matched_samples(cfg, task, 'test', es[name]['test'], ratio, s=s))]
                reason = None
                if npos_tr < tk['min_train_pos'] or va[col].nunique() < 2:
                    reason = 'min_train_pos or one class in validation'
                elif tr[col].nunique() < 2:
                    reason = 'one class in the train-fraction draw'
                elif te[col].nunique() < 2:
                    reason = 'one class in test'
                if reason:
                    skipped[name][task] = {'train_pos': npos_tr, 'test_pos': int(te[col].sum()), 'reason': reason}
                    print(f'{name:9s} {task:28s} skipped {skipped[name][task]}', flush=True)
                else:
                    tests[name] = te
            if not tests:
                continue
            Y = lambda d: torch.from_numpy(d[col].to_numpy(np.float32)).to(dev)
            Xtr, Xva, ytr, yva = X(tr), X(va), Y(tr), Y(va)
            order = list(tests)
            Xte = [X(tests[n]) for n in order]
            probs = {n: [] for n in order}
            per_seed = {n: [] for n in order}
            for sd in seeds:
                if logreg:
                    ps, val_ap, ep = train_logreg(Xtr, ytr, Xva, yva, Xte, hp, a.balance, dev)   # ep = chosen C
                else:
                    ps, val_ap, ep = train_probe(Xtr, ytr, Xva, yva, Xte, sd, hp, a.balance, dev)
                for n, p in zip(order, ps):
                    yte = tests[n][col].to_numpy().astype(int)
                    probs[n].append(p)
                    per_seed[n].append({'seed': sd, 'AUROC': float(roc_auc_score(yte, p)),
                                        'AUPRC': float(average_precision_score(yte, p)),
                                        'Brier': float(brier_score_loss(yte, p)), 'val_AUPRC': float(val_ap), 'best_epoch': ep})
            for n in order:
                te = tests[n]
                yte = te[col].to_numpy().astype(int)
                pr = np.stack(probs[n])
                bs = {}
                if n_boot > 0:
                    fb = macro_boot(yte[:, None], pr[:, :, None], boot_weights(te.pidx.to_numpy(), n_boot), dev)
                    bs = {k: v for k, v in fb.items()}
                res = {'task': task, 'emb': os.path.abspath(a.emb), 'setting': a.setting, 'hp': hp, 'balance': a.balance,
                       'pool': pool, 'short_only': a.short_only, 'eval_set': n, 'matched_ratio': ratio,
                       'train_frac': a.train_frac, 'draw': a.draw if a.train_frac else None,
                       'val_select': hp.get('select', 'auprc'),   # per_seed val_AUPRC holds this val metric
                       'train_sites': list(train_sites), 'test_sites': list(es[n]['test']),
                       'n': {'train': len(tr), 'val': len(va), 'test': len(te), 'train_pos': int(tr[col].sum()),
                             'val_pos': int(va[col].sum()),
                             'test_pos': int(yte.sum()), 'test_patients': int(te.pidx.nunique()),
                             'test_prevalence': float(yte.mean())},
                       'per_seed': per_seed[n]}
                for k in ('AUROC', 'AUPRC', 'Brier'):
                    v = [r[k] for r in per_seed[n]]
                    res[k] = {'mean': float(np.mean(v)), 'seed_std': float(np.std(v))}
                    if k in bs:
                        res[k].update(summarize(bs[k]))
                dump_json(res, os.path.join(outs[n], f'{task}.json'))
                np.savez_compressed(os.path.join(outs[n], f'{task}_probs.npz'), sample=te['sample'].to_numpy(),
                                    pidx=te.pidx.to_numpy(), y=yte, probs=pr.astype(np.float32))
                ci = f" [{res['AUPRC'].get('ci_low', np.nan):.4f},{res['AUPRC'].get('ci_high', np.nan):.4f}]" if n_boot else ''
                print(f"{n:9s} {task:28s} AUPRC {res['AUPRC']['mean']:.4f}{ci} | AUROC {res['AUROC']['mean']:.4f} "
                      f"| val {np.mean([r['val_AUPRC'] for r in per_seed[n]]):.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
    for name in es:
        dump_json(skipped[name], os.path.join(outs[name], '_skipped.json'))


if __name__ == '__main__':
    main()
