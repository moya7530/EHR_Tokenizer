"""Step 10 — pretraining, same protocol as the MIMIC pipeline:

  patients   : train split of pretrain.sites with >= pretrain.min_visits visits that have events (downstream test
               patients never seen)
  validation : fixed eval_size patients (random_split with split_seed, same for every arm and seed);
               fixed crop + fixed MLM mask per validation patient
  sample     : crop = 'visit' -> the record from a randomly chosen visit onward, first 512 tokens
  stopping   : eval every eval_steps; stop after early_stopping_patience evals without improvement
               (threshold 0); cap max_steps; linear decay over max_steps; best-val-loss checkpoint kept
  our, cehr  : MLM 15% (80/10/10), [CLS] [gender] body [EOS]   (cehr = CEHR-BERT; identical tokens and masks)
  gpt, llama : next-token loss on [gender] body [EOS], padding excluded (-100)

Multi-GPU: torchrun --nproc_per_node=2 -m kumc_ehr.pretrain --config C --arm ehr_tau5000 --backbone our --seed 42
Output: <work>/runs/<backbone>_<arm>_s<seed>/ (checkpoint-*/pytorch_model.bin, best -> final/)
"""
import os
import shutil

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, random_split

from .common import BACKBONES, DECODERS, base_parser, dump_json, get_logger, load_config, load_json, work
from .model import build
from .seq import PAD, assemble, mlm_mask
from .store import Store, load_vocab


class PretrainDataset(Dataset):
    def __init__(self, cfg, arm, pidx, backbone, vocab_size, crop):
        self.cfg, self.arm, self.pidx = cfg, arm, np.asarray(pidx)
        self.backbone, self.vocab_size, self.crop = backbone, vocab_size, crop
        self.L = cfg['sequence']['max_len']
        pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'))
        assert (pt['pidx'].to_numpy() == np.arange(len(pt))).all()
        self.gender = pt['gender_tok'].to_numpy(np.int64)            # numpy (not dicts): cheap to copy into workers
        self.birth = pt['birth_day'].to_numpy(np.int64)
        self.seed = 0
        self.fixed = set()             # validation dataset indices
        self._st = None

    def __len__(self):
        return len(self.pidx)

    @property
    def st(self):
        if self._st is None:            # opened lazily inside each dataloader worker
            self._st = Store(self.cfg, self.arm)
        return self._st

    def __getitem__(self, i):
        if i in self.fixed:
            rng = np.random.default_rng(i)                        # validation: same crop + mask every time
        else:
            # reproducible per (training seed, dataloader-worker seed, index); worker seeds come from the
            # torch RNG seeded by the Trainer (data_seed), and change every epoch
            info = torch.utils.data.get_worker_info()
            ws = info.seed if info is not None else torch.initial_seed()
            rng = np.random.default_rng([self.seed, ws % (2 ** 63), i])
        pid = int(self.pidx[i])
        p = self.st.get(pid, keys=('tok', 'day', 'dom', 'vis'))
        if self.crop == 'visit' and len(p['vis']):
            v = rng.integers(0, int(p['vis'].max()) + 1)
            start = int(np.argmax(p['vis'] == v))
            p = {k: x[start:] for k, x in p.items()}
        enc = self.backbone not in DECODERS
        body = self.L                                     # first tokens are kept; assemble truncates
        ids, vd, dm = assemble(int(self.gender[pid]), p['tok'][:body], p['day'][:body], p['dom'][:body],
                               int(self.birth[pid]), self.L, cls=enc)
        n = len(ids)
        pad = lambda x, v: np.r_[x, np.full(self.L - len(x), v, np.int64)]
        att = pad(np.ones(n, np.int64), 0)
        if enc:
            m_ids, labels = mlm_mask(ids, self.vocab_size, rng, skip_first=True)
            return {'input_ids': torch.from_numpy(pad(m_ids, PAD)), 'attention_mask': torch.from_numpy(att),
                    'visit_date': torch.from_numpy(pad(vd, 0)), 'domain': torch.from_numpy(pad(dm, 0)),
                    'labels': torch.from_numpy(pad(labels, -1))}
        return {'input_ids': torch.from_numpy(pad(ids, PAD)), 'attention_mask': torch.from_numpy(att),
                'labels': torch.from_numpy(pad(ids, -100))}


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--backbone', default='our', choices=BACKBONES)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume_from', default=None, help='checkpoint dir to resume ')
    ap.add_argument('--max_steps', type=int, default=None, help='override (smoke tests)')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    cfg = load_config(a.config)
    pc = cfg['pretrain']
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed
    name = f'{a.backbone}_{a.arm}_s{a.seed}{a.tag}'
    out = work(cfg, 'runs', name, mkdir=True)
    log = get_logger(f'pretrain_{name}', cfg)
    set_seed(a.seed)

    vocab_size = len(load_vocab(cfg, a.arm))
    pt = pd.read_parquet(work(cfg, 'store', 'patients.parquet'))
    st_off = np.load(work(cfg, 'store', a.arm, 'offsets.npy'))
    ntok = np.diff(st_off)
    base = pt[(pt.split == 'train') & pt.site.isin(pc['sites'])]
    mv = int(pc.get('min_visits') or 0)                    # original KUMC: >= 2 visits with events (one_visit excluded)
    sel = base.loc[base['n_visits'] >= mv, 'pidx'].to_numpy() if 'n_visits' in base else base['pidx'].to_numpy()
    sel = np.sort(sel[ntok[sel] > 0])
    log.info(f'pretraining patients: {len(base):,} train patients of {pc["sites"]} -> {len(sel):,} with >= {mv} visits '
             f'with events and >= 1 token')
    ds = PretrainDataset(cfg, a.arm, sel, a.backbone, vocab_size, pc.get('crop'))
    ds.seed = a.seed
    n_eval = int(pc['eval_size'])
    tr, ev = random_split(ds, [len(ds) - n_eval, n_eval], generator=torch.Generator().manual_seed(int(pc['split_seed'])))
    ds.fixed = set(int(i) for i in ev.indices)
    log.info(f'{name}: vocab {vocab_size}, patients {len(ds)} (train {len(tr)}, val {len(ev)}), sites {pc["sites"]}')
    model = build(a.backbone, vocab_size, cfg['sequence']['max_len'])

    args = TrainingArguments(
        output_dir=out, seed=a.seed, data_seed=a.seed, do_train=True, do_eval=True,
        eval_strategy='steps', eval_steps=pc['eval_steps'], save_strategy='steps', save_steps=pc['save_steps'],
        per_device_train_batch_size=pc['batch_size'], per_device_eval_batch_size=pc['eval_batch_size'],
        learning_rate=float(pc['learning_rate']), max_steps=a.max_steps or pc['max_steps'],
        lr_scheduler_type='linear', logging_steps=pc['logging_steps'], logging_dir=work(cfg, 'logs', 'tensorboard', name),
        report_to=['tensorboard'], dataloader_num_workers=pc['num_workers'], save_total_limit=pc['save_total_limit'],
        remove_unused_columns=False, load_best_model_at_end=True, metric_for_best_model='loss',
        greater_is_better=False, prediction_loss_only=True, save_safetensors=False,   # DDP: HF default find_unused_parameters (the BERT pooler gets no MLM gradient)
        save_only_model=bool(pc.get('save_only_model', False)))
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=ev)
    trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=int(pc['early_stopping_patience']),
                                               early_stopping_threshold=0.0))
    trainer.train(resume_from_checkpoint=a.resume_from)
    if trainer.is_world_process_zero():
        final = os.path.join(out, 'final')
        os.makedirs(final, exist_ok=True)
        torch.save(trainer.model.state_dict(), os.path.join(final, 'pytorch_model.bin'))
        best = trainer.state.best_model_checkpoint
        dump_json({'arm': a.arm, 'backbone': a.backbone, 'seed': a.seed, 'vocab_size': vocab_size,
                   'best_checkpoint': best, 'best_metric': trainer.state.best_metric,
                   'global_step': trainer.state.global_step, 'n_patients': len(ds), 'sites': pc['sites'], 'min_visits': mv,
                   'resumed_from': a.resume_from, 'config': cfg['_config_path']}, os.path.join(final, 'meta.json'))
        log.info(f'done: best {best} ({trainer.state.best_metric}) at step {trainer.state.global_step}')


if __name__ == '__main__':
    main()
