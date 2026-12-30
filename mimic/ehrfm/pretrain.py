"""Pretrain one backbone with one tokenizer arm.

Same data, split, stopping rule and step limit for every run: validation loss on a fixed set of patients every
eval_steps, early stopping, best checkpoint kept (configs/pretrain.yaml). Test patients are excluded.

Usage: torchrun --nproc_per_node=2 -m ehrfm.pretrain --backbone our --arm ehr_tau5000 --seed 42 --out runs/our_ehr_tau5000_s42
"""
import argparse
import os
import random

import numpy as np
import torch
import yaml
from torch.utils.data import Subset, random_split
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments
from transformers.utils import WEIGHTS_NAME

from .dataset import PretrainDataset
from .models import build_model
from .paths import PKG, patient_dir, test_subjects
from .tokenizer import Tokenizer

N_RESERVED = 100              # patients set aside by the split and not used


class PlainTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = model(**inputs)
        return (out['loss'], out) if return_outputs else out['loss']

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        torch.save(self.model.state_dict() if state_dict is None else state_dict, os.path.join(output_dir, WEIGHTS_NAME))
        torch.save(self.args, os.path.join(output_dir, 'training_args.bin'))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_subset(dataset, train, fraction, seed=0):
    """Patient-level fraction of the training set: nested across fractions and identical for every arm."""
    idx = sorted(sorted(int(i) for i in train.indices), key=lambda i: os.path.basename(dataset.paths[i]))
    perm = np.random.default_rng(seed).permutation(len(idx))
    return Subset(dataset, sorted(idx[j] for j in perm[:int(round(fraction * len(idx)))]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', choices=['our', 'cehr', 'gpt', 'llama'], required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', required=True)
    ap.add_argument('--config', default=os.path.join(PKG, 'configs', 'pretrain.yaml'))
    ap.add_argument('--mask_group', action='store_true', help='mask whole merge groups (element arm)')
    ap.add_argument('--train_fraction', type=float, default=None)
    ap.add_argument('--fixed_embedding', default=None, help='medtok arm: .npy [vocab, 768], frozen input embedding')
    ap.add_argument('--resume_from', default=None)
    a = ap.parse_args()
    with open(a.config) as f:
        hp = yaml.safe_load(f)
    seed_everything(a.seed)

    src, test = patient_dir(a.arm), test_subjects()
    paths = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith('.pkl') and f[:-4] not in test)
    data = PretrainDataset(paths, Tokenizer(a.arm, a.backbone, mask_group=a.mask_group))
    sizes = [len(data) - hp['eval_size'] - N_RESERVED, hp['eval_size'], N_RESERVED]
    train, val, _ = random_split(data, sizes, generator=torch.Generator().manual_seed(hp['split_seed']))
    data.fixed = {int(i) for i in val.indices}
    if a.train_fraction:
        train = train_subset(data, train, a.train_fraction)

    vocab = data.tokenizer.vocab
    model = build_model(a.backbone, int(vocab.max()) + 1, int(vocab['PAD']))
    if a.fixed_embedding:
        from .models.fixed_embedding import apply_fixed_word_embeddings
        apply_fixed_word_embeddings(model, a.fixed_embedding)
    args = TrainingArguments(
        output_dir=a.out, seed=a.seed, data_seed=a.seed, max_steps=hp['max_steps'], learning_rate=hp['learning_rate'],
        per_device_train_batch_size=hp['batch_size'], per_device_eval_batch_size=hp['eval_batch_size'],
        eval_strategy='steps', eval_steps=hp['eval_steps'], save_strategy='steps', save_steps=hp['eval_steps'],
        logging_steps=50, report_to=['tensorboard'], dataloader_num_workers=hp['num_workers'],
        remove_unused_columns=False, prediction_loss_only=True, load_best_model_at_end=True,
        metric_for_best_model='loss', greater_is_better=False)
    trainer = PlainTrainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                           callbacks=[EarlyStoppingCallback(early_stopping_patience=hp['early_stopping_patience'])])
    trainer.train(resume_from_checkpoint=a.resume_from)
    if trainer.is_world_process_zero():
        print(f'best checkpoint: {trainer.state.best_model_checkpoint} (loss {trainer.state.best_metric})')


if __name__ == '__main__':
    main()
