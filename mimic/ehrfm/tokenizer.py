"""Token table -> model input (padding, CLS / EOS, MLM masking)."""
import random

import numpy as np
import pandas as pd
import torch

from .converter import Converter
from .paths import MAXLEN


def pad(seq, symbol, max_len=MAXLEN):
    return seq[:max_len] + [symbol] * max(0, max_len - len(seq))


class Tokenizer:
    """backbone    our | cehr | gpt | llama (encoders get CLS and MLM masks, decoders plain sequences)
    mask_group  mask whole merge groups instead of single tokens (element arm; same expected mask rate)"""

    def __init__(self, arm, backbone='our', mlm=True, mask_group=False, row_cap=512):
        self.converter = Converter(arm, row_cap=row_cap)
        self.vocab = self.converter.vocab
        self.encoder = backbone in ('our', 'cehr')
        self.cehr = backbone == 'cehr'
        self.mlm = mlm and self.encoder
        self.mask_group = mask_group

    def _replace(self, token, prob):
        if prob < 0.8:
            return self.vocab['MASK']
        return self.vocab.sample(1).iloc[0] if prob < 0.9 else token

    def random_mask(self, tokens, p=0.15):
        out, label = [], []
        for t in tokens:
            r = random.random()
            out.append(self._replace(t, r / p) if r < p else t)
            label.append(t if r < p else -1)
        return out, label

    def group_random_mask(self, tokens, groups, p=0.15):
        chosen = {g: random.random() < p for g in set(groups)}
        out, label = [], []
        for t, g in zip(tokens, groups):
            out.append(self._replace(t, random.random()) if chosen[g] else t)
            label.append(t if chosen[g] else -1)
        return out, label

    def __call__(self, patient):
        return self.encode(self.converter(patient, keep_group=self.mask_group))

    def encode(self, df):
        ids = df['Item'].tolist() + [self.vocab['EOS']]
        domain = df['Domain'].tolist() + [0]
        dates = df['visit_date'].tolist()
        dates.append(dates[-1] if dates else 0)
        if self.mlm and self.mask_group:
            x, label = self.group_random_mask(ids, df['group'].tolist() + [-1])
        elif self.mlm:
            x, label = self.random_mask(ids)
        else:
            x, label = list(ids), list(ids)
        if self.encoder:                                      # CLS is never masked and never a target
            x, label = [self.vocab['CLS']] + x, [-1] + label
            domain, dates = [0] + domain, dates[:1] + dates
        attention = torch.zeros(MAXLEN, dtype=torch.long)
        attention[:min(MAXLEN, len(x))] = 1
        long = lambda s, symbol: torch.tensor(pad(s, symbol), dtype=torch.long)
        d = {'input_ids': long(x, self.vocab['PAD']), 'attention_mask': attention,
             'labels': long(label, -1),
             'visit_date': torch.clamp(long(dates, 0), min=0, max=43799), 'domain': long(domain, 0)}
        if not self.encoder:                                  # next-token prediction; padding is not a target
            return {'input_ids': d['input_ids'], 'attention_mask': attention,
                    'labels': d['input_ids'].masked_fill(attention == 0, -100)}
        return cehrbert_inputs(d) if self.cehr else d


def cehrbert_inputs(d):
    """CEHR-BERT gets the same tokens and masks: dates = visit_date, visit order 0, segment 2 for real tokens,
    no concept values."""
    seg = d['attention_mask'] * 2
    seg[0] = 0
    zero = torch.zeros_like(d['input_ids'])
    return {'input_ids': d['input_ids'], 'attention_mask': d['attention_mask'], 'labels': d['labels'],
            'age_at_index': torch.zeros(1), 'ages': zero, 'dates': d['visit_date'],
            'visit_concept_orders': zero, 'visit_segments': seg,
            'concept_values': zero.float(), 'concept_value_masks': zero.float()}
