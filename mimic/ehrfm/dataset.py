"""Pretraining dataset: one patient per item, starting at a randomly chosen admission."""
import random

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from .paths import WINDOW

CROP_ROWS = 3000                      # rows passed to the tokenizer (fills 512 tokens after merging)


def crop_admission(raw, rng):
    """Demographic row + the records from a random admission onward (whole 30-minute windows)."""
    body = raw.iloc[1:]
    t = pd.to_datetime(body['Time'], errors='coerce')
    adm = t[(body['FileName'] == 'admissions').values].dropna()
    if len(adm):
        keep = (t >= adm.iloc[rng.randrange(len(adm))].floor(WINDOW)).values
    else:
        keep = t.notna().values
    tk = t[keep]
    if len(tk) > CROP_ROWS:
        end = tk.sort_values().iloc[CROP_ROWS - 1].floor(WINDOW) + pd.Timedelta(WINDOW)
        keep &= (t < end).values
    return pd.concat([raw.iloc[:1], body[keep]])


class PretrainDataset(Dataset):
    """fixed: indices (validation patients) that get the same crop and mask at every evaluation."""

    def __init__(self, paths, tokenizer):
        self.paths, self.tokenizer, self.fixed = paths, tokenizer, set()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        raw = pd.read_pickle(self.paths[i])
        if i not in self.fixed:
            return self.tokenizer(crop_admission(raw, random))
        state, np_state = random.getstate(), np.random.get_state()
        rng = random.Random(i)
        random.seed(i)
        np.random.seed(i % 2 ** 32)
        d = self.tokenizer(crop_admission(raw, rng))
        random.setstate(state)
        np.random.set_state(np_state)
        return d
