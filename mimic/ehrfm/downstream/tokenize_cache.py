"""Tokenize every downstream sample once per arm and cache the model inputs.

  1. rows of the current admission up to the prediction time (inclusive); the demographic row is always kept.
     --history adds the earlier admissions;
  2. diagnosis codes are assigned at discharge, so the diagnoses_icd rows of the current admission are removed. A
     diagnosis row of an earlier admission is kept if Time < admittime and Time <= previous discharge + 24 h;
  3. date-only sources (procedures_icd, omr) count at the end of their day; rows without a time are dropped;
  4. the arm converts and merges the cut record;
  5. the demographic token and the most recent tokens are kept so that CLS + body + EOS <= 512.

Output cache/<arm>[_history]/: ids, vdate, dom [N, 512], length (real tokens with CLS and EOS), n_tok (tokens before
truncation), n_raw (rows after the time cut). Decoders use the same cache without CLS (extract_emb.py).

Usage: python -m ehrfm.downstream.tokenize_cache --arm ehr_tau5000 --workers 32
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ..paths import MAXLEN, data, patient_dir
from ..tokenizer import Tokenizer

BODY = MAXLEN - 2
RAW_CAP = 20000               # longer records are cut to the most recent whole days first (speed only)
DX_AFTER_PREV_DISCH = pd.Timedelta(hours=24)
DATE_ONLY = ['procedures_icd', 'omr']
END_OF_DAY = pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

TOK, SRC, HISTORY = None, None, False


def _init(arm, history):
    global TOK, SRC, HISTORY
    TOK, SRC, HISTORY = Tokenizer(arm, 'our', mlm=False, row_cap=None), patient_dir(arm), history


def cut_history(df, admittime, pred_time, prev_disch):
    t = pd.to_datetime(df['Time'])
    t_eff = t.where(~df['FileName'].isin(DATE_ONLY), t + END_OF_DAY)
    is_dx = df['FileName'] == 'diagnoses_icd'
    if pd.isna(prev_disch):
        dx_ok = pd.Series(False, index=df.index)
    else:
        dx_ok = (t < admittime) & (t <= prev_disch + DX_AFTER_PREV_DISCH)
    keep = t.notna() & (t_eff <= pred_time) & (~is_dx | dx_ok)
    if not HISTORY:
        keep &= (t_eff >= admittime)
    keep.iloc[0] = True                                   # demographic row
    out = df[keep.values]
    n_raw = len(out) - 1
    if n_raw > RAW_CAP:
        body = out.iloc[1:]
        day = (body['age'] * 365 + body['date']).to_numpy()
        thr = np.sort(day)[-RAW_CAP]
        out = pd.concat([out.iloc[:1], body[day >= thr]])
    return out, n_raw


def encode(raw):
    df = TOK.converter(raw)
    n_tok = len(df)
    if n_tok > BODY:
        demo = df['FileName'].eq('gender').to_numpy()
        head = df[demo]
        df = pd.concat([head, df[~demo].iloc[-(BODY - len(head)):]]).reset_index(drop=True)
    d = TOK.encode(df)
    return (d['input_ids'].numpy(), d['visit_date'].numpy(), d['domain'].numpy(),
            int(d['attention_mask'].sum()), n_tok)


def work(job):
    sid, rows = job
    df = pd.read_pickle(os.path.join(SRC, f'{sid}.pkl'))
    out = []
    for sample, admittime, pred_time, prev_disch in rows:
        raw, n_raw = cut_history(df, admittime, pred_time, prev_disch)
        out.append((sample, *encode(raw), n_raw))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--history', action='store_true')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    s = pd.read_parquet(data('tasks', 'samples.parquet'))
    n, out = len(s), data('cache', a.arm + ('_history' if a.history else ''))
    os.makedirs(out, exist_ok=True)
    mm = lambda name, dt, shape: np.lib.format.open_memmap(f'{out}/{name}.npy', 'w+', dt, shape)
    arrays = [mm('ids', np.int32, (n, MAXLEN)), mm('vdate', np.int32, (n, MAXLEN)), mm('dom', np.int8, (n, MAXLEN)),
              mm('length', np.int16, (n,)), mm('n_tok', np.int32, (n,)), mm('n_raw', np.int32, (n,))]
    jobs = [(int(sid), list(zip(g['sample'], g['admittime'], g['pred_time'], g['prev_dischtime'])))
            for sid, g in s.groupby('subject_id', sort=False)]
    with Pool(a.workers, initializer=_init, initargs=(a.arm, a.history)) as pool:
        for res in pool.imap_unordered(work, jobs, chunksize=8):
            for sample, *vals in res:
                for arr, v in zip(arrays, vals):
                    arr[sample] = v
    for arr in arrays:
        arr.flush()
    assert (arrays[3] > 0).all(), 'some samples were not tokenized'
    with open(f'{out}/meta.json', 'w') as f:
        json.dump({'arm': a.arm, 'history': a.history, 'samples': n}, f)
    print(f'{n} samples -> {out}')


if __name__ == '__main__':
    main()
