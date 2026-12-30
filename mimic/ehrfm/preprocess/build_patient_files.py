"""Per-patient event tables -> de-duplicated patient files.

Input  events/<subject_id>.parquet, one row per event, in source order. The first row is the demographic
row (FileName = 'gender', Item = 'M' | 'F'); the others have
  Time      event time (NaT allowed)
  FileName  MIMIC-IV table (labevents, chartevents, prescriptions, diagnoses_icd, ...)
  Item      itemid, drug name, ICD code, ... as a string
  age, date age in years and day index (0-364) at the event
Output patients_id/ or patients_recorded/<subject_id>.pkl with columns Time, FileName, Item (element token id),
age, date, visit_date (365 * age + date), Domain.

An element code is kept once per 30-minute window. The rows of one (FileName, Time) are ordered by token id
(--order id) or keep the order of the source tables (--order recorded).

Usage: python -m ehrfm.preprocess.build_patient_files --order id --workers 32
       python -m ehrfm.preprocess.build_patient_files --order recorded --workers 32
"""
import argparse
import os
from multiprocessing import Pool

import pandas as pd

from ..converter import DOMAIN_MAP
from ..paths import WINDOW, data

PREFIX = {'diagnoses_icd': 'd_', 'procedures_icd': 'p_'}
END_OF_DAY_FIRST = {'diagnoses_icd': 1, 'discharge': 2, 'transfers': 2}

VOCAB, ORDER = None, None


def convert(ev, vocab, order):
    demo, df = ev.iloc[0], ev.iloc[1:].copy()
    df['Item'] = df['Item'].astype(str).str.replace(r'\.0$', '', regex=True)
    for name, prefix in PREFIX.items():
        m = df['FileName'] == name
        df.loc[m, 'Item'] = prefix + df.loc[m, 'Item']
    df['Item'] = df['Item'].map(vocab)
    df['Time'] = df['Time'].ffill()
    df['_p'] = df['FileName'].map(END_OF_DAY_FIRST).fillna(0)
    df['_src'] = range(len(df))
    df = df.sort_values(['age', 'date', '_p', '_src']).reset_index(drop=True)
    df = df[df['Item'].notna()].reset_index(drop=True)
    df['visit_date'] = 365 * df['age'] + df['date']
    df['Domain'] = df['FileName'].map(DOMAIN_MAP).fillna(8).astype(int)
    df['_w'] = pd.to_datetime(df['Time']).dt.floor(WINDOW)
    df = df.drop_duplicates(['_w', 'Item'], keep='first').reset_index(drop=True)
    df['_g'] = df.groupby(['FileName', 'Time'], sort=False).ngroup()
    df = df.sort_values(['_g', 'Item' if order == 'id' else '_src'], kind='stable')
    df = df[['Time', 'FileName', 'Item', 'age', 'date', 'visit_date', 'Domain']].reset_index(drop=True)
    if df.empty:
        return None
    head = pd.DataFrame({'Time': df['Time'].iloc[0], 'FileName': 'gender', 'Item': demo['Item'],
                         'age': df['age'].iloc[0], 'date': df['date'].iloc[0]}, index=[0])
    return pd.concat([head, df]).reset_index(drop=True)


def _init(order):
    global VOCAB, ORDER
    VOCAB, ORDER = pd.read_pickle(data('vocab', 'mimic4_vocab.pkl')), order


def work(name):
    out = convert(pd.read_parquet(data('events', name)), VOCAB, ORDER)
    if out is None:
        return 0
    out.to_pickle(data(f'patients_{ORDER}', name.replace('.parquet', '.pkl')))
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--order', choices=['id', 'recorded'], required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    os.makedirs(data(f'patients_{a.order}'), exist_ok=True)
    names = sorted(f for f in os.listdir(data('events')) if f.endswith('.parquet'))
    with Pool(a.workers, initializer=_init, initargs=(a.order,)) as p:
        n = sum(p.imap_unordered(work, names, chunksize=16))
    print(f'{n} of {len(names)} patients -> {data(f"patients_{a.order}")}')


if __name__ == '__main__':
    main()
