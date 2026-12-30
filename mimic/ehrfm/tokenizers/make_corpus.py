"""Merge-training corpus: one line per patient and domain, groups separated by '#'.

A group = the codes of one domain in one 30-minute window (the merge group of converter.py). Test patients are
excluded. Usage: python -m ehrfm.tokenizers.make_corpus --order id | recorded  [--workers 32]
Output: merges/<order>/corpus/text_<domain>.txt
"""
import argparse
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from ..converter import effective_time
from ..paths import WINDOW, data, test_subjects

DOMAIN_FILES = {
    'Drug': ['emar', 'prescriptions', 'pharmacy', 'ingredientevents'],
    'Measurement': ['chartevents', 'labevents', 'omr', 'microbiologyevents'],
    'Procedure': ['procedures_icd'],
    'others': ['inputevents', 'datetimeevents', 'outputevents', 'services'],
}


def groups_of(path):
    df = pd.read_pickle(path).iloc[1:]
    df = df[df['Item'].notna()].copy()
    df['Time'] = df['Time'].ffill()
    t, eff = effective_time(df)
    df = df.assign(_w=t.dt.floor(WINDOW).values, _eff=eff.values, _row=range(len(df)))[t.notna().values]
    df = df.sort_values(['_eff', '_row'], kind='stable')
    out = {}
    for domain, files in DOMAIN_FILES.items():
        sub = df[df['FileName'].isin(files)]
        parts = [' '.join(str(int(x)) for x in items) for items in sub.groupby('_w', sort=True)['Item'].apply(list)] \
            if len(sub) else []
        out[domain] = '#'.join(parts) + '#' if parts else ''
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--order', choices=['id', 'recorded'], required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    test, src = test_subjects(), data(f'patients_{a.order}')
    files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith('.pkl') and f[:-4] not in test)
    out = data('merges', a.order, 'corpus')
    os.makedirs(out, exist_ok=True)
    text = defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(groups_of, files, chunksize=20):
            for d, x in res.items():
                if x:
                    text[d].append(x)
    for d in DOMAIN_FILES:
        lines = text[d]
        with open(os.path.join(out, f'text_{d}.txt'), 'w') as f:
            f.write('\n'.join(lines))
        print(f'{d}: {len(lines)} patients, {sum(x.count("#") for x in lines)} groups')


if __name__ == '__main__':
    main()
