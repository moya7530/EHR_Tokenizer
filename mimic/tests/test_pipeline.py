"""Synthetic patients through the whole tokenizer path: event tables -> patient files -> merges -> model inputs.

Run from the mimic/ folder: python tests/test_pipeline.py   (or pytest tests)
"""
import os
import random
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
PANEL = ['L1', 'L2', 'L3']                       # codes that always occur together, recorded in random order
DRUGS = ['A', 'B', 'C', 'D']


def make_data(root, n=40):
    rng = random.Random(0)
    for d in ('events', 'vocab'):
        os.makedirs(os.path.join(root, d))
    special = ['PAD', 'CLS', 'EOS', 'MASK', 'UNK', 'F', 'M']
    codes = PANEL + ['L4'] + DRUGS + ['admit', 'd_X1']
    pd.Series(range(len(special + codes)), index=special + codes).to_pickle(os.path.join(root, 'vocab', 'mimic4_vocab.pkl'))
    for pid in range(n):
        rows = [dict(Time=None, FileName='gender', Item=rng.choice('MF'), age=60, date=0)]
        for day in range(3):
            t = pd.Timestamp('2150-01-01 08:00') + pd.Timedelta(days=day)
            add = lambda f, i, h=0: rows.append(dict(Time=str(t + pd.Timedelta(hours=h)), FileName=f, Item=i, age=60, date=day))
            add('admissions', 'admit')
            for h in (1, 2):
                for code in rng.sample(PANEL, 3) + (['L4'] if rng.random() < .3 else []):
                    add('labevents', code, h)
                add('labevents', 'L1', h)        # repeated record, removed by the 30-minute de-duplication
                add('prescriptions', rng.choice(DRUGS), h)
        add('diagnoses_icd', 'X1', 12)
        pd.DataFrame(rows).to_parquet(os.path.join(root, 'events', f'{pid}.parquet'))
    with open(os.path.join(root, 'test_subjects.txt'), 'w') as f:
        f.write('0\n1\n')


def run(root, *args):
    subprocess.run([sys.executable, '-m', *args], check=True, cwd=HERE, env=dict(os.environ, MIMIC_ROOT=root),
                   stdout=subprocess.DEVNULL)


def test_pipeline():
    with tempfile.TemporaryDirectory() as root:
        make_data(root)
        for order in ('id', 'recorded'):
            run(root, 'ehrfm.preprocess.build_patient_files', '--order', order, '--workers', '2')
            run(root, 'ehrfm.tokenizers.make_corpus', '--order', order, '--workers', '2')
            for domain in ('Drug', 'Measurement', 'Procedure', 'others'):
                run(root, 'ehrfm.tokenizers.train_merges', '--order', order, '--domain', domain, '--min_freq', '50')
        for arm in ('ehr_tau50', 'bpe_tau50', 'random_tau50'):
            run(root, 'ehrfm.tokenizers.assemble_vocab', '--arm', arm)
        code = ("from ehrfm.tokenizer import Tokenizer; from ehrfm.paths import data, patient_dir; import pandas as pd\n"
                "n = {}\n"
                "for arm in ('element', 'ehr_tau50', 'bpe_tau50', 'random_tau50'):\n"
                "    t = Tokenizer(arm, 'our', mlm=False)\n"
                "    n[arm] = sum(int(t(pd.read_pickle(patient_dir(arm) + f'/{p}.pkl'))['attention_mask'].sum()) for p in range(40))\n"
                "print(n)\n"
                "assert n['ehr_tau50'] < n['bpe_tau50'] < n['element'] and n['ehr_tau50'] < n['random_tau50']\n")
        subprocess.run([sys.executable, '-c', code], check=True, cwd=HERE, env=dict(os.environ, MIMIC_ROOT=root))


if __name__ == '__main__':
    test_pipeline()
    print('passed')
