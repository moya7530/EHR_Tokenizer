"""
Legacy OMOP-CDM corpus builder (multiprocessed).

Multiprocess variant of ``make_corpus.py``. Requires KUMC OMOP CDM artifacts
that are NOT distributed with this repo. Paths are repo-root-relative
placeholders under ``./data/omop/``.
"""
import pandas as pd
from tqdm import tqdm
from glob import glob
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

FREQUENCY_PATH = './data/omop/frequency.pkl'
PATIENT_GLOB = './data/omop/train/*.pkl'
OUTPUT_PATH = './data/omop/text.txt'

# Loaded at module level so fork-based workers inherit it as a global.
frequency = pd.read_pickle(FREQUENCY_PATH)

columns = ['condition_concept_id', 'measurement_concept_id', 'drug_concept_id',
           'procedure_concept_id', 'observation_concept_id', 'device_concept_id']


def process_file(p, columns):
    df = pd.read_pickle(p)
    person_text = ''
    for _, row in df[1:].iterrows():
        merged_list = []
        for x in row[columns].dropna():
            if isinstance(x, list):
                merged_list.extend(list(set(x)))
        sorted_list = sorted(merged_list, key=lambda x: frequency.index.get_loc(x))
        if len(sorted_list) > 0:
            result = ' '.join(map(str, sorted_list))
            person_text += result + '#'
    return person_text[:-3]


def wrapper(p):
    return process_file(p, columns)


if __name__ == '__main__':
    path = glob(PATIENT_GLOB)
    with ProcessPoolExecutor(max_workers=4) as executor:
        results = list(tqdm(executor.map(wrapper, path), total=len(path), desc="Processing"))
    EHR_text = '\n'.join(results)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        f.write(EHR_text)
    print(f"Saved corpus to {OUTPUT_PATH}")
