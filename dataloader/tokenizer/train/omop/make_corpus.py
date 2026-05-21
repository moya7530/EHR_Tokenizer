"""
Legacy OMOP-CDM corpus builder (KUMC pipeline).

Reads per-patient OMOP pickles, orders each visit's concept IDs by global
frequency, and joins them into a space-separated, '#'-visit-delimited corpus.
This is the OMOP counterpart of the MIMIC-IV ``make_corpus.py`` and feeds the
legacy (combination-based / EHR-style) ``tokenizer_trainer.py`` in this folder.

NOTE: requires KUMC OMOP CDM artifacts that are NOT distributed with this repo
(``frequency.pkl`` and patient pickles). Paths below are repo-root-relative
placeholders under ``./data/omop/``.
"""
import pandas as pd
from glob import glob
from tqdm import tqdm

FREQUENCY_PATH = './data/omop/frequency.pkl'
PATIENT_GLOB = './data/omop/train/*.pkl'
OUTPUT_PATH = './data/omop/text.txt'

if __name__ == '__main__':
    frequency = pd.read_pickle(FREQUENCY_PATH)
    path = glob(PATIENT_GLOB)
    columns = ['condition_concept_id', 'measurement_concept_id', 'drug_concept_id',
               'procedure_concept_id', 'observation_concept_id', 'device_concept_id']

    EHR_text = ''
    for i, p in tqdm(enumerate(path), total=len(path)):
        df = pd.read_pickle(p)
        person_text = ''
        for _, row in df[1:].iterrows():
            merged_list = []
            for x in row[columns].dropna():
                if isinstance(x, list):
                    merged_list.extend(x)
            sorted_list = sorted(merged_list, key=lambda x: frequency.index.get_loc(x))
            result = ' '.join(map(str, sorted_list))
            person_text += result + ' # '
        EHR_text += person_text + '\n'

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as file:
        file.write(EHR_text)
    print(f"Saved corpus to {OUTPUT_PATH}")
