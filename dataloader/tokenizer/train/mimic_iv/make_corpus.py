"""
Build the per-domain training corpus for the MIMIC-IV EHR Tokenizer / BPE
training pipeline.

For every patient pickle under ``./data/mimic_4/patients_ehr/`` the default
``MIMIC_4_Converter`` is applied (Item is already in vocab-ID space), the rows
are grouped by ``visit_date``, and the concept IDs of each visit are joined into
a space-separated string. Visits are separated by ``#``. The result is written
as one ``text_<domain>.txt`` file per domain under ``./data/bpe/corpus/``.

These corpus files are consumed by ``tokenizer_trainer.py`` to learn the
per-domain merge rules.

Run from the repository root:
    python dataloader/tokenizer/train/mimic_iv/make_corpus.py
"""
import os
import sys
sys.path.append(os.getcwd())

import pandas as pd
from tqdm import tqdm
from glob import glob
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict

# Project converter (Item already mapped to vocab IDs in the patient pickles).
try:
    from dataloader.converter.mimic_4_converter import MIMIC_4_Converter
except ImportError:
    class MIMIC_4_Converter:
        def load(self, path): return self
        def __call__(self, df): return df

# --- Repository-root-relative paths -----------------------------------------
PATIENT_GLOB = './data/mimic_4/patients_ehr/*.pkl'
VOCAB_DIR = './dataloader/vocab'
OUTPUT_DIR = './data/bpe/corpus'
MAX_FILES = 10000  # cap on number of patient files to read; set None for all

# --- Worker globals ---------------------------------------------------------
converter = None
global_columns_map = None


def init_worker(vocab_path, columns_map):
    """Each worker loads its own converter and the domain -> FileName mapping."""
    global converter, global_columns_map
    converter = MIMIC_4_Converter()
    converter.load(vocab_path)
    global_columns_map = columns_map


def process_file_all_categories(p):
    """Read one patient pickle and return {domain: corpus_text} for every domain."""
    try:
        results = {}

        df_origin = pd.read_pickle(p)
        if converter:
            df_origin = converter(df_origin)

        for category, target_cols in global_columns_map.items():
            df = df_origin[df_origin['FileName'].isin(target_cols)]

            if df.empty:
                results[category] = ""
                continue

            df_list = df.groupby('visit_date')['Item'].apply(list).reset_index(drop=True)
            person_text = []
            for visit_items in df_list:
                if len(visit_items) > 0:
                    visit_str = ' '.join(map(str, visit_items))
                    person_text.append(visit_str)

            results[category] = '#'.join(person_text) + '#' if person_text else ""

        return results

    except Exception as e:
        print(f"Error processing {p}: {e}")
        return None


if __name__ == '__main__':
    path_list = glob(PATIENT_GLOB)
    if MAX_FILES is not None:
        path_list = path_list[:MAX_FILES]

    if not path_list:
        print(f"No patient files found at {PATIENT_GLOB}.")
        sys.exit()

    # domain -> list of source FileName tables
    columns_map = {
        'condition': ['diagnoses_icd'],
        'Procedure': ['procedures_icd'],
        'visit_occurrence': ['admissions', 'transfers', 'discharge'],
        'Measurement': ['chartevents', 'labevents', 'omr', 'microbiologyevents'],
        'Drug': ['emar', 'prescriptions', 'pharmacy', 'ingredientevents'],
        'others': ['inputevents', 'datetimeevents', 'outputevents', 'services'],
    }

    num_workers = 24
    print(f"Processing {len(path_list)} files with {num_workers} workers (one-pass).")

    aggregated_results = defaultdict(list)

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=init_worker,
        initargs=(VOCAB_DIR, columns_map),
    ) as executor:
        for result_dict in tqdm(
            executor.map(process_file_all_categories, path_list, chunksize=10),
            total=len(path_list),
            desc="Total Processing",
        ):
            if result_dict:
                for category, text in result_dict.items():
                    if text:
                        aggregated_results[category].append(text)

    print("Aggregation done. Writing corpus files...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for category, texts in aggregated_results.items():
        save_path = os.path.join(OUTPUT_DIR, f'text_{category}.txt')
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(texts))
        print(f"Saved: {save_path} (lines: {len(texts)})")

    print("Done.")
