"""Data locations and tokenizer arm names.

All data live under $MIMIC_ROOT (default: ./data), which is never part of this repository:
  events/<subject_id>.parquet       per-patient event table (input, see README)
  patients_id/<subject_id>.pkl      de-duplicated patient file, rows of one (source, time) ordered by code id
  patients_recorded/<subject_id>.pkl  same rows in recorded order (used by the BPE and random-merge arms)
  test_subjects.txt                 held-out test patients, one subject id per line
  vocab/mimic4_vocab.pkl            element vocabulary (pandas Series: code -> token id)
  vocab/<arm>/                      vocab.pkl + merge_rules.json of a merge arm
  merges/                           merge-training corpus and learned merges
  tasks/                            ACES labels, samples.parquet
  cache/<arm>/                      tokenized downstream inputs

Arms: element | ehr_tau<T>[_<name>] | bpe_tau<T> | random_tau<T> | medtok
"""
import os

ROOT = os.environ.get('MIMIC_ROOT', os.path.join(os.getcwd(), 'data'))
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOW = '30min'                      # de-duplication window and merge group
MAXLEN = 512


def data(*parts):
    return os.path.join(ROOT, *parts)


def merges_vocab(arm):
    """True if the arm has merged tokens (its own vocabulary directory)."""
    return arm.startswith(('ehr_', 'bpe_', 'random_'))


def patient_dir(arm):
    """Adjacent-pair merges depend on the order of the codes, so those arms read the recorded order."""
    return data('patients_recorded' if arm.startswith(('bpe_', 'random_')) else 'patients_id')


def test_subjects():
    with open(data('test_subjects.txt')) as f:
        return {line.strip() for line in f if line.strip()}
