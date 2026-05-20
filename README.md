# EHR_Tokenizer

Tokenization and foundation-model code for structured Electronic Health Records (EHR),
built on MIMIC-IV (OMOP-style concept events).

This repository contains the **EHR Tokenizer** and the **EHR Foundation Model (FM)**
training pipeline only. Data-generation, reinforcement-learning, and experiment-result
artifacts are intentionally excluded.

## What's here

### EHR Tokenizer
Converts a patient's event records (Item / Value / age-date) into model inputs. Three paths:

- **Base** — concept-id tokenization with value normalization.
- **EHR Tokenizer** — *combinations*-based merge over the unordered set of tokens within a
  `(Domain, visit_date)` group (order-independent greedy merge).
- **BPE Tokenizer** — *adjacent* merge over the ordered token list per group (standard
  byte-pair style, applied per domain).

### EHR Foundation Model
Pretraining (MLM / next-token) and linear-probing pipeline supporting multiple backbones:

- `our`, `our_discrete` — the continuous / discrete EHR encoders (this work)
- Baselines: GPT-2, LLaMA, Mamba, Hyena, BEHRT, CEHR-BERT

## Repository layout

```
dataloader/
  KU_Dataset.py            # Dataset wrapping the tokenizer
  converter/               # raw EHR -> tokenized DataFrame (MIMIC-IV, CEHR-BERT, ...)
  tokenizer/               # Tokenizer entry point + tf-idf utilities
  vocab/                   # vocab build scripts (artifacts NOT distributed - see vocab/README.md)
Model/
  our/, our_discrete/      # EHR FM backbones
  Behrt/, cherbert/        # BEHRT / CEHR-BERT baselines
  hf_model/                # GPT-2 / LLaMA / Mamba / Hyena wrappers + configs
trainer/
  run.py                   # entry point (dispatches by task)
  Pretrain.py              # pretraining
  linear_probing.py        # downstream linear probing
  config/                  # YAML configs (Pretrain / Pretrain_Bpe / Finetune / Linear_probing)
  utils/                   # loader / trainer / metrics / optimizer
tests/                     # tokenizer (BPE) unit tests
encoder_sample.py          # minimal model-load + dataloader example
setting.py                 # data path configuration (edit this)
```

## Data

MIMIC-IV is a **credentialed PhysioNet** resource and is **not distributed** here.

1. Preprocess MIMIC-IV into per-patient pickles (one DataFrame per patient with
   `Item`, `Value`, age-date columns).
2. Point `setting.py` at your pickle globs (defaults to `./data/mimic_4/{train,test}/*.pkl`).
3. Build the vocabularies — see [`dataloader/vocab/README.md`](dataloader/vocab/README.md).

All paths in the code are relative to the repository root; run commands from the repo root.

## Quick start

```python
# Tokenize a patient pickle
from dataloader.tokenizer.tokenizer import Tokenizer

tokenizer = Tokenizer(
    vocab_path="dataloader/vocab/",
    mode="mimiciv",
    use_EHR_tokenizer=False,   # or use_BPE_tokenizer=True
    add_vs_ve=False,
)
inputs = tokenizer(pkl_path)

# Build a dataset
from dataloader.KU_Dataset import KU_Dataset
dataset = KU_Dataset(paths, model="our", mode="mimiciv", EHR_tokenizer=False)
```

See [`encoder_sample.py`](encoder_sample.py) for a model-load + DataLoader example.

### Pretraining

```bash
python -m trainer.run        # reads trainer/config/Pretrain.yaml
```

Select the backbone and tokenizer path via the YAML config
(`model`, `EHR_Tokenizer`, `BPE_Tokenizer`).

## Install

```bash
pip install -r requirements.txt
```

## License / data use

Code is released for research use. The MIMIC-IV data and any vocabularies derived
from it are governed by the PhysioNet Credentialed Health Data Use Agreement and are
not included in this repository.
