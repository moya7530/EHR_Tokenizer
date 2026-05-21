# Tokenizer training (merge-rule learning)

Code that **learns** the per-domain merge rules consumed by the vocab assembly
scripts in [`dataloader/vocab/`](../../vocab/). Imported here from the standalone
`BPE` research repo and re-pathed to this project's layout.

All scripts use repository-root-relative paths and expect to be run from the
repo root (`EHR_Tokenizer/`).

## The two tokenizers (naming)

Both schemes are learned by the **same** trainer from the same corpus. The names
match the methods used at inference time in
[`dataloader/converter/mimic_4_converter.py`](../../converter/mimic_4_converter.py):

| Name | Scheme | Per-step merge | Order | Output file |
|---|---|---|---|---|
| **EHR Tokenizer** | combination-based | highest-frequency *unordered* pair within a visit (`itertools.combinations`) | order-independent | `<domain>_vocab.json` |
| **BPE Tokenizer** | adjacent-only | highest-frequency *adjacent* bigram (standard BPE) | order-aware | `<domain>_adj_vocab.json` |
| *Element tokenizer* | none | — (raw concept tokens) | — | — |

Domains: `condition`, `Drug`, `Measurement`, `Procedure`, `visit_occurrence`, `others`.

## MIMIC-IV pipeline — [`mimic_iv/`](mimic_iv/)

This is the active pipeline for this project.

1. **`make_corpus.py`** — applies the default `MIMIC_4_Converter` to the patient
   pickles under `./data/mimic_4/patients_ehr/`, groups by `visit_date`, and
   writes one `text_<domain>.txt` per domain to `./data/bpe/corpus/`.
   (Item is already in vocab-ID space in the pickles, so the corpus is ID-space.)

2. **`tokenizer_trainer.py`** — learns both merge schemes per domain from the
   corpus and writes them to `./data/bpe/result/`:
   - `train_EHR_Tokenizer()` → `<domain>_vocab.json` (+ `<domain>_counter.json`)
   - `train_BPE_Tokenizer()` → `<domain>_adj_vocab.json` (+ `<domain>_adj_counter.json`)

   ```bash
   python dataloader/tokenizer/train/mimic_iv/tokenizer_trainer.py --mode both
   # --mode ehr | bpe | both   --vocab-size 3000   --domains Drug Measurement
   ```

3. **`read_result.py`** — applies each tokenizer to an eval corpus and compares
   1..4-gram repetitiveness (Element vs BPE vs EHR), writing a histogram PNG and
   an n-gram report under `./data/bpe/result/`.

### Wiring to vocab assembly

The trainer output feeds the existing assembly scripts in `dataloader/vocab/`:

- **BPE**: [`make_BPE_Tokenizer_vocab.py`](../../vocab/make_BPE_Tokenizer_vocab.py)
  reads `<domain>_adj_vocab.json` from `--bpe-result-dir` (defaults to
  `./data/bpe/result`, i.e. the trainer's output dir — no extra step needed).
- **EHR**: [`make_EHR_Tokenizer_vocab.py`](../../vocab/make_EHR_Tokenizer_vocab.py)
  reads `<domain>_vocab.json` from `./dataloader/vocab/mimic_iv_EHR_vocab/`.
  Copy the EHR `<domain>_vocab.json` files from `./data/bpe/result/` into that
  directory (or symlink) before running it.

## Legacy OMOP pipeline — [`omop/`](omop/)

The earlier KUMC **OMOP-CDM** scripts (different dataset, combination-based /
EHR-style only). Kept for reference; they require OMOP artifacts that are **not**
distributed with this repo (paths point at `./data/omop/`). See
[`omop/README.md`](omop/README.md).

## Data layout (git-ignored)

```
data/
├── mimic_4/patients_ehr/*.pkl   # input patient records (Item = vocab IDs)
├── bpe/corpus/text_<domain>.txt # make_corpus.py output
├── bpe/result/<domain>_vocab.json       # EHR Tokenizer merges
├── bpe/result/<domain>_adj_vocab.json   # BPE Tokenizer merges
└── omop/...                      # legacy OMOP artifacts (not provided)
```
