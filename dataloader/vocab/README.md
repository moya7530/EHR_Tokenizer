# Vocabulary artifacts

The vocabulary files are **derived from MIMIC-IV** and are **not distributed** in
this repository. MIMIC-IV is a credentialed PhysioNet resource — you must build
the vocabularies yourself from your own copy of the data.

## Files expected at runtime

Place the following under `dataloader/vocab/` (this directory):

| File / dir | Used by | Purpose |
|---|---|---|
| `mimic4_vocab.pkl` | default tokenizer path | base concept-id → token-id map |
| `mimic4_normalized_vocab.pkl` | `MIMIC_4_Converter` | value normalization (mean/std per concept) |
| `mimic4_EHR_vocab.pkl` | EHR Tokenizer path | base concepts + EHR merge tokens |
| `mimic4_BPE_vocab.pkl` | BPE Tokenizer path | base concepts + BPE merge tokens |
| `mimic_iv_EHR_vocab/{domain}_vocab.json` | EHR Tokenizer | per-domain merge frequency maps |
| `mimic_iv_BPE_vocab/{domain}_vocab.json` | BPE Tokenizer | per-domain merge frequency maps |
| `cherbert_vocab_with_special_tokens.pkl`, `normalize_dropna.csv` | CEHR-BERT path | CEHR-BERT vocab + normalization |
| `BEHRT_vocab.pkl`, `age_vocab.pkl` | BEHRT path | BEHRT token + age vocab |

Domains: `condition`, `Drug`, `Measurement`, `Procedure`, `visit_occurrence`, `others`.

## Build scripts

- `make_EHR_Tokenizer_vocab.py` — assembles `mimic4_EHR_vocab.pkl` (combinations-based
  EHR merge vocabulary) from the base vocab + per-domain merge rules.
- `make_BPE_Tokenizer_vocab.py` — assembles `mimic4_BPE_vocab.pkl` and the per-domain
  `mimic_iv_BPE_vocab/*.json` from pre-trained adjacent-BPE merge rules.
  Point it at your merge-rule directory via `--bpe-result-dir` or `BPE_RESULT_DIR`.

All output paths are resolved relative to the repository root.
