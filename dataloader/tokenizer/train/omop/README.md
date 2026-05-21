# Legacy OMOP-CDM tokenizer training (reference)

The original KUMC **OMOP-CDM** merge-rule training scripts, predating the
MIMIC-IV pipeline in [`../mimic_iv/`](../mimic_iv/). They implement only the
combination-based scheme (the **EHR Tokenizer** style); there is no adjacent/BPE
trainer here.

> **These scripts require OMOP-CDM artifacts that are NOT distributed with this
> repository** (patient pickles, `frequency.pkl`, count/vocab JSONs, a Wikipedia
> parquet for the baseline). All paths are repo-root-relative placeholders under
> `./data/omop/`. They are kept for reference and are not part of the active
> MIMIC-IV workflow.

| File | Role |
|---|---|
| `make_corpus.py` | Build the OMOP corpus `text.txt` (single process) |
| `make_corpus_multiprocess.py` | Multiprocess corpus builder |
| `make_vocab.py` | Filter a concept-count JSON to counts ≥ 2000 |
| `tokenizer_trainer.py` | Combination-based (EHR-style) merge trainer |
| `tokenizer_trainer_multiprocess.py` | Multiprocess pair-counting variant |
| `tokenizer_trainer_sampling.py` | `top_n`-capped sampling variant |
| `encoder.py` | Standalone subword-BPE reference encoder (needs `nltk`, `toolz`) |
| `read_result.py` | n-gram repetitiveness comparison (+ Wikipedia baseline) |
| `ppl.py` | n-gram repetition + GPT-2 perplexity demo (needs `transformers`, `torch`) |
| `utils.py` | concept-id translation + vocab frequency plot |

Expected data layout (not provided):

```
data/omop/
├── frequency.pkl                # concept frequency Series
├── train/*.pkl                  # patient OMOP records
├── text.txt                     # built corpus
├── vocab.json / vocab2.json     # merge vocab in / out
├── counter.json / counter2.json
├── test.json                    # concept-count JSON
├── result/*.csv                 # visit-count stats
└── png/*.png                    # plots
```
