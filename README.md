# EHR Tokenizer

Code for the EHR Tokenizer: a tokenizer for structured electronic health records that merges codes recorded together
into single tokens, and the foundation models pretrained on its output.

A clinical event group (codes of one domain recorded in the same time window) has no meaningful internal order. The
EHR Tokenizer therefore learns and applies merges on the *set* of codes in a group, while BPE only merges codes that
happen to be adjacent. Merges are learned until the most frequent pair falls below a threshold `tau`.

| Folder | Data | Contents |
|---|---|---|
| [`mimic/`](mimic/) | MIMIC-IV v3.0 (task labels: v2.2 tables) | tokenizers, pretraining, downstream tasks, linear probing |
| [`kumc/`](kumc/) | multi-site hospital data in OMOP CDM format | the same protocol for internal and external validation, one config file |

Both cover the element tokenizer (one token per code), the EHR Tokenizer, merge-count-matched BPE and random merges,
and four backbones: our encoder, CEHR-BERT, GPT-2 and LLaMA.

## Not included

No patient data, vocabularies, learned merges, model weights or results are in this repository. The vocabularies and
merge lists are derived from MIMIC-IV (PhysioNet Credentialed Health Data Use Agreement) and from hospital records,
and have to be built from your own copy of the data with the scripts here.

## Install

```bash
pip install -r requirements.txt
```

## Check the installation (synthetic data, CPU)

```bash
cd mimic && python tests/test_pipeline.py     # tokenizer path, a few seconds
cd kumc  && bash tests/run_smoke.sh           # full pipeline on a synthetic OMOP CDM, long on CPU
```

## License

The code is released for research use. MIMIC-IV must be obtained from [PhysioNet](https://physionet.org/content/mimiciv/).
