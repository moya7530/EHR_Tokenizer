# OMOP CDM pipeline (internal and external validation)

The same protocol as [`../mimic`](../mimic) for hospital data in OMOP CDM format. The tokenizer and the models are
trained on two sites and evaluated on held-out patients of those sites (internal) and on a third site (external).
Everything is set in [`configs/default.yaml`](configs/default.yaml).

## Input

`<raw_root>/<SITE>/<table>.csv` for `person`, `visit_occurrence`, `condition_occurrence`, `drug_exposure`,
`measurement`, `procedure_occurrence`, `device_exposure` and `observation`. The hospital data are not public.

## Run

```bash
cp configs/local.example.yaml configs/local.yaml      # set the data and output folders
python -m kumc_ehr.check_env --config configs/local.yaml
python -m kumc_ehr.paths     --config configs/local.yaml
bash scripts/run_all.sh configs/local.yaml
```

`run_all.sh` builds the data and tokenizers, checks them, runs the pretraining and probing jobs listed under `plan`
on the configured GPU groups, and writes `<result_root>/summary.md`. A second call continues where the first stopped.

| Step | Module |
|---|---|
| event tables, patient split | `preprocess`, `split` |
| merges, vocabularies, token stores | `merges`, `trainers`, `store` |
| diagnosis tasks ([`configs/tasks_kumc.yaml`](configs/tasks_kumc.yaml)), model inputs | `tasks`, `cache` |
| pretraining, embeddings, linear probes | `pretrain`, `extract`, `probe` |
| paired bootstrap and tables | `compare`, `analysis`, `report` |

Arms: `atomic` (one token per code), `ehr_tau<T>`, `bpe_m<T>` (BPE with the merge counts of `ehr_tau<T>`) and random
merges. A merge group is one visit, day and domain.

`bash tests/run_smoke.sh` runs everything on a synthetic CDM.
