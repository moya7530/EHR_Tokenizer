# MIMIC-IV pipeline

Run every command from this folder. Data are read from and written to `$MIMIC_ROOT` (default `./data`); the layout is
listed in [`ehrfm/paths.py`](ehrfm/paths.py).

## Input

1. `events/<subject_id>.parquet` (MIMIC-IV v3.0): one row per event in the order of the source tables. The first row is the
   demographic row (`FileName = 'gender'`, `Item = 'M' | 'F'`). Columns: `Time`, `FileName` (MIMIC-IV table), `Item`
   (itemid, drug name, ICD code, ... as a string), `age` (years), `date` (day index 0-364). The extraction from the
   MIMIC-IV tables into this format is not part of this repository.
2. `vocab/mimic4_vocab.pkl`: element vocabulary, a pandas Series `code -> token id` with ids 0..N-1. It must contain
   `PAD` (id 0), `CLS`, `EOS`, `MASK`, `M`, `F` and every code; ICD diagnosis and procedure codes carry the prefixes
   `d_` and `p_`.
3. `test_subjects.txt`: held-out patients. They are excluded from merge learning and pretraining.
4. `mimiciv/hosp/{admissions,diagnoses_icd}.csv.gz` (MIMIC-IV v2.2; they define the downstream admissions and labels),
   and `tasks/ccs_dx_icd10cm_2019_1.csv` from the
   [HCUP CCS for ICD-10-CM](https://hcup-us.ahrq.gov/toolssoftware/ccs10/ccs10.jsp) download page.

[`tests/test_pipeline.py`](tests/test_pipeline.py) builds a small synthetic example of inputs 1-3.

## 1. Patient files and tokenizers

```bash
for order in id recorded; do
  python -m ehrfm.preprocess.build_patient_files --order $order --workers 32
  python -m ehrfm.tokenizers.make_corpus --order $order --workers 32
  for domain in Drug Measurement Procedure others; do
    python -m ehrfm.tokenizers.train_merges --order $order --domain $domain
  done
done
for arm in ehr_tau5000 bpe_tau5000 random_tau100; do python -m ehrfm.tokenizers.assemble_vocab --arm $arm; done
```

| Arm | Tokens |
|---|---|
| `element` | one token per code |
| `ehr_tau<T>` | EHR Tokenizer, merges with pair frequency >= T (main setting `ehr_tau5000`) |
| `bpe_tau<T>` | adjacent-pair merges on the recorded order, as many per domain as `ehr_tau<T>` |
| `random_tau<T>` | the same with randomly chosen pairs |

A code is kept once per 30-minute window, and codes are merged only within one domain and one 30-minute window.

## 2. Pretraining

```bash
torchrun --nproc_per_node=2 -m ehrfm.pretrain --backbone our --arm ehr_tau5000 --seed 42 --out runs/our_ehr_tau5000_s42
```

`--backbone our | cehr | gpt | llama`. Encoders use masked language modelling, decoders next-token prediction. The
settings in [`configs/pretrain.yaml`](configs/pretrain.yaml) are the same for every run.
`--train_fraction` pretrains on a patient subset and `--mask_group` masks whole merge groups.

The MedTok baseline uses the element tokens with a frozen input embedding: `--arm medtok --fixed_embedding <file.npy>`,
an array `[vocabulary size, 768]` with the projected MedTok embedding of every element token. It is built with the
official [MedTok](https://github.com/mims-harvard/MedTok) code and is not included.

## 3. Downstream tasks

Labels come from [ACES](https://github.com/justin13601/ACES) with the definitions in [`tasks/`](tasks/) applied to the
minimal MEDS export of `ehrfm.downstream.build_minimal_meds`; save each result as `$MIMIC_ROOT/tasks/<task>.parquet`.

```bash
python -m ehrfm.downstream.build_samples                                 # one row per model input
python -m ehrfm.downstream.tokenize_cache --arm ehr_tau5000 --workers 32
python -m ehrfm.downstream.extract_emb --backbone our --arm ehr_tau5000 \
       --ckpt runs/our_ehr_tau5000_s42/checkpoint-<step> --out runs/our_ehr_tau5000_s42/emb
python -m ehrfm.downstream.probe --run runs/our_ehr_tau5000_s42/emb --lr 1e-2 --epochs 100 --patience 10 --dropout 0
python -m ehrfm.downstream.compare --runs element=<emb_s42>,<emb_s1>,<emb_s2> ehr=<emb_s42>,<emb_s1>,<emb_s2> \
       --ref element --out compare.json
```

Inputs hold the current admission up to the prediction time; the diagnosis codes of that admission are removed.
`compare` reports paired patient-level bootstrap intervals.

## Third-party definitions

`tasks/hcup_ccs_2015_definitions.yaml` is the phenotype definition file of
[mimic3-benchmarks](https://github.com/YerevaNN/mimic3-benchmarks) (Harutyunyan et al., 2019). The CEHR-BERT backbone
follows the [CEHR-BERT](https://github.com/cumc-dbmi/cehrbert) implementation.
