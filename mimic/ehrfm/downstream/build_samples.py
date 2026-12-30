"""Downstream sample table from the ACES task outputs.

One row per model input. Mortality and length of stay use the first 48 h of the admission ('48h'),
readmission uses the admission up to discharge ('disch'), and the 24-h mortality task uses the first 24 h.

Diagnosis (25 acute-care phenotypes, HCUP CCS, Harutyunyan et al. 2019): one label set per admission from its own
diagnoses_icd rows, input up to discharge with the diagnosis rows of the current admission removed. Cohort = every
admission with a diagnosis code and dischtime > admittime, in-hospital deaths included.
  ICD-9  codes -> phenotype via tasks/hcup_ccs_2015_definitions.yaml
  ICD-10 codes -> AHRQ single-level CCS for ICD-10-CM (ccs_dx_icd10cm_2019_1.csv, from the HCUP website), same ids

Inputs under $MIMIC_ROOT: tasks/<task>.parquet (ACES outputs), tasks/ccs_dx_icd10cm_2019_1.csv,
mimiciv/hosp/{admissions,diagnoses_icd}.csv.gz. Output tasks/samples.parquet:
  sample, subject_id, hadm_id, input, admittime, pred_time, prev_dischtime, split ('train' | 'test'),
  mortality, los, readmission, mortality_24h, readmission_30d, ph_<ccs id> x 25   (1/0, NaN = not in the task)

Usage: python -m ehrfm.downstream.build_samples
"""
import os

import numpy as np
import pandas as pd
import yaml

from ..paths import PKG, data, test_subjects

TASK_DIR = data('tasks')
ADM = data('mimiciv', 'hosp', 'admissions.csv.gz')
DX = data('mimiciv', 'hosp', 'diagnoses_icd.csv.gz')
PKL_DIR = data('patients_id')
OUT = f'{TASK_DIR}/samples.parquet'
PHENO_YAML = os.path.join(PKG, 'tasks', 'hcup_ccs_2015_definitions.yaml')
CCS10 = f'{TASK_DIR}/ccs_dx_icd10cm_2019_1.csv'
LABELS = ['mortality', 'los', 'readmission', 'mortality_24h', 'readmission_30d']


def phenotype_labels(hadm_ids):
    """[len(hadm_ids), 25] 0/1 frame (columns ph_<ccs id>); NaN rows for admissions without codes."""
    y = yaml.safe_load(open(PHENO_YAML))
    ph = {e['id']: (name, set(e['codes'])) for name, e in y.items() if e.get('use_in_benchmark')}
    assert len(ph) == 25
    m10 = pd.read_csv(CCS10, dtype=str)
    m10.columns = [c.strip("'") for c in m10.columns]
    m10 = m10.apply(lambda c: c.str.strip("' "))
    map10 = dict(zip(m10['ICD-10-CM CODE'], m10['CCS CATEGORY'].astype(int)))
    dx = pd.read_csv(DX, dtype={'icd_code': str}, usecols=['hadm_id', 'icd_code', 'icd_version'])
    dx['icd_code'] = dx['icd_code'].str.strip()
    dx = dx[dx.hadm_id.isin(set(hadm_ids))]
    map9 = {c: i for i, (_, codes) in ph.items() for c in codes}
    assert len(map9) == sum(len(c) for _, c in ph.values()), 'ICD-9 phenotype code sets overlap'
    # codes introduced after FY2019 (e.g. I4820 atrial fibrillation, Oct 2019) are not in the 2019
    # map: take the CCS category of their longest parent prefix if that prefix maps uniquely
    by_prefix = {}
    for code, cat in map10.items():
        for k in range(3, len(code)):
            by_prefix.setdefault(code[:k], set()).add(cat)
    codes10 = set(dx.loc[dx.icd_version == 10, 'icd_code'])
    n_fb = 0
    for code in codes10 - set(map10):
        for k in range(len(code) - 1, 2, -1):
            cats = by_prefix.get(code[:k])
            if cats is not None:
                if len(cats) == 1:
                    map10[code] = next(iter(cats))
                    n_fb += 1
                break
    dx['ccs'] = np.where(dx.icd_version == 9, dx.icd_code.map(map9), dx.icd_code.map(map10))
    d10 = dx[dx.icd_version == 10]
    print(f'  ICD-10: {n_fb} post-2019 codes mapped via parent prefix; rows still unmapped: '
          f'{d10.ccs.isna().mean():.5f}')
    pos = dx[dx.ccs.isin(list(ph))].drop_duplicates(['hadm_id', 'ccs'])
    lab = pd.DataFrame(0.0, index=pd.Index(sorted(set(hadm_ids)), name='hadm_id'),
                       columns=[f'ph_{i}' for i in sorted(ph)])
    for i, g in pos.groupby('ccs'):
        lab.loc[g.hadm_id.to_numpy(), f'ph_{int(i)}'] = 1.0
    lab.loc[~lab.index.isin(set(dx.hadm_id))] = np.nan               # no code at all -> unlabelled
    ver = dx.groupby('hadm_id').icd_version.max()
    return lab, ver, {f'ph_{i}': n for i, (n, _) in ph.items()}


def aces(name):
    d = pd.read_parquet(f'{TASK_DIR}/{name}.parquet')[['subject_id', 'prediction_time', 'boolean_value']]
    return d.rename(columns={'prediction_time': 'pred_time', 'boolean_value': 'y'})


def main():
    adm = pd.read_csv(ADM, usecols=['subject_id', 'hadm_id', 'admittime', 'dischtime', 'hospital_expire_flag'],
                      parse_dates=['admittime', 'dischtime'])
    for c in ('admittime', 'dischtime'):
        adm[c] = adm[c].astype('datetime64[us]')

    mort, los, readm = aces('mortality_48h'), aces('los_7d'), aces('readmission_14d')
    los['y'] = ~los['y']                       # ACES label = ended within 7 d; task = LOS > 7 d

    # 48 h input: union of the mortality and LOS cohorts, admittime = pred_time - 48 h
    h48 = (mort.rename(columns={'y': 'mortality'})
               .merge(los.rename(columns={'y': 'los'}), on=['subject_id', 'pred_time'], how='outer'))
    h48['admittime'] = h48['pred_time'] - pd.Timedelta(hours=48)
    akey = adm[['subject_id', 'admittime', 'hadm_id']].drop_duplicates(['subject_id', 'admittime'])
    h48 = h48.merge(akey, on=['subject_id', 'admittime'], how='left')
    assert h48['hadm_id'].notna().all(), 'some 48h samples do not match an admission'
    h48['input'] = '48h'

    # discharge input: pred_time = dischtime -> admittime from the admissions table
    r = readm.rename(columns={'y': 'readmission'}).merge(
        adm[['subject_id', 'admittime', 'dischtime', 'hadm_id']].rename(columns={'dischtime': 'pred_time'}),
        on=['subject_id', 'pred_time'], how='left')
    assert r['admittime'].notna().all(), 'some readmission samples do not match an admission'
    r = r.sort_values('admittime').drop_duplicates(['subject_id', 'pred_time'], keep='last')
    r30 = aces('readmission_30d').rename(columns={'y': 'readmission_30d'})
    r = r.merge(r30, on=['subject_id', 'pred_time'], how='left')
    assert r['readmission_30d'].notna().all(), 'readmission_30d cohort differs from readmission_14d'
    r['input'] = 'disch'

    # phenotype cohort: admissions not already a 'disch' sample get their own 'disch' row
    extra = adm[(adm.dischtime > adm.admittime) & ~adm.hadm_id.isin(set(r.hadm_id))]
    extra = extra.rename(columns={'dischtime': 'pred_time'})[['subject_id', 'hadm_id', 'admittime', 'pred_time']]
    extra = extra[~extra.set_index(['subject_id', 'pred_time']).index.isin(r.set_index(['subject_id', 'pred_time']).index)]
    print(f'phenotype cohort: {len(extra)} admissions added as disch rows '
          f'({adm.set_index("hadm_id").loc[extra.hadm_id, "hospital_expire_flag"].mean():.2f} in-hospital deaths)')
    extra['input'] = 'disch'
    r = pd.concat([r, extra], ignore_index=True)

    # 24 h input (ACES inhospital_mortality.yaml as published): same cohort, earlier cutoff
    h24 = aces('mortality_24h').rename(columns={'y': 'mortality_24h'})
    h24['admittime'] = h24['pred_time'] - pd.Timedelta(hours=24)
    h24 = h24.merge(akey, on=['subject_id', 'admittime'], how='left')
    assert h24['hadm_id'].notna().all(), 'some 24h samples do not match an admission'
    h24['input'] = '24h'

    s = pd.concat([h48, r, h24], ignore_index=True)
    s['hadm_id'] = s['hadm_id'].astype(np.int64)
    for c in LABELS:
        s[c] = s[c].map({True: 1.0, False: 0.0}) if c in s else np.nan

    lab, ver, names = phenotype_labels(s.loc[s.input == 'disch', 'hadm_id'].unique())
    PH = list(lab.columns)
    s = s.join(lab, on='hadm_id')
    s.loc[s.input != 'disch', PH] = np.nan
    s = s[s[LABELS + PH].notna().any(axis=1)]                     # added rows without any code

    test = {int(x) for x in test_subjects()}
    s['split'] = np.where(s['subject_id'].isin(test), 'test', 'train')
    have = {int(f[:-4]) for f in os.listdir(PKL_DIR) if f[:-4].isdigit()}
    miss = ~s['subject_id'].isin(have)
    if miss.any():
        print(f'dropping {miss.sum()} samples without a patient file')
        s = s[~miss]

    # discharge time of the latest earlier admission (NaT if none): diagnoses_icd rows are kept
    # only if they fall within 24 h after it (see tokenize_cache.py)
    a = adm[['subject_id', 'admittime', 'dischtime']].sort_values('admittime')
    s['admittime'] = s['admittime'].astype('datetime64[us]')
    s = s.sort_values('admittime')
    s = pd.merge_asof(s, a.rename(columns={'admittime': 'prev_admit', 'dischtime': 'prev_dischtime'}),
                      left_on='admittime', right_on='prev_admit', by='subject_id',
                      allow_exact_matches=False, direction='backward').drop(columns='prev_admit')

    s = s.sort_values(['subject_id', 'input', 'pred_time']).reset_index(drop=True)
    s.insert(0, 'sample', np.arange(len(s)))
    s = s[['sample', 'subject_id', 'hadm_id', 'input', 'admittime', 'pred_time', 'prev_dischtime', 'split']
          + LABELS + PH]
    s.to_parquet(OUT, index=False)

    print(f'samples={len(s)}  patients={s.subject_id.nunique()}  -> {OUT}')
    for t in LABELS:
        x = s[s[t].notna()]
        for sp in ('train', 'test'):
            y = x[x.split == sp][t]
            print(f'  {t:12s} {sp:5s} n={len(y):7d} pos={int(y.sum()):6d} ({y.mean():.3f})')
    x = s[s[PH[0]].notna()].copy()
    x['icd'] = x.hadm_id.map(ver)
    print(f'  phenotype    train n={(x.split == "train").sum()} test n={(x.split == "test").sum()}  '
          f'(unlabelled disch rows: {s.loc[s.input == "disch", PH[0]].isna().sum()})')
    print(f'  {"prevalence":52s}  all   ICD-9  ICD-10')
    for c in PH:
        print(f'  {names[c][:52]:52s} {x[c].mean():.3f}  {x[x.icd == 9][c].mean():.3f}  {x[x.icd == 10][c].mean():.3f}')


if __name__ == '__main__':
    main()
