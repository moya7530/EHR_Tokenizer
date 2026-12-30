"""Synthetic OMOP CSVs in the KUMC export format (UTF-8 BOM, YYYY-MM dates, same headers, part of
measurement rows without visit_occurrence_id) for smoke-testing the whole pipeline offline.

Usage: python tests/make_synthetic.py <out_root> [--patients 400] [--seed 0]
"""
import argparse
import os

import numpy as np

HDR = {
    'person': 'person_id,gender_concept_id,birth_datetime',
    'visit_occurrence': 'visit_occurrence_id,person_id,visit_start_datetime,visit_end_datetime,visit_type_concept_id',
    'condition_occurrence': 'condition_occurrence_id,person_id,condition_concept_id,condition_start_datetime,condition_end_datetime,visit_occurrence_id',
    'drug_exposure': 'drug_exposure_id,person_id,drug_concept_id,drug_exposure_start_datetime,drug_exposure_end_datetime,drug_type_concept_id,quantity,days_supply,route_concept_id,visit_occurrence_id',
    'measurement': 'measurement_id,person_id,measurement_concept_id,measurement_datetime,operator_concept_id,value_as_number,value_as_concept_id,unit_concept_id,range_low,range_high,visit_occurrence_id',
    'procedure_occurrence': 'procedure_occurrence_id,person_id,procedure_concept_id,procedure_datetime,procedure_end_datetime,quantity,visit_occurrence_id',
    'device_exposure': 'device_exposure_id,person_id,device_concept_id,device_exposure_start_datetime,quantity,visit_occurrence_id',
    'observation': 'observation_id,person_id,observation_concept_id,observation_datetime,value_as_number,value_as_string,value_as_concept_id,unit_concept_id,visit_occurrence_id',
}
TARGETS = [320128, 4193704, 432867, 4144111, 201340, 443732, 4036620, 316139]
# made-up code panels (co-occurring sets) per domain -> something for the merge trainers to learn
PANELS = {
    'measurement': [[9000001, 9000002, 9000003, 9000004], [9000005, 9000006, 9000007], [9000008, 9000009, 9000010, 9000011, 9000012]],
    'drug': [[9000013, 9000014, 9000015], [9000016, 9000017], [9000018, 9000019, 9000020]],
    'procedure': [[9000021, 9000022], [9000023, 9000024, 9000025]],
    'device': [[9000026, 9000027], [9000028, 9000029]],
    'observation': [[9000030, 9000031], [9000032, 9000033]],
    'condition': [[9000034, 9000035], [9000036, 9000037]],
}


def ym(m):
    return f'{2021 + m // 12}-{m % 12 + 1:02d}'


def site(out, name, n, base, rng):
    os.makedirs(os.path.join(out, name), exist_ok=True)
    f = {t: open(os.path.join(out, name, f'{t}.csv'), 'w', encoding='utf-8-sig') for t in HDR}
    for t, h in HDR.items():
        f[t].write(h + '\n')
    rid = base * 1000
    vid = base * 100000
    for i in range(n):
        pid = base + i
        g = rng.choice([8507, 8532])
        f['person'].write(f'{pid},{g},{1940 + rng.integers(0, 60)}-{rng.integers(1, 13):02d}\n')
        nv = int(rng.integers(1, 25))
        months = np.sort(rng.integers(0, 60, nv))
        risk = {t: rng.random() < 0.25 for t in TARGETS}
        onset = {t: int(rng.integers(6, 60)) for t in TARGETS}
        for m in months:
            vid += 1
            f['visit_occurrence'].write(f'{vid},{pid},{ym(m)},{ym(m)},32817\n')
            for dom, table in (('measurement', 'measurement'), ('drug', 'drug_exposure'), ('procedure', 'procedure_occurrence'),
                               ('device', 'device_exposure'), ('observation', 'observation'), ('condition', 'condition_occurrence')):
                codes = []
                for pnl in PANELS[dom]:
                    if rng.random() < 0.5:
                        codes += [c for c in pnl if rng.random() < 0.9]
                codes += list(rng.integers(5000000, 5000400, int(rng.integers(0, 3))))
                if dom == 'condition':
                    codes += [t for t in TARGETS if risk[t] and m >= onset[t] and rng.random() < 0.7]
                for c in codes:
                    rid += 1
                    v = '' if (dom == 'measurement' and rng.random() < 0.4) else vid
                    if table == 'measurement':
                        f[table].write(f'{rid},{pid},{c},{ym(m)},,{rng.normal(5, 2):.1f},,8554,1.0,9.0,{v}\n')
                    elif table == 'drug_exposure':
                        f[table].write(f'{rid},{pid},{c},{ym(m)},{ym(m)},38000179,1.0,1,4263689,{v}\n')
                    elif table == 'procedure_occurrence':
                        f[table].write(f'{rid},{pid},{c},{ym(m)},{ym(m)},1,{v}\n')
                    elif table == 'device_exposure':
                        f[table].write(f'{rid},{pid},{c},{ym(m)},1,{v}\n')
                    elif table == 'observation':
                        f[table].write(f'{rid},{pid},{c},{ym(m)},,,,,{v}\n')
                    else:
                        f[table].write(f'{rid},{pid},{c},{ym(m)},{ym(m)},{v}\n')
    for x in f.values():
        x.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--patients', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for k, s in enumerate(['ANAM', 'GURO', 'ANSAN']):
        site(a.out, s, a.patients, 300000000 + k * 10000000, rng)
    print('synthetic CSVs ->', a.out)
