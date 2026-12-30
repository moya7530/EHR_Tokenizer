"""Rewrite synthetic export-format CSVs (tests/make_synthetic.py) into the original KUMC CDM layout, to test
that the pipeline reads it: KUMC_<SITE>/ folders, tables split into period files (measurement_202101~12.csv,
drug_exposure_202101~202212.csv), day-resolution *_date columns
(measurement also has a measurement_datetime with time), visit_concept_id, year/month/day_of_birth, death.csv.
measurement keeps no measurement_id (record order then comes from file index + row number). A few visits
have an empty visit_concept_id and a few event rows point at a visit id missing from visit_occurrence.

Usage: python tests/to_original_layout.py <export_root> <out_root>
"""
import os
import sys
import zlib

import pandas as pd

SITES = ['ANAM', 'GURO', 'ANSAN']
EVENT_DATE = {'condition_occurrence': ('condition_start_datetime', 'condition_start_date'),
              'drug_exposure': ('drug_exposure_start_datetime', 'drug_exposure_start_date'),
              'measurement': ('measurement_datetime', 'measurement_date'),
              'procedure_occurrence': ('procedure_datetime', 'procedure_date'),
              'device_exposure': ('device_exposure_start_datetime', 'device_exposure_start_date'),
              'observation': ('observation_datetime', 'observation_date')}
END_DATE = {'condition_occurrence': ('condition_end_datetime', 'condition_end_date'),
            'drug_exposure': ('drug_exposure_end_datetime', 'drug_exposure_end_date'),
            'procedure_occurrence': ('procedure_end_datetime', None)}


def day_of(key):
    return 1 + zlib.crc32(str(key).encode()) % 28


def main():
    src, dst = sys.argv[1], sys.argv[2]
    for site in SITES:
        i = os.path.join(src, site)
        o = os.path.join(dst, f'KUMC_{site}')
        os.makedirs(o, exist_ok=True)
        rd = lambda t: pd.read_csv(os.path.join(i, f'{t}.csv'), encoding='utf-8-sig', dtype=str)  # noqa: E731
        p = rd('person')
        p['year_of_birth'] = p['birth_datetime'].str[:4]
        p['month_of_birth'] = p['birth_datetime'].str[5:7].str.lstrip('0')
        p['birth_datetime'] = p['birth_datetime'] + '-' + p['person_id'].map(lambda x: f'{day_of(x):02d}') + ' 00:00:00'
        p['location_id'] = ''
        p.to_csv(os.path.join(o, 'person.csv'), index=False)
        pd.DataFrame({'person_id': p['person_id'].iloc[:3], 'death_date': '2025-06-15'}).to_csv(
            os.path.join(o, 'death.csv'), index=False)

        v = rd('visit_occurrence')
        vday = {vid: f'{m}-{day_of(vid):02d}' for vid, m in zip(v['visit_occurrence_id'], v['visit_start_datetime'])}
        v['visit_start_date'] = v['visit_occurrence_id'].map(vday)
        v['visit_end_date'] = v['visit_start_date']
        v['visit_concept_id'] = v['visit_occurrence_id'].map(lambda x: '9201' if day_of(x) % 5 == 0 else '9202')
        # a few visits without visit_concept_id (removed with their events by preprocess.drop_untyped_visits)
        v.loc[v['visit_occurrence_id'].map(lambda x: zlib.crc32(('u' + x).encode()) % 33 == 0), 'visit_concept_id'] = ''
        v[['visit_occurrence_id', 'person_id', 'visit_concept_id', 'visit_start_date', 'visit_end_date',
           'visit_type_concept_id']].to_csv(os.path.join(o, 'visit_occurrence.csv'), index=False)

        for t, (dt, d) in EVENT_DATE.items():
            e = rd(t)
            vis = e['visit_occurrence_id'].fillna('')
            month = e[dt]
            day = [vday.get(x) if x else f'{m}-{day_of(pid + m):02d}' for x, m, pid in zip(vis, month, e['person_id'])]
            e[d] = day
            # a few rows point at a visit id that is not in visit_occurrence (removed as well)
            orphan = (vis != '') & pd.Series([zlib.crc32(f'{t}{k}'.encode()) % 100 == 0 for k in range(len(e))],
                                             index=e.index)
            e.loc[orphan, 'visit_occurrence_id'] = '999' + e.loc[orphan, 'visit_occurrence_id']
            if t == 'measurement':
                e[dt] = [f'{x} {h:02d}:{mi:02d}:00' for x, h, mi in
                         zip(day, (zlib.crc32(r.encode()) % 24 for r in e['measurement_id']),
                             (zlib.crc32(r.encode()) % 60 for r in e['measurement_id']))]
                e = e.drop(columns=['measurement_id'])
            else:
                e = e.drop(columns=[dt])
            if t in END_DATE:
                a, b = END_DATE[t]
                if b:
                    e[b] = e[d]
                e = e.drop(columns=[a])
            year = e[d].str[:4].astype(int)
            if t == 'measurement':                       # one file per year, as measurement_201001~12.csv
                groups = {f'{y}01~12': year == y for y in sorted(year.unique())}
            elif t == 'drug_exposure':                   # two-to-three-year files, as drug_exposure_201001~201212.csv
                groups = {'202101~202212': year <= 2022, '202301~202512': year >= 2023}
            else:
                groups = {'202101~202512': year > 0}
            for tag, m in groups.items():
                e[m].to_csv(os.path.join(o, f'{t}_{tag}.csv'), index=False)
        print(f'{site} -> {o}: {sorted(os.listdir(o))}')


if __name__ == '__main__':
    main()
