"""Step 2 — patient-level train/test split per site (fixed before anything is trained).

Test patients never enter tokenizer training, pretraining or probe training.

Cross-site identity: person_id is assumed site-local (split.shared_person_ids: false). This step
checks sex and birth month of ids that occur in two sites and stops if overlapping ids look like the same people; then set shared_person_ids: true, which draws the split
once per person_id so a person is test (or train) at every site.
Output: <work>/splits.parquet  person_id, site, split ('train' | 'test')

Usage: python -m kumc_ehr.split --config configs/default.yaml
"""
import os

import numpy as np
import pandas as pd

from .common import base_parser, dump_json, get_logger, load_config, work


def main():
    a = base_parser(__doc__).parse_args()
    cfg = load_config(a.config)
    log = get_logger('split', cfg)
    out = work(cfg, 'splits.parquet')
    if os.path.exists(out):
        raise SystemExit(f'{out} exists — the split is fixed once; delete it explicitly to redraw')
    rows, summary = [], {}
    P = {s: pd.read_parquet(work(cfg, 'events', s, 'persons.parquet')) for s in cfg['sites']}
    shared = bool(cfg['split'].get('shared_person_ids', False))
    ident = {}
    sites = cfg['sites']
    for i, s1 in enumerate(sites):
        for s2 in sites[i + 1:]:
            m = P[s1].merge(P[s2], on='person_id')
            same = float(((m.gender_concept_id_x == m.gender_concept_id_y) & (m.birth_day_x == m.birth_day_y)).mean()) if len(m) else float('nan')
            ident[f'{s1}-{s2}'] = {'shared_ids': int(len(m)), 'same_sex_and_birth': same}
            log.info(f'{s1}-{s2}: {len(m)} ids in both sites, same sex+birth {same:.3f}')
            if not shared and len(m) >= 100 and same > 0.5:
                raise SystemExit(f'{s1}-{s2}: overlapping person_ids look like the same people ({same:.2f}); '
                                 'set split.shared_person_ids: true')
    if shared:
        allid = np.unique(np.concatenate([P[s]['person_id'].to_numpy() for s in sites]))
        rng = np.random.RandomState(cfg['split']['seed'])
        gtest = set(allid[rng.choice(len(allid), int(round(len(allid) * cfg['split']['test_frac'])), replace=False)])
    for site in sites:
        ids = np.sort(P[site]['person_id'].to_numpy())
        if shared:
            test = np.isin(ids, list(gtest))
        else:
            rng = np.random.RandomState(cfg['split']['seed'])
            test = np.zeros(len(ids), bool)
            test[rng.choice(len(ids), int(round(len(ids) * cfg['split']['test_frac'])), replace=False)] = True
        rows.append(pd.DataFrame({'person_id': ids, 'site': site, 'split': np.where(test, 'test', 'train')}))
        summary[site] = {'train': int((~test).sum()), 'test': int(test.sum())}
        log.info(f'{site}: {summary[site]}')
    df = pd.concat(rows, ignore_index=True)
    assert not df.duplicated(['site', 'person_id']).any()
    df.to_parquet(out, index=False)
    dump_json({'seed': cfg['split']['seed'], 'test_frac': cfg['split']['test_frac'], 'sites': summary,
               'shared_person_ids': shared, 'cross_site_id_check': ident},
              work(cfg, 'splits_summary.json'))


if __name__ == '__main__':
    main()
