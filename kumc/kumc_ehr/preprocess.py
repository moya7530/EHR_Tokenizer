"""Step 1 — OMOP CDM CSVs -> per-site, patient-sharded event tables.

Input : <raw_root>/<SITE>/{person,visit_occurrence,condition_occurrence,drug_exposure,measurement,
        procedure_occurrence,device_exposure,observation}.csv   (UTF-8, BOM allowed)
        Original-CDM layout is read as well: <raw_root>/kumc_anam/measurement_201001~12.csv ... (one table split
        into several period files; see common.raw_files). Every file of a table is streamed in parallel.
Output: <work>/events/<SITE>/shard_XXX.parquet   one row per event
          person_id int64, day int32 (days since 1970-01-01), sec int32 (seconds of day, -1 = no time),
          visit_id int64 (-1 = none), domain int8 (common.DOMAIN_ID), concept_id int64,
          rec int64 (source order: (file index << 40) + row number; record id with preprocess.source_order: id)
        <work>/events/<SITE>/persons.parquet   person_id, gender_concept_id, birth_day
        <work>/events/<SITE>/visits.parquet    visit_id, person_id, start_day, end_day, visit_concept_id
        <work>/events/preprocess_report.json

Dates: 'YYYY-MM', 'YYYY-MM-DD', 'YYYY-MM-DD HH:MM[:SS]', 'YYYYMMDD', 'YYYYMM' and '/' separators are
accepted; a month-only date is stored as the first day of the month. The report lists the date
resolution found in each table — the merge group and every cutoff are defined on (visit, day), so
with month-only dates a group is effectively one visit (or one month for rows without a visit).

Rows without visit_occurrence_id are attached to the person's visit whose [start, end] covers the
row's date (latest-starting such visit), if preprocess.attach_unlinked; otherwise visit_id = -1.
If visit_occurrence has visit_concept_id (original CDM): visits whose visit_concept_id is empty are removed with
their events, and events whose visit_occurrence_id is not in visit_occurrence are removed
(preprocess.drop_untyped_visits; the original KUMC converter skipped both).

Usage: python -m kumc_ehr.preprocess --config configs/default.yaml [--sites ANSAN]
"""
import glob
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .common import DOMAIN_ID, TABLE_DOMAIN, base_parser, dump_json, get_logger, load_config, raw_files, work

# candidate column names per table (first match wins; *_datetime preferred over *_date)
CONCEPT_COL = {t: f"{TABLE_DOMAIN[t]}_concept_id" for t in TABLE_DOMAIN}
DATE_COLS = {
    'condition_occurrence': ['condition_start_datetime', 'condition_start_date'],
    'drug_exposure': ['drug_exposure_start_datetime', 'drug_exposure_start_date'],
    'measurement': ['measurement_datetime', 'measurement_date'],
    'procedure_occurrence': ['procedure_datetime', 'procedure_date'],
    'device_exposure': ['device_exposure_start_datetime', 'device_exposure_start_date'],
    'observation': ['observation_datetime', 'observation_date'],
}
ID_COL = {t: f"{t}_id" for t in TABLE_DOMAIN}
ID_COL['drug_exposure'] = 'drug_exposure_id'
ID_COL['device_exposure'] = 'device_exposure_id'

EPOCH = np.datetime64('1970-01-01', 'D')


def read_header(path):
    with open(path, encoding='utf-8-sig') as f:
        return [c.strip().strip('"') for c in f.readline().rstrip('\r\n').split(',')]


def pick(header, cands, table, required=True):
    for c in cands:
        if c in header:
            return c
    if required:
        raise KeyError(f'{table}: none of {cands} in header {header}')
    return None


DATE_RE = (r'^(?P<y>\d{4})(?:[-/.](?P<m1>\d{1,2})(?:[-/.](?P<d1>\d{1,2}))?|(?P<m2>\d{2})(?P<d2>\d{2})?)'
           r'(?:[ T](?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?)?')


def parse_dates(s):
    """Series of date strings -> (day int64 [days since 1970], sec int32 [-1 if no time], resolution codes).
    Accepts YYYY-MM, YYYY-M, YYYY-MM-DD, YYYY-M-D, YYYYMM, YYYYMMDD ('/' or '.' separators allowed), each
    optionally followed by ' HH:MM[:SS]' or 'THH:MM[:SS]'. resolution: 0 = missing/unparseable, 1 = month,
    2 = day, 3 = datetime."""
    s = s.fillna('').astype(str).str.strip()
    x = s.str.extract(DATE_RE)
    month = pd.to_numeric(x['m1'].fillna(x['m2']), errors='coerce')
    dstr = x['d1'].fillna(x['d2'])
    has_day = dstr.notna()
    dom = pd.to_numeric(dstr, errors='coerce').fillna(1)
    year = pd.to_numeric(x['y'], errors='coerce')
    dt = pd.to_datetime(pd.DataFrame({'year': year, 'month': month, 'day': dom}), errors='coerce')
    ok = dt.notna().to_numpy()
    day = np.full(len(s), np.iinfo(np.int32).min, dtype=np.int64)
    day[ok] = (dt[ok].to_numpy().astype('datetime64[D]') - EPOCH).astype(np.int64)
    hh, mm = pd.to_numeric(x['H'], errors='coerce'), pd.to_numeric(x['M'], errors='coerce')
    ss = pd.to_numeric(x['S'], errors='coerce').fillna(0)
    has_t = hh.notna() & mm.notna() & ok
    sec = (hh * 3600 + mm * 60 + ss).where(has_t, -1).fillna(-1).to_numpy().astype(np.int32)
    res = np.where(~ok, 0, np.where(has_t, 3, np.where(has_day.to_numpy(), 2, 1)))
    return day, sec, res


def parse_coalesce(df, cols):
    """Row-wise first parseable value over cols (e.g. *_datetime, then *_date)."""
    day, sec, res = parse_dates(df[cols[0]])
    for c in cols[1:]:
        miss = res == 0
        if not miss.any():
            break
        d2, s2, r2 = parse_dates(df.loc[miss, c])
        day[miss], sec[miss], res[miss] = d2, s2, r2
    return day, sec, res


def check_parse(stats, name, log=None):
    """Fail loudly if many non-empty dates could not be parsed."""
    n = stats['rows'] - stats.get('empty_date', 0)
    bad = stats.get('unparsed_date', 0)
    if n and bad / n > 0.2:
        raise ValueError(f'{name}: {bad}/{n} non-empty dates unparseable — check the date format')


def _csv_reader(path, header, cols, types, block_mb=256, newlines=False):
    ro = pacsv.ReadOptions(column_names=header, skip_rows=1, block_size=int(block_mb * (1 << 20)), use_threads=True,
                           encoding='utf8')
    co = pacsv.ConvertOptions(include_columns=cols, column_types=types, strings_can_be_null=True,
                              null_values=['', 'NULL', 'null', 'NA', 'NaN', 'nan'])
    po = pacsv.ParseOptions(newlines_in_values=newlines)
    return pacsv.open_csv(path, read_options=ro, convert_options=co, parse_options=po)


REC_FILE_SHIFT = 40          # rec = (file index << 40) + row number: unique across period files


def pass1_table(site, table, cfg, fidx=0, path=None):
    """Stream one file of an event table, write per-shard parquet parts into <tmp>/<site>/s<shard>/.

    preprocess.newlines_in_values: auto (default) reads with the fast parser and, if the file has quoted values that
    span lines ("CSV parser got out of sync with chunker"), deletes this file's parts and reads it again with
    newlines allowed (slower); true / false force one mode. Errors name the site and file."""
    pp = cfg['preprocess']
    if path is None:
        files = raw_files(cfg, site, table)
        if not files:
            return {'site': site, 'table': table, 'missing_file': True}
        path = files[fidx]
    mode = str(pp.get('newlines_in_values', 'auto')).lower()
    tries = [False, True] if mode == 'auto' else [mode in ('true', '1', 'yes')]
    for nl in tries:
        try:
            st = _pass1_file(site, table, cfg, fidx, path, nl)
            st['newlines_in_values'] = nl
            if nl and mode == 'auto':
                st['newlines_retry'] = 1
            return st
        except pa.ArrowInvalid as e:
            if not nl and len(tries) > 1 and 'out of sync' in str(e):
                tmp = work(cfg, 'events', '_tmp', site)
                for f in glob.glob(os.path.join(tmp, 's*', f'{table}_{fidx:03d}_*.parquet')):
                    os.remove(f)
                continue
            raise RuntimeError(f'{site}/{os.path.basename(path)} (newlines_in_values={nl}): {e}') from e
        except Exception as e:
            raise RuntimeError(f'{site}/{os.path.basename(path)}: {type(e).__name__}: {e}') from e


def _pass1_file(site, table, cfg, fidx, path, newlines):
    pp = cfg['preprocess']
    header = read_header(path)
    ccol = pick(header, [CONCEPT_COL[table]], table)
    dcols = [c for c in DATE_COLS[table] if c in header]
    if not dcols:
        raise KeyError(f'{table}: none of {DATE_COLS[table]} in header {header}')
    vcol = pick(header, ['visit_occurrence_id'], table, required=False)
    # source order inside a merge group = (time of day, rec). rec = position in the source file (file index, row) as the
    # MIMIC raw order; preprocess.source_order: id uses the record id column instead (ids need not be in file order)
    rcol = pick(header, [ID_COL[table]], table, required=False) if pp.get('source_order', 'file') == 'id' else None
    cols = ['person_id', ccol] + dcols + [c for c in (vcol, rcol) if c]
    types = {'person_id': pa.int64(), ccol: pa.int64(), **{c: pa.string() for c in dcols}}
    if vcol:
        types[vcol] = pa.int64()
    if rcol:
        types[rcol] = pa.int64()
    tmp = work(cfg, 'events', '_tmp', site)
    nsh = pp['n_shards']
    drop = set(pp.get('drop_concept_ids') or [])
    limit = int(pp.get('max_rows_per_table') or 0)
    dom = DOMAIN_ID[TABLE_DOMAIN[table]]
    stats = {'site': site, 'table': table, 'files': [os.path.basename(path)], 'date_cols': dcols, 'rows': 0, 'empty_date': 0, 'unparsed_date': 0, 'drop_null': 0, 'drop_concept': 0,
             'drop_date': 0, 'no_visit': 0, 'res': {'missing': 0, 'month': 0, 'day': 0, 'datetime': 0}}
    reader = _csv_reader(path, header, cols, types, block_mb=float(pp.get('csv_block_mb', 256)), newlines=newlines)
    rec_base, part = fidx << REC_FILE_SHIFT, 0
    for batch in reader:
        df = batch.to_pandas()
        if limit and stats['rows'] + len(df) > limit:
            df = df.iloc[:limit - stats['rows']]
        n0 = len(df)
        stats['rows'] += n0
        rec = df[rcol].to_numpy() if rcol else np.arange(rec_base, rec_base + n0)
        rec_base += n0
        day, sec, res = parse_coalesce(df, dcols)
        empty = df[dcols].isna().all(axis=1).to_numpy() | (df[dcols].fillna('').astype(str).apply(lambda c: c.str.strip()) == '').all(axis=1).to_numpy()
        stats['empty_date'] += int(empty.sum())
        stats['unparsed_date'] += int(((res == 0) & ~empty).sum())
        for code, name in enumerate(['missing', 'month', 'day', 'datetime']):
            stats['res'][name] += int((res == code).sum())
        out = pd.DataFrame({
            'person_id': df['person_id'], 'day': day, 'sec': sec,
            'visit_id': df[vcol] if vcol else pd.Series(pd.NA, index=df.index, dtype='Int64'),
            'concept_id': df[ccol], 'rec': rec})
        null = out['person_id'].isna() | out['concept_id'].isna()
        if rcol:
            null |= pd.isna(out['rec'])
        stats['drop_null'] += int(null.sum())
        out = out[~null]
        bad_date = out['day'] == np.iinfo(np.int32).min
        stats['drop_date'] += int(bad_date.sum())
        out = out[~bad_date]
        dc = out['concept_id'].isin(drop)
        stats['drop_concept'] += int(dc.sum())
        out = out[~dc]
        nv = out['visit_id'].isna()
        stats['no_visit'] += int(nv.sum())
        out = out.assign(visit_id=out['visit_id'].fillna(-1)).astype(
            {'person_id': 'int64', 'day': 'int32', 'sec': 'int32', 'visit_id': 'int64', 'concept_id': 'int64', 'rec': 'int64'})
        out['domain'] = np.int8(dom)
        sh = (out['person_id'].to_numpy() % nsh)
        for s, g in out.groupby(sh, sort=False):
            d = os.path.join(tmp, f's{int(s):03d}')
            os.makedirs(d, exist_ok=True)
            g.to_parquet(os.path.join(d, f'{table}_{fidx:03d}_{part:05d}.parquet'), index=False)
        part += 1
        if limit and stats['rows'] >= limit:
            break
    check_parse(stats, f'{site}/{os.path.basename(path)}')
    return stats


def read_chunks(site, table, cfg, wanted, chunksize=None):
    """(chunk DataFrame of str columns, header) over every file of a small table (person, visit_occurrence)."""
    files = raw_files(cfg, site, table)
    if not files:
        raise FileNotFoundError(f'{site}: no {table}.csv (or {table}_<period>.csv) under {cfg["paths"]["raw_root"]}')
    limit = int(cfg['preprocess'].get('max_rows_per_table') or 0) if table == 'visit_occurrence' else 0
    chunksize = chunksize or cfg['preprocess'].get('chunksize', 2_000_000)
    n = 0
    for path in files:
        header = read_header(path)
        cols = [c for c in wanted if c in header]
        for df in pd.read_csv(path, encoding='utf-8-sig', usecols=cols, dtype=str, names=header, header=0,
                              chunksize=chunksize):
            if limit:
                df = df.iloc[:max(limit - n, 0)]
            n += len(df)
            yield df, header
            if limit and n >= limit:
                return


def read_small(site, table, cfg, wanted):
    parts = list(read_chunks(site, table, cfg, wanted))
    return pd.concat([d for d, _ in parts], ignore_index=True), parts[0][1]


def persons_visits(site, cfg):
    out = work(cfg, 'events', site, mkdir=True)
    p, _ = read_small(site, 'person', cfg, ['person_id', 'gender_concept_id', 'birth_datetime',
                                           'year_of_birth', 'month_of_birth', 'day_of_birth'])
    # row-wise: birth_datetime, else year_of_birth[-month_of_birth[-day_of_birth]], else 1900-01-01
    if 'year_of_birth' in p.columns:
        ymd = p['year_of_birth'].fillna('').astype(str).str.split('.').str[0]
        for c in ('month_of_birth', 'day_of_birth'):
            if c in p.columns:
                part = p[c].fillna('').astype(str).str.split('.').str[0]
                ymd = ymd.where(part == '', ymd + '-' + part.str.zfill(2))
        p['_ymd'] = ymd
    cols = [c for c in ('birth_datetime', '_ymd') if c in p.columns]
    bday = parse_coalesce(p, cols)[0] if cols else np.full(len(p), np.iinfo(np.int32).min, np.int64)
    persons = pd.DataFrame({'person_id': pd.to_numeric(p['person_id'], errors='coerce'),
                            'gender_concept_id': pd.to_numeric(p['gender_concept_id'], errors='coerce'),
                            'birth_day': bday})
    nb = int((persons['birth_day'] == np.iinfo(np.int32).min).sum())
    persons.loc[persons['birth_day'] == np.iinfo(np.int32).min, 'birth_day'] = int((np.datetime64('1900-01-01', 'D') - EPOCH).astype(np.int64))
    persons = persons.dropna(subset=['person_id']).drop_duplicates('person_id')
    persons = persons.astype({'person_id': 'int64', 'birth_day': 'int32'})
    persons['gender_concept_id'] = persons['gender_concept_id'].where(
        persons['gender_concept_id'].isin([8507, 8532]), 0).astype('int64')      # 0 = unknown
    persons.to_parquet(os.path.join(out, 'persons.parquet'), index=False)

    # visits: parsed chunk by chunk (the original CDM has tens of millions of visits per site)
    parts, sres_all, nbad, header = [], [], 0, None
    for v, header in read_chunks(site, 'visit_occurrence', cfg, ['visit_occurrence_id', 'person_id', 'visit_concept_id',
                                                                 'visit_start_datetime', 'visit_start_date',
                                                                 'visit_end_datetime', 'visit_end_date']):
        sc = [c for c in ('visit_start_datetime', 'visit_start_date') if c in v.columns]
        ec = [c for c in ('visit_end_datetime', 'visit_end_date') if c in v.columns]
        if not sc:
            raise KeyError(f'visit_occurrence: no visit_start_datetime / visit_start_date in {header}')
        sd, _, sres = parse_coalesce(v, sc)
        ed = parse_coalesce(v, ec)[0] if ec else sd.copy()
        bad_end = ed == np.iinfo(np.int32).min
        ed[bad_end] = sd[bad_end]
        vc = pd.DataFrame({'visit_id': pd.to_numeric(v['visit_occurrence_id'], errors='coerce'),
                           'person_id': pd.to_numeric(v['person_id'], errors='coerce'),
                           'start_day': sd, 'end_day': np.maximum(ed, sd),
                           'visit_concept_id': (pd.to_numeric(v['visit_concept_id'], errors='coerce')
                                                if 'visit_concept_id' in v.columns else np.nan)})
        nbad += int((vc['start_day'] == np.iinfo(np.int32).min).sum() + vc['visit_id'].isna().sum())
        vc = vc[(vc['start_day'] != np.iinfo(np.int32).min) & vc['visit_id'].notna() & vc['person_id'].notna()]
        parts.append(vc.astype({'visit_id': 'int64', 'person_id': 'int64', 'start_day': 'int32', 'end_day': 'int32'}))
        sres_all.append(sres)
    sres = np.concatenate(sres_all)
    visits = pd.concat(parts, ignore_index=True).drop_duplicates('visit_id')
    has_type = 'visit_concept_id' in header
    # visits without visit_concept_id are treated as errors and removed with their events (the original KUMC
    # converter skipped them); only when visit_occurrence has the column at all (a cut-down export may not)
    untyped = visits['visit_concept_id'].isna() & has_type & bool(cfg['preprocess'].get('drop_untyped_visits', True))
    pd.DataFrame({'visit_id': visits.loc[untyped, 'visit_id'].to_numpy(np.int64)}).to_parquet(
        os.path.join(out, 'dropped_visits.parquet'), index=False)
    visits = visits[~untyped].copy()
    visits['visit_concept_id'] = visits['visit_concept_id'].fillna(0).astype('int64')
    visits.to_parquet(os.path.join(out, 'visits.parquet'), index=False)
    res = {n: int((sres == c).sum()) for c, n in enumerate(['missing', 'month', 'day', 'datetime'])}
    return {'site': site, 'persons': len(persons), 'persons_bad_birth': nb, 'visits': len(visits),
            'visits_dropped': nbad, 'visits_dropped_no_visit_concept_id': int(untyped.sum()),
            'visits_visit_concept_id_0': int((visits['visit_concept_id'] == 0).sum()) if has_type else None,
            'visit_start_resolution': res, 'has_visit_concept_id': bool((visits['visit_concept_id'] > 0).any())}


def attach(ev, visits):
    """visit_id = -1 rows -> a visit of the person with start_day <= day <= end_day: the latest-starting
    covering visit if the latest-starting visit covers the day, else the visit with the largest end among
    visits started on/before the day (covers the day whenever any visit does, e.g. a long admission with
    an outpatient visit inside it)."""
    un = ev['visit_id'].to_numpy() == -1
    if not un.any() or visits.empty:
        return ev, 0
    u = ev.loc[un, ['person_id', 'day']].reset_index().sort_values('day', kind='stable')
    vv = visits[['person_id', 'start_day', 'end_day', 'visit_id']].sort_values(['person_id', 'start_day', 'visit_id']).copy()
    cm = vv.groupby('person_id')['end_day'].cummax()
    is_max = vv['end_day'].to_numpy() == cm.to_numpy()
    vv['far_end'] = cm.to_numpy()
    vv['far_id'] = vv['visit_id'].where(is_max).groupby(vv['person_id']).ffill().to_numpy()
    vv = vv.sort_values(['start_day', 'visit_id'])
    m = pd.merge_asof(u, vv, left_on='day', right_on='start_day', by='person_id', direction='backward')
    last_ok = m['visit_id'].notna() & (m['end_day'] >= m['day'])
    far_ok = ~last_ok & m['far_id'].notna() & (m['far_end'] >= m['day'])
    vid = np.where(last_ok, m['visit_id'], np.where(far_ok, m['far_id'], np.nan))
    ok = ~np.isnan(vid)
    ev.loc[m.loc[ok, 'index'].to_numpy(), 'visit_id'] = vid[ok].astype('int64')
    return ev, int(ok.sum())


def has_type_col(cfg, site):
    """visit_occurrence of this site has a visit_concept_id column."""
    f = raw_files(cfg, site, 'visit_occurrence')
    return bool(f) and 'visit_concept_id' in read_header(f[0])


def pass2_shard(site, shard, cfg):
    tmp = work(cfg, 'events', '_tmp', site, f's{shard:03d}')
    parts = sorted(glob.glob(os.path.join(tmp, '*.parquet')))
    out_dir = work(cfg, 'events', site)
    persons = pd.read_parquet(os.path.join(out_dir, 'persons.parquet'))
    persons = persons[persons['person_id'] % cfg['preprocess']['n_shards'] == shard]
    visits = pd.read_parquet(os.path.join(out_dir, 'visits.parquet'))
    visits = visits[visits['person_id'].isin(persons['person_id'])]
    ev = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame(
        {'person_id': pd.Series(dtype='int64'), 'day': pd.Series(dtype='int32'), 'sec': pd.Series(dtype='int32'),
         'visit_id': pd.Series(dtype='int64'), 'concept_id': pd.Series(dtype='int64'),
         'rec': pd.Series(dtype='int64'), 'domain': pd.Series(dtype='int8')})
    n_in = len(ev)
    ev = ev[ev['person_id'].isin(persons['person_id'])]
    n_noperson = n_in - len(ev)
    # events of removed visits (no visit_concept_id) are removed too
    dpath = os.path.join(out_dir, 'dropped_visits.parquet')
    dropped = pd.read_parquet(dpath)['visit_id'].to_numpy() if os.path.isfile(dpath) else np.zeros(0, np.int64)
    gone = np.isin(ev['visit_id'].to_numpy(), dropped)
    n_untyped = int(gone.sum())
    ev = ev[~gone].reset_index(drop=True)
    # visit ids that do not exist in visit_occurrence (or belong to another person): with visit_concept_id in
    # the data they have no visit type -> removed like untyped visits (original converter); without it
    # (cut-down export) they are treated as missing and attached below
    known = pd.Series(visits['person_id'].to_numpy(), index=visits['visit_id'].to_numpy())
    vp = known.reindex(ev['visit_id'].to_numpy()).to_numpy()
    bad = (ev['visit_id'].to_numpy() != -1) & (pd.isna(vp) | (vp != ev['person_id'].to_numpy()))
    n_badvisit = int(bad.sum())
    typed = bool(cfg['preprocess'].get('drop_untyped_visits', True)) and has_type_col(cfg, site)
    if typed:
        ev = ev[~bad].reset_index(drop=True)
    else:
        ev.loc[bad, 'visit_id'] = -1
    n_att = 0
    if cfg['preprocess'].get('attach_unlinked', True):
        ev, n_att = attach(ev, visits)
    # visit-type tokens (only if visit_occurrence carries visit_concept_id): one event at the visit start
    if (visits['visit_concept_id'] > 0).any():
        vt = visits[visits['visit_concept_id'] > 0]
        ev = pd.concat([ev, pd.DataFrame({
            'person_id': vt['person_id'].to_numpy(), 'day': vt['start_day'].to_numpy(), 'sec': np.int32(-1),
            'visit_id': vt['visit_id'].to_numpy(), 'concept_id': vt['visit_concept_id'].to_numpy(),
            'rec': vt['visit_id'].to_numpy(), 'domain': np.int8(DOMAIN_ID['visit'])})], ignore_index=True)
    ev = ev.astype({'person_id': 'int64', 'day': 'int32', 'sec': 'int32', 'visit_id': 'int64',
                    'concept_id': 'int64', 'rec': 'int64', 'domain': 'int8'})
    ev = ev.sort_values(['person_id', 'day', 'visit_id', 'domain', 'sec', 'rec'], kind='stable')
    pq.write_table(pa.Table.from_pandas(ev, preserve_index=False),
                   os.path.join(out_dir, f'shard_{shard:03d}.parquet'), compression='zstd')
    return {'site': site, 'shard': shard, 'events': len(ev), 'dropped_no_person': n_noperson,
            'dropped_untyped_visit': n_untyped, 'visit_id_unknown': n_badvisit,
            'visit_id_unknown_dropped': n_badvisit if typed else 0, 'attached': n_att,
            'unlinked_after': int((ev['visit_id'] == -1).sum())}


def merge_stats(acc, st):
    """Sum the pass-1 stats of several period files of one table."""
    if acc is None:
        return st
    out = dict(acc)
    out['files'] = sorted(acc['files'] + st['files'])
    out['date_cols'] = sorted(set(acc['date_cols']) | set(st['date_cols']))
    for k, v in st.items():
        if k in ('site', 'table', 'files', 'date_cols', 'newlines_in_values'):
            continue
        out[k] = {r: acc[k][r] + v[r] for r in v} if isinstance(v, dict) else acc.get(k, 0) + v
    return out


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--sites', nargs='*', default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    log = get_logger('preprocess', cfg)
    pp = cfg['preprocess']
    sites = a.sites or cfg['sites']
    t0 = time.time()
    report = {'config': cfg['_config_path'], 'sites': {}}
    for site in sites:
        shutil.rmtree(work(cfg, 'events', '_tmp', site), ignore_errors=True)
        report['sites'][site] = {'person_visit': persons_visits(site, cfg), 'tables': {}, 'shards': []}
        log.info(f"{site}: {report['sites'][site]['person_visit']}")
    with ProcessPoolExecutor(pp['workers']) as ex:
        futs = {}
        for s in sites:
            for t in pp['tables']:
                files = raw_files(cfg, s, t)
                if not files:
                    report['sites'][s]['tables'][t] = {'site': s, 'table': t, 'missing_file': True}
                    log.warning(f'{s}: no file for {t}')
                for i, fp in enumerate(files):
                    futs[ex.submit(pass1_table, s, t, cfg, i, fp)] = (s, t)
        for f in as_completed(futs):
            st = f.result()
            tabs = report['sites'][st['site']]['tables']
            tabs[st['table']] = merge_stats(tabs.get(st['table']), st)
            log.info(f"pass1 {st}  ({(time.time()-t0)/60:.1f} min)")
            if st.get('newlines_retry'):
                log.warning(f"{st['site']}/{st['files'][0]}: quoted values span lines -> read again with newlines_in_values")
    with ProcessPoolExecutor(pp['workers']) as ex:
        futs = [ex.submit(pass2_shard, s, k, cfg) for s in sites for k in range(pp['n_shards'])]
        for f in as_completed(futs):
            st = f.result()
            report['sites'][st['site']]['shards'].append(st)
    for site in sites:
        sh = report['sites'][site]['shards']
        tot = {k: sum(x[k] for x in sh) for k in ('events', 'dropped_no_person', 'dropped_untyped_visit', 'visit_id_unknown',
                                                  'visit_id_unknown_dropped', 'attached', 'unlinked_after')}
        report['sites'][site]['shard_totals'] = tot
        del report['sites'][site]['shards']
        log.info(f'{site} pass2 totals {tot}')
        shutil.rmtree(work(cfg, 'events', '_tmp', site), ignore_errors=True)
    report['minutes'] = round((time.time() - t0) / 60, 1)
    path = work(cfg, 'events', 'preprocess_report.json')
    old = {}
    if os.path.isfile(path):
        import json
        old = json.load(open(path)).get('sites', {})
    old.update(report['sites'])
    report['sites'] = old
    dump_json(report, path)
    log.info(f'done in {report["minutes"]} min -> {path}')


if __name__ == '__main__':
    main()
