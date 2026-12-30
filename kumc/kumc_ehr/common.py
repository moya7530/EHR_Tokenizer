"""Shared helpers: config, work-dir layout, domains, logging."""
import argparse
import functools
import json
import logging
import os
import re
import sys
import time

import yaml

# Domain ids used in the model's domain embedding (9 slots, same size as the MIMIC model).
# 0 = special / demographic, 1 = condition (= MIMIC diagnoses slot), 2 = visit.
DOMAIN_ID = {'special': 0, 'condition': 1, 'visit': 2, 'drug': 3, 'measurement': 4,
             'observation': 5, 'procedure': 6, 'device': 7, 'other': 8}
DOMAIN_NAME = {v: k for k, v in DOMAIN_ID.items()}

TABLE_DOMAIN = {
    'condition_occurrence': 'condition', 'drug_exposure': 'drug', 'measurement': 'measurement',
    'procedure_occurrence': 'procedure', 'device_exposure': 'device', 'observation': 'observation',
}

BACKBONES = ('our', 'cehr', 'gpt', 'llama')
DECODERS = ('gpt', 'llama')                              # next-token loss, no CLS, <arm>_dec cache
SPECIAL_TOKENS = ['PAD', 'CLS', 'MASK', 'EOS', 'UNK']      # ids 0..4 (CLS = 1, as in the MIMIC vocab)


PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(PKG_ROOT, 'configs', 'default.yaml')


def _read_resolved(path):
    """Read one YAML file; its relative paths are resolved against ITS directory."""
    with open(path) as f:
        c = yaml.safe_load(f) or {}
    base = os.path.dirname(path)
    for k, v in list((c.get('paths') or {}).items()):
        if isinstance(v, str) and v and not os.path.isabs(v):
            c['paths'][k] = os.path.normpath(os.path.join(base, v))
    tf = c.get('tasks_file')
    if isinstance(tf, str) and tf and not os.path.isabs(tf):
        c['tasks_file'] = os.path.normpath(os.path.join(base, tf))
    return c


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path):
    """A local config only needs the keys it changes (e.g. paths:): it is merged over
    configs/default.yaml, so keys added to default.yaml by a code update get their defaults."""
    path = os.path.abspath(path)
    cfg = _read_resolved(path)
    if path != os.path.abspath(DEFAULT_CONFIG) and not cfg.pop('standalone', False):
        cfg = _merge(_read_resolved(DEFAULT_CONFIG), cfg)
    cfg['_config_path'] = path
    cfg['_code_version'] = code_version()
    return cfg


@functools.lru_cache(maxsize=1)
def code_version():
    """git commit of the package if available, else the package version."""
    import subprocess
    try:
        out = subprocess.run(['git', '-C', PKG_ROOT, 'describe', '--always', '--dirty', '--tags'],
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    vf = os.path.join(PKG_ROOT, 'VERSION')
    if os.path.isfile(vf):
        return open(vf).read().strip()
    from . import __version__
    return __version__


# ── raw CSV layout ─────────────────────────────────────────────────────────
# Two layouts are read without any setting:
#   cut-down export: <raw_root>/ANAM/measurement.csv
#   original CDM   : <raw_root>/kumc_anam/measurement_201001~12.csv, measurement_201101~12.csv, ...
#                    (tables split by period; drug_exposure_201001~201212.csv, condition_occurrence_201001~202407.csv)
# A site folder is <raw_root>/<paths.site_dirs[SITE]> if given, else the first existing of SITE, site, kumc_site.
# A table is <table>.csv plus every <table>_<digits ~ ->.csv in that folder (observation_period.csv is not observation).
def raw_site_dir(cfg, site):
    """Folder of one site: paths.site_dirs[site] if given, else <site> or kumc_<site>, any letter case
    (ANAM, anam, kumc_anam, KUMC_ANAM, ...)."""
    rr = cfg['paths']['raw_root']
    sd = (cfg['paths'].get('site_dirs') or {}).get(site)
    if sd:
        return os.path.join(rr, sd)
    if os.path.isdir(os.path.join(rr, site)):
        return os.path.join(rr, site)
    subdirs = sorted(f for f in os.listdir(rr) if os.path.isdir(os.path.join(rr, f))) if os.path.isdir(rr) else []
    hit = [f for f in subdirs if f.lower() in (site.lower(), f'kumc_{site.lower()}')]
    if len(hit) > 1:
        raise ValueError(f'{rr}: several folders for site {site}: {hit} -> set paths.site_dirs')
    return os.path.join(rr, hit[0] if hit else site)


def raw_files(cfg, site, table):
    """Sorted CSV files of one OMOP table for one site ([] if none): <table>.csv or period files such as
    <table>_201001~202407.csv, <table>_2010_01~12.csv, <table>_2010_-1~12.csv (suffix of digits, _ ~ -)."""
    d = raw_site_dir(cfg, site)
    if not os.path.isdir(d):
        return []
    pat = re.compile(rf'^{re.escape(table)}(_[0-9_~\-]+)?\.csv$', re.I)
    return [os.path.join(d, f) for f in sorted((f for f in os.listdir(d) if pat.match(f)), key=lambda f: (f.lower(), f))]


def read_concepts(path):
    """{concept_id (str): concept_name} from an OMOP CONCEPT file. Athena exports are tab-separated without quoting
    (names may contain quotes) and the KUMC copy has broken lines -> sniff tab/comma, no quoting, skip bad lines."""
    import csv
    import pandas as pd
    with open(path, encoding='utf-8-sig', errors='replace') as f:
        first = f.readline()
    sep = '\t' if '\t' in first else ','
    c = pd.read_csv(path, sep=sep, usecols=['concept_id', 'concept_name'], dtype=str, quoting=csv.QUOTE_NONE,
                    on_bad_lines='skip', encoding='utf-8-sig', encoding_errors='replace')
    return dict(zip(c['concept_id'].str.strip(), c['concept_name']))


# first path component -> storage root (everything else lives under work_root)
ROOT_OF = {'runs': 'run_root', 'analysis': 'result_root', 'compare': 'result_root', 'logs': 'log_root'}


def root(cfg, key):
    """Resolved storage root; run/result/log roots fall back to <work_root>/<name> when not configured."""
    p = cfg['paths'].get(key)
    if p:
        return p
    sub = {'run_root': 'runs', 'result_root': 'results', 'log_root': 'logs'}[key]
    return os.path.join(cfg['paths']['work_root'], sub)


def work(cfg, *parts, mkdir=False):
    """Path of a pipeline output. work(cfg, 'runs', ...) -> run_root, ('analysis'|'compare', ...) -> result_root,
    ('logs', ...) -> log_root, anything else -> work_root."""
    if parts and parts[0] in ROOT_OF:
        base = root(cfg, ROOT_OF[parts[0]])
        parts = parts[1:] if parts[0] in ('runs', 'logs') else parts
        p = os.path.join(base, *parts)
    else:
        p = os.path.join(cfg['paths']['work_root'], *parts)
    if mkdir:
        os.makedirs(p if not os.path.splitext(p)[1] else os.path.dirname(p), exist_ok=True)
    return p


def base_parser(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument('--config', required=True)
    return ap


def get_logger(name, cfg=None):
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s %(name)s %(levelname)s %(message)s')
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    log.addHandler(h)
    if cfg is not None:
        d = work(cfg, 'logs', mkdir=True)
        fh = logging.FileHandler(os.path.join(d, f'{name}_{time.strftime("%Y%m%d_%H%M%S")}.log'))
        fh.setFormatter(fmt)
        log.addHandler(fh)
        log.info(f"code {cfg.get('_code_version')} | config {cfg.get('_config_path')}")
    return log


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if isinstance(obj, dict) and 'code_version' not in obj and not os.path.basename(path).startswith(('vocab', 'merge_rules')):
        obj = dict(obj, code_version=code_version())
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def arm_dir(cfg, arm):
    return work(cfg, 'vocab', arm)


def cache_name(backbone, arm):
    """Downstream cache of an arm: decoders share one cache without CLS."""
    return arm + ('_dec' if backbone in DECODERS else '')


def main_pool(cfg, backbone):
    """pooling of a backbone's main probe (config probe.main_pool; default probe.pool).
    decoders (gpt, llama) use concat = [mean ; last real token], the pooling with the highest validation AUPRC
    (used the last real token alone)."""
    pc = cfg['probe']
    return (pc.get('main_pool') or {}).get(backbone, pc['pool'])


def main_probe(cfg, backbone):
    """main probe dir (external) of a backbone: probe_<main pool>_selected."""
    return f'probe_{main_pool(cfg, backbone)}_selected'


def fewshot_dir(pool):
    """few-shot output dir (external) of a pooling; mean keeps the original name fewshot_lr."""
    return 'fewshot_lr' if pool == 'mean' else f'fewshot_{pool}_lr'
