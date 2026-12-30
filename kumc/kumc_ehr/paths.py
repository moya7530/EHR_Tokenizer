"""Show / check / create the storage roots of a config (run this first on a new server).

  python -m kumc_ehr.paths --config configs/default.yaml            # table: path, exists, writable, free space
  python -m kumc_ehr.paths --config configs/default.yaml --create   # also create the output roots
  python -m kumc_ehr.paths --config configs/default.yaml --get run_root   # print one path (used by scripts/*.sh)

Keys: raw_root (input, read-only), work_root, run_root, result_root, log_root, tmp_root, concept_csv,
and tasks_file. Relative paths in the config are resolved against the config file's directory.
"""
import os
import shutil
import sys

from .common import base_parser, load_config, raw_files, raw_site_dir, root

OUTPUTS = ['work_root', 'run_root', 'result_root', 'log_root']
ROLE = {'raw_root': 'input CSVs (read)', 'work_root': 'intermediate data', 'run_root': 'checkpoints / embeddings / probes',
        'result_root': 'final tables', 'log_root': 'logs / tensorboard', 'tmp_root': 'TMPDIR for scripts',
        'concept_csv': 'concept names (optional)', 'tasks_file': 'task definitions'}


def resolve(cfg, key):
    if key in ('run_root', 'result_root', 'log_root'):
        return root(cfg, key)
    if key == 'tasks_file':
        return cfg.get('tasks_file')
    return cfg['paths'].get(key)


def free_gb(p):
    q = p
    while q and not os.path.exists(q):
        q = os.path.dirname(q)
    try:
        return shutil.disk_usage(q or '/').free / 1e9
    except OSError:
        return float('nan')


def writable(p):
    q = p
    while q and not os.path.exists(q):
        q = os.path.dirname(q)
    return bool(q) and os.access(q, os.W_OK)


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--get', default=None)
    ap.add_argument('--create', action='store_true')
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.get:
        v = resolve(cfg, a.get)
        print(v if v else '')
        return
    if a.create:
        for k in OUTPUTS:
            os.makedirs(resolve(cfg, k), exist_ok=True)
        if cfg['paths'].get('tmp_root'):
            os.makedirs(cfg['paths']['tmp_root'], exist_ok=True)
    print(f"config: {cfg['_config_path']}")
    ok = True
    for k in ['raw_root', 'work_root', 'run_root', 'result_root', 'log_root', 'tmp_root', 'concept_csv', 'tasks_file']:
        p = resolve(cfg, k)
        if not p:
            print(f'  {k:12s} (not set)            {ROLE[k]}')
            continue
        ex = os.path.exists(p)
        wr = writable(p)
        need_w = k in OUTPUTS or k == 'tmp_root'
        flag = ''
        if k in ('raw_root', 'tasks_file') and not ex:
            flag, ok = '  <- MISSING', False
        elif need_w and not wr:
            flag, ok = '  <- NOT WRITABLE', False
        print(f'  {k:12s} {p}\n  {"":12s}   exists={ex} writable={wr} free={free_gb(p):.0f} GB   [{ROLE[k]}]{flag}')
    if os.path.isdir(cfg['paths']['raw_root']):
        tables = ['person', 'visit_occurrence', *cfg['preprocess']['tables']]
        for s in cfg['sites']:
            files = {t: raw_files(cfg, s, t) for t in tables}
            n = sum(len(f) for f in files.values())
            gb = sum(os.path.getsize(p) for f in files.values() for p in f) / 1e9
            miss = [t for t, f in files.items() if not f]
            print(f'  site {s:8s} {raw_site_dir(cfg, s)}: {len(tables) - len(miss)}/{len(tables)} tables, {n} CSV files, {gb:.1f} GB'
                  + (f'  <- missing {miss}' if miss else ''))
            ok &= not miss
    print('OK' if ok else 'PROBLEMS FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
