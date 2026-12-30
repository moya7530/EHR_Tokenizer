"""Environment check: packages, GPUs; no network access needed.

Usage: python -m kumc_ehr.check_env [--config configs/default.yaml]
With --config it also checks the raw CSV layout (<raw_root>/<SITE>/<table>.csv or the original kumc_<site>/<table>_<period>.csv files, and headers).
"""
import argparse
import importlib
import os
import sys

REQ = ['torch', 'transformers', 'accelerate', 'numpy', 'pandas', 'pyarrow', 'sklearn', 'yaml', 'tensorboard']
TABLES = ['person', 'visit_occurrence', 'condition_occurrence', 'drug_exposure', 'measurement',
          'procedure_occurrence', 'device_exposure', 'observation']


def main():
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    a = ap.parse_args()
    ok = True
    print(f'python {sys.version.split()[0]}')
    for m in REQ:
        try:
            print(f'  {m:12s} {importlib.import_module(m).__version__}')
        except Exception as e:
            ok = False
            print(f'  {m:12s} MISSING ({e})')
    import torch
    print(f'cuda available: {torch.cuda.is_available()}, devices: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  {i}: {torch.cuda.get_device_name(i)}')
    from .common import BACKBONES
    from .model import build                                     # every backbone is built without the hub
    print('model build ok (' + ', '.join(f'{b} {sum(p.numel() for p in build(b, 100).parameters())/1e6:.1f}M'
                                         for b in BACKBONES) + ' params at vocab 100)')
    if a.config:
        from .common import load_config, raw_files, raw_site_dir
        from .preprocess import read_header
        cfg = load_config(a.config)
        for s in cfg['sites']:
            print(f'  site {s}: {raw_site_dir(cfg, s)}')
            for t in TABLES:
                files = raw_files(cfg, s, t)
                if not files:
                    ok = False
                    print(f'  MISSING {t}.csv (or {t}_<period>.csv)')
                    continue
                heads = {tuple(read_header(p)) for p in files}
                gb = sum(os.path.getsize(p) for p in files) / 1e9
                print(f'    {t}: {len(files)} file(s), {gb:.2f} GB: {",".join(heads.pop())}')
                if heads:
                    ok = False
                    print(f'    <- {t}: period files have different headers')
    print('OK' if ok else 'PROBLEMS FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
