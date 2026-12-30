"""Result report: runs every comparison the finished runs allow and writes <result_root>/summary.md.

  - run status: best checkpoint / steps / whether early stopping or the step cap ended the run
  - comparisons of config plan.compare x eval sets (external, internal, transfer) x probe dirs: paired patient
    bootstrap, pretraining seeds pooled (compare.py) -> <result_root>/compare/<name>__<probe dir>.{json,csv};
    summary rows = main-text task mean, AUPRC and AUROC, plus a per-seed table when seeds are pooled
  - controls: untruncated subset, same events (element input cut first, then merged), matched negatives,
    fixed number of recent visits, alternative input / probe, count baseline (kumc_ehr.baseline)
  - probe choice on validation, label efficiency (label fractions, few-shot), pretraining-seed variation
  - task catalog, vocabulary overlap, compression / truncation, merged-token usage, and the analyses of
    kumc_ehr.revstats (Brier robustness, n-gram repetition, encoding FLOPs, timestamps inside merge groups)

The main probe of a backbone is config probe.main_pool (decoders: concat = [mean ; last real token]).
A comparison whose json was computed from the same runs and is newer than their probe files and the sample
table is reused, so a re-run only computes new or changed comparisons.

Usage: python -m kumc_ehr.report --config C
  --gpus 2,3 [--jobs_per_gpu 3] first runs the comparisons that are not up to date in parallel
  (jobs_per_gpu compare.py processes per GPU), then writes the report.
"""
import glob
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .common import (PKG_ROOT, base_parser, cache_name, fewshot_dir, get_logger, load_config, load_json, main_pool, main_probe,
                     root, work)
from .matched import matched_ratio
from .run_plan import expand
from .tasks import eval_sets, load_tasks, probe_suffix


def finished_runs(cfg):
    out = []
    for m in sorted(glob.glob(work(cfg, 'runs', '*', 'final', 'meta.json'))):
        r = load_json(m)
        d = os.path.dirname(os.path.dirname(m))
        r['dir'] = d
        r['name'] = os.path.basename(d)
        r['emb'] = os.path.join(d, 'emb', cache_name(r['backbone'], r['arm']))
        out.append(r)
    return out


def py(args, log):
    r = subprocess.run([sys.executable, '-m', *args], cwd=PKG_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        log.error(f'{" ".join(args[:2])} failed: {r.stderr[-800:]}')
    return r.returncode == 0


def up_to_date(out, groups, pdir, samples, min_format=2):
    """True when <out> (compare json) was computed from exactly these runs and is newer than every probe file
    and the sample table -> the report reuses it instead of re-running the bootstrap."""
    if not os.path.isfile(out):
        return False
    try:
        meta = load_json(out)['_meta']
    except Exception:
        return False
    if meta.get('runs') != {k: list(v) for k, v in groups.items()} or meta.get('format', 1) < min_format:
        return False                               # format 2: AUROC / relative contrasts
    t = os.path.getmtime(out)
    pd_of = lambda d: os.path.join(*d.split('::', 1)) if '::' in d else os.path.join(d, pdir)
    srcs = [f for ds in groups.values() for d in ds for f in glob.glob(os.path.join(pd_of(d), '*'))]
    srcs.append(samples)
    return all(os.path.getmtime(f) < t for f in srcs if os.path.exists(f))


def md_table(df, index=True):
    """Markdown table without the optional 'tabulate' dependency."""
    df = df.reset_index() if index else df
    f = lambda v: f'{v:.4f}' if isinstance(v, float) else str(v)
    rows = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    rows += ['| ' + ' | '.join(f(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(rows)


def fmt_delta(d, scale=1, nd=4):
    if not d:
        return ''
    star = '*' if d['ci_low'] > 0 or d['ci_high'] < 0 else ''
    f = lambda v: f'{scale * v:+.{nd}f}'
    return f"{f(d['mean'])} [{f(d['ci_low'])}, {f(d['ci_high'])}]{star}"


BASE_DIRS = ['probe_mean_selected', 'probe_mean_base', 'probe_mean_selected_short', 'probe_mean_base_short',
             'probe_cls_selected', 'probe_concat_selected', 'probe_mean_lr', 'probe_cls_lr', 'probe_concat_lr']
CHOICE_DIRS = ['probe_mean_selected', 'probe_cls_selected', 'probe_concat_selected', 'probe_mean_lr', 'probe_cls_lr',
               'probe_concat_lr', 'probe_mean_base']


def spec_runs(cfg, spec, done):
    """{label: [finished runs of that arm]} for a plan.compare entry."""
    out = {}
    for label, arm in spec['arms'].items():
        rs = [r for r in done if r['backbone'] == spec['backbone'] and r['arm'] == expand(cfg, arm)]
        if rs:
            out[label] = rs
    return out


def val_auprc(d, tasks):
    """mean over tasks of the probe's validation AUPRC (mean over probe seeds); None if a task is missing."""
    v = []
    for t in tasks:
        f = os.path.join(d, f'{t}.json')
        if not os.path.isfile(f):
            continue
        r = load_json(f)
        if r.get('val_select', 'auprc') != 'auprc':
            return None
        v.append(sum(x['val_AUPRC'] for x in r['per_seed']) / len(r['per_seed']))
    return sum(v) / len(v) if v else None


def probe_choice(cfg, done, es, main_tasks):
    """per backbone and eval set, the probe (pooling x classifier) with the highest validation AUPRC,
    averaged over the comparison's arms with equal weight (each arm = mean over its runs). Test metrics are not used."""
    rows = []
    for spec in cfg['plan'].get('compare', []):
        if spec.get('probes'):
            continue
        runs = spec_runs(cfg, spec, done)
        if spec['ref'] not in runs or len(runs) < 2:
            continue
        for n in es:
            cand = {}
            for b in CHOICE_DIRS:
                pdir = b + probe_suffix(n)
                per_arm = []
                for label, rs in runs.items():
                    vs = [val_auprc(os.path.join(r['emb'], pdir), main_tasks) for r in rs]
                    vs = [v for v in vs if v is not None]
                    if len(vs) != len(rs):
                        per_arm = None
                        break
                    per_arm.append(sum(vs) / len(vs))
                if per_arm:
                    cand[b] = sum(per_arm) / len(per_arm)
            if cand:
                best = max(cand, key=cand.get)
                rows.append(f"| {spec['name']} | {n} | " + ' · '.join(
                    (f'**{b} {v:.4f}**' if b == best else f'{b} {v:.4f}') for b, v in sorted(cand.items(), key=lambda x: -x[1]))
                    + f" | `{spec['name']}__{best}{probe_suffix(n)}` |")
    if not rows:
        return []
    return ['## Probe choice on validation', '',
            'Mean validation AUPRC over the main-text tasks, arms weighted equally (each arm = mean over its runs); '
            'test metrics are not used. Bold = chosen; the last column names the comparison above that it selects.', '',
            '| comparison | eval set | candidates (val AUPRC) | chosen comparison |', '|---|---|---|---|'] + rows + ['']


def label_efficiency(cfg, done, run_cmp, curve):
    """the selected probe on fractions of the train patients (draws and seeds pooled); every
    comparison of a label_fraction backbone (was our_main only) and every configured eval set."""
    lf = cfg.get('label_fraction') or {}
    if not lf:
        return []
    lines = []
    for spec in cfg['plan'].get('compare', []):
        if spec['backbone'] not in (lf.get('backbones') or []) or spec.get('probes'):
            continue
        runs = spec_runs(cfg, spec, done)
        for n in lf.get('eval_sets') or ['external']:
            for f in lf.get('fracs') or []:
                groups = {}
                mp = main_probe(cfg, spec['backbone'])        # main probe per backbone
                for label, rs in runs.items():
                    ds = [f"{r['emb']}::{mp}_frac{f:g}_d{d}{probe_suffix(n)}" for r in rs
                          for d in range(lf.get('draws', 0))]
                    if ds and all(os.path.isfile(os.path.join(*x.split('::', 1), '_skipped.json')) for x in ds):
                        groups[label] = ds
                if spec['ref'] not in groups or len(groups) < 2:
                    continue
                pdir = f'{mp}_frac{f:g}{probe_suffix(n)}'
                res = run_cmp(f"{spec['name']}__{pdir}.json", groups, pdir, spec['ref'])
                if res is None:
                    continue
                for label in groups:
                    r = res['_mean_main'][label]
                    rel = '' if label == spec['ref'] else fmt_delta(r.get('rel_AUPRC'), 100, 2)
                    d = '' if label == spec['ref'] else fmt_delta(r.get('delta_AUPRC'))
                    if label != spec['ref']:
                        curve.setdefault((spec['name'], n, label, spec['ref']), {})[f'{100 * f:g}%'] = \
                            fmt_delta(r.get('rel_AUPRC'), 100, 1)
                    lines.append(f"| {spec['name']} | {n} | {f:g} | {label} | {len(groups[label])} | {r['AUPRC']:.4f} | "
                                 f"{d} | {rel} | {r['AUROC']:.4f} |")
    if not lines:
        return []
    return ['## Label efficiency: fraction of probe-train patients (main probe, main-text task mean)', '',
            'Validation and test sets unchanged; the same patient draws for every arm; runs x draws pooled; paired '
            'patient bootstrap as above (test-patient uncertainty only). every backbone and eval set. main probe = '
            'probe_<probe.main_pool>_selected (per backbone: see "Comparisons").', '',
            '| comparison | eval set | fraction | arm | runs x draws | AUPRC | ΔAUPRC | rel ΔAUPRC % | AUROC |',
            '|---|---|---|---|---|---|---|---|---|'] + lines + ['']


def fewshot_section(cfg, done, main_tasks, curve):
    """few-shot AUPRC / AUROC per k (main-text task mean), arm vs reference paired by (pretraining seed, draw).
    every fewshot backbone and eval set (config)."""
    fc = cfg.get('fewshot') or {}
    lines = []
    for spec in cfg['plan'].get('compare', []):
        if spec['backbone'] not in (fc.get('backbones') or []) or spec.get('probes'):
            continue
        runs = spec_runs(cfg, spec, done)
        pool = fc.get('pool', 'mean')                 # main = the backbone's main pooling
        fdir = fewshot_dir(main_pool(cfg, spec['backbone']) if pool == 'main' else pool)
        for n in fc.get('eval_sets') or ['external']:
            vals = {}                               # label -> {(seed, k, draw): (AUPRC, AUROC) task mean}
            for label, rs in runs.items():
                for r in rs:
                    f = os.path.join(r['emb'], fdir + probe_suffix(n), 'results.json')
                    if not os.path.isfile(f) or not r['name'].endswith(f"_s{r['seed']}"):
                        continue
                    res = load_json(f)
                    for k in map(str, fc['ks']):
                        for d in range(fc['draws']):
                            m = [x for t in main_tasks for x in res.get(t, {}).get(k, []) if x['draw'] == d]
                            if m and len(m) == sum(1 for t in main_tasks if k in res.get(t, {})):
                                vals.setdefault(label, {})[(r['seed'], int(k), d)] = (
                                    sum(x['AUPRC'] for x in m) / len(m), sum(x['AUROC'] for x in m) / len(m))
            ref = vals.get(spec['ref'])
            if not ref or len(vals) < 2:
                continue
            for k in fc['ks']:
                for label, v in vals.items():
                    if label == spec['ref']:
                        continue
                    keys = [x for x in v if x[1] == k and x in ref]
                    if not keys:
                        continue
                    ap_a = sum(v[x][0] for x in keys) / len(keys)
                    ap_r = sum(ref[x][0] for x in keys) / len(keys)
                    au_a = sum(v[x][1] for x in keys) / len(keys)
                    au_r = sum(ref[x][1] for x in keys) / len(keys)
                    wins = sum(v[x][0] > ref[x][0] for x in keys)
                    curve.setdefault((spec['name'], n, label, spec['ref']), {})[f'k={k}'] = \
                        f"{100 * (ap_a / ap_r - 1):+.1f} ({wins}/{len(keys)})"
                    lines.append(f"| {spec['name']} | {n} | {k} | {label} vs {spec['ref']} | {ap_r:.4f} → {ap_a:.4f} | "
                                 f"{100 * (ap_a / ap_r - 1):+.1f} | {au_r:.4f} → {au_a:.4f} | {wins}/{len(keys)} |")
    if not lines:
        return []
    return ['## Few-shot (k positives + k negatives, L2 LR, main-text task mean; main pooling)', '',
            'Pairs = (pretraining seed, draw) with both arms; "wins" = pairs where the arm has the higher task-mean AUPRC. '
            'No test-patient CI (MIMIC 3c convention).', '',
            '| comparison | eval set | k | arm | AUPRC ref → arm | rel ΔAUPRC % | AUROC ref → arm | wins |',
            '|---|---|---|---|---|---|---|---|'] + lines + ['']



def label_curve(cfg, cmp_store, curve):
    """one row per comparison and eval set — few-shot (k), label fractions and the full probe-train set
    (main probe): relative ΔAUPRC % of the reference = the data of the label-efficiency figure."""
    if not curve:
        return []
    ks = (cfg.get('fewshot') or {}).get('ks') or []
    show = [k for k in ks if k in (2, 8, 32, 128, 1024)] if len(ks) > 5 else list(ks)
    fr = [f'{100 * f:g}%' for f in (cfg.get('label_fraction') or {}).get('fracs') or []]
    cols = [f'k={k}' for k in show] + fr + ['100%']
    rows = []
    bb = {s['name']: s['backbone'] for s in cfg['plan'].get('compare', [])}
    for (name, n, label, ref), v in curve.items():
        res = cmp_store.get((name, main_probe(cfg, bb[name]) + probe_suffix(n)))     # main probe
        full = res['_mean_main'].get(label, {}).get('rel_AUPRC') if res else None
        v = {**v, '100%': fmt_delta(full, 100, 1)}
        rows.append(f"| {name} | {n} | {label} vs {ref} | " + ' | '.join(v.get(c, '') for c in cols) + ' |')
    return ['## Label-efficiency summary (main-text task mean, rel ΔAUPRC % of the reference)', '',
            'k = few-shot (k positives + k negatives; L2 LR; mean over (pretraining seed, draw) pairs, wins in brackets); '
            'percentages = fraction of the probe-train patients (main probe; patient-bootstrap CI); 100% = the full '
            'main probe (comparisons above; per backbone, config probe.main_pool). Few-shot shots are drawn from the train + '
            'validation patients.', '',
            '| comparison | eval set | arm | ' + ' | '.join(cols) + ' |', '|---|---|---|' + '---|' * len(cols)] + rows + ['']


# ── analyses mirrored from the MIMIC pipeline ────────────────────────

def _adjust(p, how):
    """Holm or Benjamini-Hochberg adjusted p values."""
    import numpy as np
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    if how == 'holm':
        adj = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * p[o]))
    else:
        adj = np.minimum.accumulate(np.minimum(1, p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[o] = adj
    return out


def taskwise_section(cfg, cmp_store):
    """Per comparison, how many main-text tasks improve (point),
    have a paired CI above 0, stay significant after Holm / BH over the tasks, or are significantly worse; one-sided
    Wilcoxon signed-rank test over the per-task deltas (tasks are not independent: reference only)."""
    import numpy as np
    from scipy.stats import wilcoxon
    lines, recs = [], []
    for (name, pdir), res in cmp_store.items():
        ref = res['_meta']['ref']
        tasks = res['_mean_main']['tasks']
        nb = res['_meta']['n_boot']
        arms = [k for k in res['_mean_main'] if k not in ('tasks', ref)]
        for label in arms:
            cells = []
            for m in ('AUPRC', 'AUROC'):
                d = [res[t][label][f'delta_{m}'] for t in tasks]
                pt = np.array([x['mean'] for x in d])
                p2 = np.array([max(1 / nb, min(1.0, 2 * min(x['p_le_0'], 1 - x['p_le_0']))) for x in d])
                holm, bh = _adjust(p2, 'holm'), _adjust(p2, 'bh')
                up = np.array([x['ci_low'] > 0 for x in d])
                down = np.array([x['ci_high'] < 0 for x in d])
                try:
                    w = wilcoxon(pt, alternative='greater').pvalue if np.any(pt != 0) else np.nan
                except ValueError:
                    w = np.nan
                cells.append(f"{int((pt > 0).sum())}/{len(pt)} · {int(up.sum())} · {int(((holm < 0.05) & (pt > 0)).sum())} · "
                             f"{int(((bh < 0.05) & (pt > 0)).sum())} · {int(down.sum())} · {w:.1e}")
                for t, x, a2, h, b in zip(tasks, d, p2, holm, bh):
                    recs.append({'comparison': name, 'probe': pdir, 'arm': label, 'ref': ref, 'metric': m, 'task': t,
                                 'delta': x['mean'], 'ci_low': x['ci_low'], 'ci_high': x['ci_high'], 'p_two_sided': a2,
                                 'p_holm': h, 'p_bh': b})
            lines.append(f"| {name} · {pdir} | {label} vs {ref} | {cells[0]} | {cells[1]} |")
    if not lines:
        return []
    f = work(cfg, 'analysis', 'taskwise.csv', mkdir=True)
    pd.DataFrame(recs).to_csv(f, index=False)
    return ['## Per-task consistency', '',
            'Cells: tasks improved (point) / tasks · paired CI > 0 · Holm < 0.05 (improved) · BH < 0.05 (improved) · '
            'paired CI < 0 · one-sided Wilcoxon p over the per-task deltas. Two-sided bootstrap p = 2 min(P(Δ≤0), P(Δ>0)), '
            'floored at 1/n_boot (an upper bound there). Tasks are not independent: Wilcoxon is a reference.', '',
            '| comparison · probe | arm | AUPRC | AUROC |', '|---|---|---|---|'] + lines + ['', f'per task: `{f}`', '']


def seed_variance(cfg, done, es, main_tasks):
    """Sources of variation and the tokenizer effect in pretraining-seed units,
    main probe, for comparisons with >= 2 seeds per arm."""
    import numpy as np
    from scipy.stats import ttest_rel
    src, eff = [], []
    for spec in cfg['plan'].get('compare', []):
        if spec.get('probes'):
            continue
        runs = {k: [r for r in v if r['name'].endswith(f"_s{r['seed']}")] for k, v in spec_runs(cfg, spec, done).items()}
        runs = {k: v for k, v in runs.items() if len({r['seed'] for r in v}) >= 2}
        if spec['ref'] not in runs or len(runs) < 2:
            continue
        for n in es:
            pdir = main_probe(cfg, spec['backbone']) + probe_suffix(n)     # main probe
            val = {}                                 # label -> seed -> task -> json
            for label, rs in runs.items():
                for r in rs:
                    for t in main_tasks:
                        f = os.path.join(r['emb'], pdir, f'{t}.json')
                        if os.path.isfile(f):
                            val.setdefault(label, {}).setdefault(r['seed'], {})[t] = load_json(f)
            tasks = [t for t in main_tasks if all(t in v for sv in val.values() for v in sv.values())]
            if not tasks or spec['ref'] not in val:
                continue
            pre, prb, bst = [], [], []
            for label, sv in val.items():
                for t in tasks:
                    x = [sv[s][t]['AUPRC']['mean'] for s in sv]
                    pre.append(np.std(x, ddof=1))
                    prb += [sv[s][t]['AUPRC'].get('seed_std', np.nan) *     # probe.py: ddof 0 -> ddof 1
                            np.sqrt(len(sv[s][t]['per_seed']) / max(1, len(sv[s][t]['per_seed']) - 1)) for s in sv]
                    bst += [sv[s][t]['AUPRC'].get('boot_std', np.nan) for s in sv]
            tm = {label: {s: float(np.mean([sv[s][t]['AUPRC']['mean'] for t in tasks])) for s in sv} for label, sv in val.items()}
            arm_sd = {label: float(np.std(list(v.values()), ddof=1)) for label, v in tm.items()}
            allv = np.array([x for v in tm.values() for x in v.values()])
            grand = allv.mean()
            ss_b = sum(len(v) * (np.mean(list(v.values())) - grand) ** 2 for v in tm.values())
            ss_t = ((allv - grand) ** 2).sum()
            src.append(f"| {spec['name']} · {n} | {len(tasks)} | {', '.join(f'{k} {len(v)}' for k, v in tm.items())} | "
                       f"{np.mean(pre):.4f} | {np.nanmean(prb):.4f} | {np.nanmean(bst):.4f} | "
                       f"{', '.join(f'{k} {v:.4f}' for k, v in arm_sd.items())} | {100 * ss_b / ss_t:.1f}% |")
            sd_pool = float(np.sqrt(np.mean([v ** 2 for v in arm_sd.values()])))
            for label in tm:
                if label == spec['ref']:
                    continue
                seeds = sorted(set(tm[label]) & set(tm[spec['ref']]))
                if len(seeds) < 2:
                    continue
                a_ = np.array([tm[label][s] for s in seeds])
                r_ = np.array([tm[spec['ref']][s] for s in seeds])
                d = a_ - r_
                p = ttest_rel(a_, r_).pvalue
                eff.append(f"| {spec['name']} · {n} | {label} vs {spec['ref']} | {' / '.join(f'{x:+.4f}' for x in d)} | "
                           f"{d.mean():+.4f} | {np.std(d, ddof=1):.4f} | {d.mean() / sd_pool:+.1f} | {p:.3f} |")
    if not src:
        return []
    return ['## Pretraining-seed variation (main probe, AUPRC)', '',
            'Per-task SDs averaged over arms and main-text tasks: pretraining seed (SD over seeds of the probe mean), probe seed '
            '(SD over the probe seeds, ddof 1), test sample (patient bootstrap SD). Arm SD = SD over seeds of the main-text task '
            'mean. Tokenizer share = between-arm sum of squares / total over the (arm, seed) task means (one-way ANOVA).', '',
            '| comparison · eval set | tasks | seeds per arm | pretraining-seed SD | probe-seed SD | test-sample SD | '
            'arm SD (task mean) | tokenizer share |', '|---|---|---|---|---|---|---|---|'] + src + \
           ['', 'Tokenizer effect on the main-text task mean, paired by seed number: Δ per seed, mean, SD of Δ, mean Δ in '
            'units of the pooled arm SD, seed-level paired t-test (df = seeds − 1; low power — the patient bootstrap above '
            'is the main test).', '',
            '| comparison · eval set | arm | Δ per seed | mean Δ | SD of Δ | Δ / seed SD | paired t p |',
            '|---|---|---|---|---|---|---|'] + eff + ['']


def tf_section(cfg, tf, k3, es):
    """same-events control. Per eval set: the ordinary comparison (main probe, merge then
    truncate) next to the one where every merged arm is tokenized from the element input (cache <cache>_tf)."""
    if not tf:
        return []
    cell = lambda r, k: fmt_delta(r.get(k)) if r else ''
    lines = ['## Same events: element input cut first, then merged (main probe, main-text task mean)', '',
             'Ordinary input: the arm\'s tokens are merged over the whole history and the most recent 512 kept, so a '
             'merged arm reaches further back than the element arm. **Same events**: the element input is cut first '
             '(most recent atomic tokens that fit) and the arm\'s merges are applied to exactly those tokens (cache '
             '`<cache>_tf`), so every arm reads the same events for EVERY sample, truncated or not; embeddings are '
             're-extracted from the same pretrained run and the probe is retrained. The element arm is identical in '
             'both columns. Δ = arm − reference, paired patient bootstrap 95% CI, * = CI excludes 0. Per seed: '
             '"Per pretraining seed" rows `<comparison>_tf`.', '']
    for n in es:
        rows = []
        for (name, nn), res in tf.items():
            if nn != n:
                continue
            plain = (k3.get((name, n)) or {}).get('plain')
            ref = res['_meta']['ref']
            for label, r in res['_mean_main'].items():
                if label == 'tasks':
                    continue
                pm = (plain or {}).get('_mean_main', {}).get(label)
                if label == ref:                   # a merged reference arm (bpe, bpec) differs between the two inputs
                    rows.append(f"| {name} | {label} (ref) | " + (f"{pm['AUPRC']:.4f} | {pm['AUROC']:.4f}" if pm else ' | ') +
                                f" | | | {r['AUPRC']:.4f} | {r['AUROC']:.4f} | | |")
                    continue
                rows.append(f"| {name} | {label} | " + (f"{pm['AUPRC']:.4f}" if pm else '') + ' | ' +
                            (f"{pm['AUROC']:.4f}" if pm else '') + f" | {cell(pm, 'delta_AUPRC')} | {cell(pm, 'delta_AUROC')} | "
                            f"{r['AUPRC']:.4f} | {r['AUROC']:.4f} | {cell(r, 'delta_AUPRC')} | {cell(r, 'delta_AUROC')} |")
        if rows:
            lines += [f'### Same events · {n}', '',
                      '| comparison | arm | ordinary AUPRC | AUROC | ΔAUPRC | ΔAUROC | same events AUPRC | AUROC | ΔAUPRC | ΔAUROC |',
                      '|---|---|---|---|---|---|---|---|---|---|'] + rows + ['']
    return lines


def k3_section(cfg, k3, es):
    """per eval set one table — the main probe on the full test set, the same probes on the
    matched-negative test set, and probes retrained on matched negatives (main-text task mean, Δ vs the reference)."""
    import numpy as np
    if not any('eval' in d or 'retr' in d for d in k3.values()):
        return []
    ratio = matched_ratio(cfg)
    lines = ['## Matched negatives (main probe per backbone, main-text task mean)', '',
             f'Every positive is matched to {ratio} negatives of the same sex, nearest on age, visits before the prediction '
             'point and observation length (without replacement, never the same patient; kumc_ehr.matched). '
             '**unmatched** = the main probe on the full test set (the comparisons above). **matched test only** = the same '
             'probes scored on the matched test set (probe trained with the original negatives). '
             '**retrained** = probe trained and validated on the matched TRAIN set and tested on the matched test '
             'set (`<main probe>_matched`; removes the positive / negative asymmetry from probe training too). '
             'Δ = arm − reference, paired patient bootstrap 95% CI, * = CI excludes 0. AUPRC levels are not comparable '
             f'between unmatched and matched (prevalence is about 1/{1 + ratio} after matching). '
             'The table is the main-text task mean.', '']
    cell = lambda r, ref: ([f"{r['AUROC']:.4f}", f"{r['AUPRC']:.4f}"] +
                           (['', ''] if ref else [fmt_delta(r.get('delta_AUPRC')), fmt_delta(r.get('delta_AUROC'))]))
    for n in es:
        rows, notes = [], []
        for (name, nn), d in k3.items():
            if nn != n or not ('eval' in d or 'retr' in d):
                continue
            ref = next(iter(d.values()))['_meta']['ref']
            labels = list(dict.fromkeys(k for res in d.values() for k in res['_mean_main'] if k != 'tasks'))
            for label in labels:
                cells = []
                for key in ('plain', 'eval', 'retr'):
                    r = d[key]['_mean_main'].get(label) if key in d else None
                    cells += cell(r, label == ref) if r else [''] * 4
                rows.append(f"| {name} | {label}{' (ref)' if label == ref else ''} | " + ' | '.join(cells) + ' |')
            for key, what in (('eval', 'matched test only'), ('retr', 'retrained')):
                if key in d:
                    ts = d[key]['_mean_main']['tasks']
                    notes.append(f"{what}: {len(ts)} tasks, median matched test n {int(np.median([d[key][t]['_n_test'] for t in ts]))}, "
                                 f"mean prevalence {np.mean([d[key][t]['_prevalence'] for t in ts]):.3f}")
        if rows:
            lines += [f'### Matched · {n}', '',
                      '| comparison | arm | unmatched AUROC | AUPRC | ΔAUPRC | ΔAUROC | matched test only AUROC | AUPRC | ΔAUPRC | ΔAUROC | '
                      'retrained AUROC | AUPRC | ΔAUPRC | ΔAUROC |', '|---|---|' + '---|' * 12] + rows + ['', '; '.join(dict.fromkeys(notes)) + '.', '']
    lines += [f"per task: `{work(cfg, 'compare')}/<comparison>__<main probe>[_<set>]__evalmatched.csv` (matched test only), "
              '`<comparison>__<main probe>_matched[_<set>].csv` (retrained); matched sets: '
              f"`{work(cfg, 'tasks', f'matched_r{ratio}')}`", '']
    return lines


def _stale(out, srcs):
    if not os.path.isfile(out):
        return True
    t = os.path.getmtime(out)
    return any(os.path.getmtime(f) > t for f in srcs if os.path.exists(f))


def revstats_section(cfg, done, es, run_py, C, log):
    """Brier robustness on the element-input basis (Fig. 5/6), Table II n-grams, FLOPs, timestamps in
    merge groups (kumc_ehr.revstats)."""
    rc = cfg.get('revstats') or {}
    lines = []
    bc = rc.get('brier') or {}
    samples = work(cfg, 'tasks', 'samples.parquet')
    fig = []
    for spec in cfg['plan'].get('compare', []):
        if spec['name'] not in (bc.get('specs') or []):
            continue
        runs = {k: [r for r in v if r['name'].endswith(f"_s{r['seed']}")] for k, v in spec_runs(cfg, spec, done).items()}
        for n in [x for x in (bc.get('eval_sets') or ['external']) if x in es]:
            mp = main_probe(cfg, spec['backbone'])          # 'main' = the backbone's main probe
            for b in dict.fromkeys(mp if x == 'main' else x for x in bc.get('probes') or ['main']):
                pdir = b + probe_suffix(n)
                groups = {k: [r['emb'] for r in v if os.path.isfile(os.path.join(r['emb'], pdir, '_skipped.json'))]
                          for k, v in runs.items()}
                groups = {k: v for k, v in groups.items() if v}
                if spec['ref'] not in groups or len(groups) < 2:
                    continue
                out = work(cfg, 'analysis', 'brier', f"{spec['name']}__{pdir}.json", mkdir=True)
                rml = int(bc.get('rr_min_len', 0))
                ok = (up_to_date(out, groups, pdir, samples, min_format=4) and
                      load_json(out)['_meta'].get('rr_min_len') == rml) or run_py(
                    ['kumc_ehr.revstats', 'brier', '--config', C, '--probe', pdir, '--ref', spec['ref'], '--out', out,
                     '--n_boot', str(bc.get('n_boot', 1000)), '--fine_bins', str(bc.get('fine_bins', 20)),
                     '--rr_min_len', str(rml),
                     '--runs', *[f'{k}={",".join(v)}' for k, v in groups.items()]], log)
                if not ok:
                    lines += [f"- brier {spec['name']} · {pdir}: failed (report log)", '']
                    continue
                df = pd.read_csv(out.replace('.json', '.csv'))
                ref = spec['ref']
                arms = [k for k in groups if k != ref]
                cr = lambda r, a: f"{r[f'ratio_{a}']:.3f} [{r[f'ratio_{a}_lo']:.3f}, {r[f'ratio_{a}_hi']:.3f}]"
                lines += [f"### Brier · {spec['name']} · {pdir}", '',
                          f"| feature | bin | n | x mean | prevalence | Brier {ref} | " +
                          ' | '.join(f'Brier {a} | {a}/{ref} [CI]' for a in arms) + f' | mean p {ref} | ' +
                          ' | '.join(f'mean p {a}' for a in arms) + ' |', '|---' * (6 + 2 * len(arms) + 1 + len(arms)) + '|']
                for _, r in df[(df.basis == 'all') | ((df.basis == 'common') & df.feature.isin(['RR2', 'length']))].iterrows():
                    lines.append(f"| {r.feature} | {r['bin']} | {int(r.n)} | {r.x_mean:.3f} | {r.prevalence:.3f} | {r[f'brier_{ref}']:.4f} | " +
                                 ' | '.join(f"{r[f'brier_{a}']:.4f} | {cr(r, a)}" for a in arms) +
                                 f" | {r[f'p_mean_{ref}']:.3f} | " + ' | '.join(f"{r[f'p_mean_{a}']:.3f}" for a in arms) + ' |')
                if spec['name'] == 'our_main':
                    q = df[(df.basis == 'common') & df.feature.isin(['RR1', 'RR3', 'RR4'])]
                    lines += ['', f'RR1 / RR3 / RR4 quintiles (common basis): {", ".join(f"{a}/{ref}" for a in arms)} ratio', '',
                              '| feature | bin | x mean | ' + ' | '.join(f'{a}/{ref} [CI]' for a in arms) + ' |', '|---|---|---|' + '---|' * len(arms)]
                    for _, r in q.iterrows():
                        lines.append(f"| {r.feature} | {r['bin']} | {r.x_mean:.3f} | " + ' | '.join(cr(r, a) for a in arms) + ' |')
                    own = pd.read_csv(out.replace('.json', '_own.csv'))
                    pv = own.pivot_table(index=['feature', 'bin'], columns='arm', values='brier', sort=False)
                    lines += ['', 'Paper basis (each arm binned on its OWN input, same edges; samples differ between arms '
                              'within a bin — confounded, shown for the response letter):', '', md_table(pv)]
                    fig.append((f"{spec['name']} · {pdir}", df[df.basis == 'fine'], ref, arms))
                lines += ['', f"csv: `{out.replace('.json', '.csv')}`", '']
    if lines:
        lines = ['## Brier robustness on a common basis', '',
                 'Raw probe probabilities (no rescaling). Bins are defined on the ELEMENT model input of each sample for every '
                 'arm (RR_n = 1 − distinct n-grams / n-grams of the input; length = tokens before the 512 truncation), so '
                 'the arms are compared on the same samples in every bin; per-sample Brier = mean over pretraining and probe '
                 'seeds, pooled over the main-text tasks; ratio CI = paired patient bootstrap. Brier depends on prevalence, '
                 'which differs between bins (column shown). RR bins (quintiles, fine bins, own-basis RR2) use '
                 f"only inputs with >= {int(bc.get('rr_min_len', 0))} element tokens (config revstats.brier.rr_min_len; "
                 'shorter inputs have a few n-grams, so their RR piles up at exact values such as 1/2 and 2/3); '
                 '"all" and length bins use every sample.', ''] + lines

    # Table II, FLOPs, timestamps
    stores = glob.glob(work(cfg, 'store', '*', 'offsets.npy'))
    ng = rc.get('ngram') or {}
    f = work(cfg, 'analysis', 'table2_ngram.csv')
    if _stale(f, stores + [samples]):
        run_py(['kumc_ehr.revstats', 'ngram', '--config', C, '--max_samples', str(ng.get('max_samples', 50000)),
                '--workers', str(ng.get('workers', 16))], log)
    if os.path.isfile(f):
        lines += ['## Tokens and n-gram repetition per arm', '',
                  'Same test samples (main-text tasks) for every arm; full = whole history up to the prediction day, input = '
                  'the most recent 512-token model input. token_ratio = total tokens / element; RR_n reduction = 1 − RR_n / '
                  'RR_n(element).', '', md_table(pd.read_csv(f), index=False), '']
    run_py(['kumc_ehr.revstats', 'flops', '--config', C], log)
    f = work(cfg, 'analysis', 'flops.csv')
    if os.path.isfile(f):
        df = pd.read_csv(f)
        lines += ['## Encoding cost', '', f"{df['model'].iloc[0] if len(df) else ''}", '',
                  md_table(df.drop(columns='model'), index=False), '']
    f = work(cfg, 'analysis', 'orderinfo.csv')
    oi = rc.get('orderinfo') or {}
    if _stale(f, stores):
        run_py(['kumc_ehr.revstats', 'orderinfo', '--config', C, '--max_patients', str(oi.get('max_patients', 5000))], log)
    if os.path.isfile(f):
        lines += ['## Timestamps inside merge groups', '',
                  'Group = (visit, day, domain), as the store. Merged-token rows: the codes of each merged-token occurrence '
                  'looked up in the rebuilt atomic group of the same patient.', '',
                  md_table(pd.read_csv(f), index=False), '']
    for title, d, ref, arms in fig:
        cols = ['feature', 'bin', 'n', 'x_mean', 'prevalence', f'brier_{ref}'] + \
               [c for a in arms for c in (f'brier_{a}', f'ratio_{a}', f'ratio_{a}_lo', f'ratio_{a}_hi')] + \
               [f'p_mean_{ref}'] + [f'p_mean_{a}' for a in arms]
        lines += [f'## Figure data: Brier fine bins · {title} (for Fig. 5/6)', '', md_table(d[cols], index=False), '']
    return lines


def prefetch(a):
    """run the comparisons that are not up to date in parallel before the report is written.
    Repeats while new jobs appear (per-seed comparisons are planned only once the pooled one exists)."""
    cfg = load_config(a.config)
    log = get_logger('report', cfg)
    gpus = [g for g in a.gpus.split(',') if g.strip()]
    slots = [g for _ in range(max(1, a.jobs_per_gpu)) for g in gpus]
    tried = set()
    for rnd in range(1, 6):
        jobs = []
        build(a, collect=jobs)
        jobs = [j for j in jobs if j[0] not in tried]
        if not jobs:
            break
        tried |= {j[0] for j in jobs}
        log.info(f'parallel comparisons, round {rnd}: {len(jobs)} jobs on GPUs {",".join(gpus)} '
                 f'({len(slots)} at a time)')
        free = queue.Queue()
        for s in slots:
            free.put(s)

        def one(job, n=len(jobs)):
            s = free.get()
            try:
                t = time.time()
                r = subprocess.run([sys.executable, '-m', *job[1]], cwd=PKG_ROOT, capture_output=True, text=True,
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=s))
                log.info(f"  {'done' if r.returncode == 0 else 'FAILED'} (GPU {s}, {(time.time() - t) / 60:.1f} min) {job[0]}")
                if r.returncode:
                    log.error(f'{job[0]} failed: {r.stderr[-800:]}')
            finally:
                free.put(s)

        with ThreadPoolExecutor(len(slots)) as ex:
            list(ex.map(one, jobs))


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--gpus', default=None, help=' comma list of GPUs; comparisons that are not up to date '
                    'run there in parallel first (default: one at a time inside the report)')
    ap.add_argument('--jobs_per_gpu', type=int, default=2, help='parallel compare.py processes per GPU (--gpus)')
    a = ap.parse_args()
    if a.gpus:
        prefetch(a)
    build(a)


def build(a, collect=None):
    """Writes summary.md; with collect = [] only lists the comparisons that are not up to date."""
    cfg = load_config(a.config)
    log = get_logger('report', cfg)
    C = a.config
    runs = finished_runs(cfg)
    max_steps = cfg['pretrain']['max_steps']
    lines = [f"# KUMC results — {time.strftime('%Y-%m-%d %H:%M')}", '',
             f"code {cfg['_code_version']} · config `{cfg['_config_path']}`", '']

    # run status
    lines += ['## Pretraining runs', '', '| run | best checkpoint | best val loss | steps | ended by | probes |', '|---|---|---|---|---|---|']
    for r in runs:
        best = (r.get('best_checkpoint') or '').rsplit('checkpoint-', 1)[-1]
        ended = 'step cap' if r['global_step'] >= max_steps else 'early stopping'
        probes = 'done' if os.path.exists(os.path.join(r['emb'], '.probes_done')) else 'missing'
        lines.append(f"| {r['name']} | {best} | {r['best_metric']:.4f} | {r['global_step']} | {ended} | {probes} |")
    lines += ['', 'A run that stopped early after a training-loss spike is resumed once from its best checkpoint '
              '; README 3.2) — check the tensorboard curve of every "early stopping" run.', '']

    # comparisons
    lines += ['## Comparisons (paired patient bootstrap; pretraining seeds pooled)', '',
              'Δ = arm − reference, AUPRC, 95% CI; * = CI excludes 0. "main" = main-text tasks.', '',
              'Main probe per backbone (config probe.main_pool): ' +
              ', '.join(f"{b} `{main_probe(cfg, b)}`" for b in dict.fromkeys(s['backbone'] for s in cfg['plan'].get('compare', []))) +
              '. Per-seed, seed-variation, label-fraction, few-shot, untruncated-subset, matched-negative and Brier sections '
              'use it. the decoders\' pooling is the one with the highest validation AUPRC (section "Probe choice on '
              'validation": concat > last token, mean for gpt and llama on both probe-train site sets; test metrics not used).', '']
    done = [r for r in runs if os.path.exists(os.path.join(r['emb'], '.probes_done'))]
    es = eval_sets(load_tasks(cfg))
    lines += ['Eval sets (probe train sites -> test sites): ' +
              '; '.join(f"**{n}** {'+'.join(e['train'])} -> {'+'.join(e['test'])}" for n, e in es.items()) +
              '. Probe dirs without a suffix = external.', '']
    planned, failed = set(), []                    # compare files written here (others are listed further below)
    samples = work(cfg, 'tasks', 'samples.parquet')
    counts_root = os.path.join(root(cfg, 'run_root'), 'baseline_counts')

    def run_cmp(out, groups, pdir, ref, extra=()):
        planned.add(out)
        args = ['kumc_ehr.compare', '--config', C, '--probe', pdir, '--ref', ref, '--out', out, *extra,
                '--runs', *[f'{k}={",".join(v)}' for k, v in groups.items()]]
        if collect is not None and not up_to_date(work(cfg, 'compare', out), groups, pdir, samples):
            collect.append((out, args))
            return None
        ok = up_to_date(work(cfg, 'compare', out), groups, pdir, samples) or py(args, log)
        if not ok:
            failed.append(out)
            return None
        return load_json(work(cfg, 'compare', out))

    seedwise = []
    cmp_store = {}
    k3 = {}                                        # (comparison, eval set) -> {'plain' | 'eval' | 'retr': compare json}
    tf = {}                                        # (comparison, eval set) -> same-events compare json
    for spec in cfg['plan'].get('compare', []):
        arms = {k: expand(cfg, v) for k, v in spec['arms'].items()}
        mp = main_probe(cfg, spec['backbone'])
        # untruncated subset and CLS / last-token pooling for every backbone
        # + the untruncated subset with the main probe (decoders: <main probe>_short) and the main
        # probe retrained on matched negatives (<main probe>_matched)
        base_dirs = BASE_DIRS + [d for d in (f'{mp}_short',) if d not in BASE_DIRS] + [f'{mp}_matched']
        # (name tag, embedding-dir suffix, probe dirs): the plan's probes, then the alternative evaluation
        # sensitivity of scripts/run_ms_probe.sh (probe_cls_ms; first-512 input = <cache>_oldest), where present
        # '_tf' = same-events control (merged arms from <cache>_tf; the element arm is its ordinary input)
        variants = [('', '', base_dirs), ('_ms_recent', '', ['probe_cls_ms']),
                    ('_ms_oldest', '_oldest', ['probe_cls_ms', 'probe_mean_selected']), ('_tf', '_tf', [mp])]
        if spec.get('probes'):                     # a comparison limited to some probes (our_tau)
            variants = [('', '', spec['probes'])]
        for tag, esuf, dirs in variants:
            for b, n in [(b, n) for n in es for b in dirs]:
                pdir = b + probe_suffix(n)
                emb_of = lambda r: r['emb'] + ('' if tag == '_tf' and r['arm'] == 'atomic' else esuf)
                sel = lambda label, arm: [r for r in done if r['backbone'] == spec['backbone'] and r['arm'] == arm
                                          and os.path.isfile(os.path.join(emb_of(r), pdir, '_skipped.json'))]
                groups = {label: [emb_of(r) for r in sel(label, arm)] for label, arm in arms.items()}
                if tag == '_tf' and not any(d.endswith('_tf') for v in groups.values() for d in v):
                    continue                       # no same-events embeddings yet
                groups = {k: v for k, v in groups.items() if v}
                cdir = f'probe_counts_lr{probe_suffix(n)}'       # no-pretraining reference (kumc_ehr.baseline)
                if spec['name'] == 'our_main' and not tag and b in ('probe_mean_selected', 'probe_mean_base', 'probe_mean_lr') and \
                        os.path.isfile(os.path.join(counts_root, cdir, '_skipped.json')):
                    groups['counts'] = [f'{counts_root}::{cdir}']
                if spec['ref'] not in groups or len(groups) < 2:
                    continue
                if spec.get('require_any') and not set(spec['require_any']) & set(groups):
                    continue
                out = f"{spec['name']}{tag}__{pdir}.json"
                res = run_cmp(out, groups, pdir, spec['ref'])
                if not tag and not spec.get('probes') and b == mp:          # same probes, matched test set
                    ev = run_cmp(f"{spec['name']}__{pdir}__evalmatched.json", groups, pdir, spec['ref'], extra=['--matched'])
                    if ev is not None:
                        k3.setdefault((spec['name'], n), {})['eval'] = ev
                if res is None:
                    continue
                if not tag and not spec.get('probes') and b in (mp, f'{mp}_matched'):
                    k3.setdefault((spec['name'], n), {})['plain' if b == mp else 'retr'] = res
                if tag == '_tf':
                    tf[(spec['name'], n)] = res    # "Same events" table
                if not tag and b in ('probe_mean_selected', 'probe_mean_base', mp, f'{mp}_matched'):
                    cmp_store[(spec['name'], pdir)] = res          # per-task consistency (+ main probe; + retrained on matched negatives)
                keys = [k for k in res if k.startswith('_mean')]
                lines += [f"### {spec['name']}{tag} · {pdir}", '',
                          '| arm | seeds | ' + ' | '.join(keys) + ' |', '|---|---|' + '---|' * len(keys)]
                for label in groups:
                    cells = [f"{res[k][label]['AUPRC']:.4f}" if label == spec['ref'] else
                             f"{res[k][label]['AUPRC']:.4f} (Δ {fmt_delta(res[k][label].get('delta_AUPRC'))})" for k in keys]
                    lines.append(f"| {label} | {len(groups[label])} | " + ' | '.join(cells) + ' |')
                lines += ['', 'main-text task mean: AUROC, relative differences (% of the reference) and the share of the '
                          "reference's AUROC shortfall (1 − AUROC) removed:", '',
                          '| arm | AUROC | ΔAUROC | rel ΔAUPRC % | rel ΔAUROC % | AUROC shortfall removed % |', '|---|---|---|---|---|---|']
                for label in groups:
                    r = res['_mean_main'][label]
                    if label == spec['ref']:
                        lines.append(f"| {label} | {r['AUROC']:.4f} | | | | |")
                    else:
                        lines.append(f"| {label} | {r['AUROC']:.4f} | {fmt_delta(r.get('delta_AUROC'))} | "
                                     f"{fmt_delta(r.get('rel_AUPRC'), 100, 2)} | {fmt_delta(r.get('rel_AUROC'), 100, 2)} | "
                                     f"{fmt_delta(r.get('err_AUROC'), 100, 2)} |")
                lines += ['', f"per task: `{work(cfg, 'compare', out.replace('.json', '.csv'))}`", '']
                # the same comparison per pretraining seed (primary probe, every eval set), when seeds are pooled
                if tag in ('', '_tf') and b == main_probe(cfg, spec['backbone']):    # main probe; + same events
                    seeds = sorted({r['seed'] for label, arm in arms.items() for r in sel(label, arm)
                                    if r['name'].endswith(f"_s{r['seed']}")})
                    if len(seeds) > 1:
                        for sd in seeds:
                            g = {label: [emb_of(r) for r in sel(label, arm) if r['seed'] == sd and r['name'].endswith(f'_s{sd}')]
                                 for label, arm in arms.items()}
                            g = {k: v for k, v in g.items() if v}
                            if spec['ref'] in g and len(g) > 1:
                                rs = run_cmp(f"{spec['name']}{tag}__{pdir}__s{sd}.json", g, pdir, spec['ref'])
                                if rs is not None:
                                    seedwise.append((spec['name'] + tag, pdir, sd, spec['ref'], rs))
    if seedwise:
        lines += ['### Per pretraining seed (main probe; main-text task mean)', '',
                  '| comparison · probe | seed | arm | AUPRC | ΔAUPRC | rel ΔAUPRC % | AUROC | ΔAUROC |', '|---|---|---|---|---|---|---|---|']
        for name, pdir, sd, ref, rs in seedwise:
            for label, r in rs['_mean_main'].items():
                if label in ('tasks', ref):
                    continue
                lines.append(f"| {name} · {pdir} | {sd} | {label} vs {ref} ({rs['_mean_main'][ref]['AUPRC']:.4f}) | "
                             f"{r['AUPRC']:.4f} | {fmt_delta(r.get('delta_AUPRC'))} | {fmt_delta(r.get('rel_AUPRC'), 100, 2)} | "
                             f"{r['AUROC']:.4f} | {fmt_delta(r.get('delta_AUROC'))} |")
        lines.append('')
    # probe choice on validation, label efficiency, few-shot
    tk = load_tasks(cfg)
    main_tasks = [t for t in tk['targets'] if t not in set(tk.get('not_in_main_text') or [])]
    lines += probe_choice(cfg, done, es, main_tasks)
    curve = {}                                     # label-efficiency summary
    lines += label_efficiency(cfg, done, run_cmp, curve)
    if collect is not None:                        # listing pass ends after the last comparison
        return
    lines += fewshot_section(cfg, done, main_tasks, curve)
    try:
        lines += label_curve(cfg, cmp_store, curve)
    except Exception:
        log.exception('label_curve failed')
        lines += ['- label_curve failed (see the report log)', '']
    # per-task consistency, seed variation
    for fn, args in ((taskwise_section, (cfg, cmp_store)), (seed_variance, (cfg, done, es, main_tasks))):
        try:
            lines += fn(*args)
        except Exception:
            log.exception(f'{fn.__name__} failed')
            lines += [f'- {fn.__name__} failed (see the report log)', '']
    if failed:
        lines += ['### Comparisons that failed', '', f"See the report log ({work(cfg, 'logs')}/report_*.log) for the error:", '']
        lines += [f'- {f}' for f in failed] + ['']

    # task catalog
    if done:
        py(['kumc_ehr.analysis', 'catalog', '--config', C, '--runs', *[f"{r['name']}={r['emb']}" for r in done]], log)
        lines += ['## Task catalog', '', f"`{work(cfg, 'analysis', 'k2_task_catalog.csv')}` (every task, run and probe "
                  f"setting: prevalence, positives, AUROC/AUPRC with CI); counts `{work(cfg, 'analysis', 'k2_task_counts.csv')}`", '']
    try:
        lines += tf_section(cfg, tf, k3, es)
    except Exception:
        log.exception('tf_section failed')
        lines += ['- tf_section failed (see the report log)', '']
    # matched negatives, from the comparisons above
    try:
        lines += k3_section(cfg, k3, es)
    except Exception:
        log.exception('k3_section failed')
        lines += ['- k3_section failed (see the report log)', '']

    # compression, vocab overlap
    py(['kumc_ehr.analysis', 'compression', '--config', C], log)
    for name, title in (('compression_cache.csv', 'Input length / truncation (downstream caches)'),
                        ('k0_vocab_overlap.csv', 'Merged-vocabulary overlap: Anam+Guro vs 3 sites'),
                        ('k0_atomic_oov.csv', 'Atomic OOV (codes unseen in Anam+Guro train)'),
                        ('tokstats.csv', 'Merged-token usage in the pretraining corpus (analysis tokstats)')):
        f = work(cfg, 'analysis', name)
        if os.path.exists(f):
            df = pd.read_csv(f)
            if name == 'k0_vocab_overlap.csv':
                df = df[df['domain'] == 'ALL']
            lines += [f'## {title}', '', md_table(df, index=False), '']

    # Brier robustness, Table II, FLOPs, timestamps (+ figure data at the end)
    try:
        rev = revstats_section(cfg, done, es, py, C, log)
    except Exception:
        log.exception('revstats_section failed')
        rev = ['- revstats section failed (see the report log)', '']
    fig_at = next((i for i, x in enumerate(rev) if x.startswith('## Figure data')), len(rev))
    lines += rev[:fig_at]

    # comparisons written outside the plan (scripts/run_ms_probe.sh, manual compare.py runs): read, not recomputed
    other = [f for f in sorted(glob.glob(work(cfg, 'compare', '*.json'))) if os.path.basename(f) not in planned]
    if other:
        lines += ['## Other comparisons (main-text task mean AUPRC, Δ vs reference)', '',
                  'Manual compare.py runs (files in <result_root>/compare that this report did not write).', '',
                  '| comparison | arms |', '|---|---|']
        for f in other:
            try:
                res = json.load(open(f))
                ref = res['_meta']['ref']
                cells = [f"{lab} {v['AUPRC']:.4f}" + ('' if lab == ref else f" (Δ {fmt_delta(v.get('delta_AUPRC'))})")
                         for lab, v in res['_mean_main'].items() if lab != 'tasks']
            except (KeyError, ValueError) as e:
                cells = [f'unreadable ({e})']
            lines.append(f"| {os.path.basename(f)[:-5]} | " + ' · '.join(cells) + ' |')
        lines.append('')

    # fixed number of recent visits
    k4 = sorted(glob.glob(work(cfg, 'compare', 'k4', '*.json')))
    if k4:
        lines += ['## Fixed number of recent visits (main-text task mean AUPRC, Δ vs first arm)', '',
                  '| k · probe | arms |', '|---|---|']
        for f in k4:
            res = json.load(open(f))
            ref = res['_meta']['ref']
            cells = [f"{lab} {v['AUPRC']:.4f}" + ('' if lab == ref else f" (Δ {fmt_delta(v.get('delta_AUPRC'))})")
                     for lab, v in res['_mean_main'].items() if lab != 'tasks']
            lines.append(f"| {os.path.basename(f)[:-5]} | " + ' · '.join(cells) + ' |')
        lines.append('')

    lines += rev[fig_at:]
    out = os.path.join(root(cfg, 'result_root'), 'summary.md')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'w').write('\n'.join(lines) + '\n')
    log.info(f'summary -> {out}')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
