"""Step 10–12 for every job of config `plan`: pretraining -> embeddings -> probes, on parallel GPU groups,
then the fixed-visit analysis (fixed number of recent visits) once its three seed-42 runs exist.

Each job runs scripts/run_arm.sh (one pretraining per GPU group at a time). Finished jobs are skipped
(marker <run_root>/<run>/emb/<cache>/.probes_done), so the command can simply be re-run after an
interruption; an interrupted pretraining restarts from scratch unless resumed by hand.
A failed job is logged and the others continue; the exit code is non-zero if any job failed.

Usage: python -m kumc_ehr.run_plan --config C [--dry_run] [--only_k4] [--no_k4]
Log: <log_root>/run_plan_<time>.log (+ one log per job in <log_root>/scripts/)
"""
import os
import subprocess
import sys
import threading
import time

from .common import PKG_ROOT, base_parser, cache_name, get_logger, load_config, work


def expand(cfg, s):
    return str(s).format(main=cfg['tokenizer']['main_tau'], rtau=cfg['tokenizer']['random_match_tau'])


def run_name(bb, arm, seed):
    return f'{bb}_{arm}_s{seed}'


def job_done(cfg, bb, arm, seed):
    return os.path.exists(work(cfg, 'runs', run_name(bb, arm, seed), 'emb', cache_name(bb, arm), '.probes_done'))


def k4_done(cfg, k4):
    arms = [expand(cfg, a) for a in k4['arms']]
    return all(os.path.exists(work(cfg, 'runs', run_name('our', a, k4['seed']), 'emb', f'{a}_k{k}', 'probe_mean_base',
                                   '_skipped.json')) for k in k4['ks'] for a in arms)


def main():
    ap = base_parser(__doc__)
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--only_k4', action='store_true')
    ap.add_argument('--no_k4', action='store_true')
    a = ap.parse_args()
    cfg = load_config(a.config)
    log = get_logger('run_plan', cfg)
    plan = cfg['plan']
    jobs = [] if a.only_k4 else [(bb, expand(cfg, arm), int(seed)) for bb, arm, seed in plan['jobs']]
    todo = [j for j in jobs if not job_done(cfg, *j)]
    for j in jobs:
        log.info(f"{'done ' if j not in todo else 'TODO '} {run_name(*j)}")
    k4 = plan.get('k4')
    want_k4 = bool(k4) and not a.no_k4 and not k4_done(cfg, k4)
    deps = [('our', expand(cfg, x), int(k4['seed'])) for x in k4['arms']] if k4 else []
    log.info(f"fixed-visit analysis: {'TODO' if want_k4 else 'done/skipped'} (needs {[run_name(*d) for d in deps]})")
    if a.dry_run:
        return
    groups = plan['gpu_groups']
    q = list(todo)
    lock = threading.Lock()
    failed, k4_state = [], {'taken': False}

    def run(cmd, env_extra, label):
        env = dict(os.environ, PY=sys.executable, **env_extra)
        t0 = time.time()
        log.info(f'start {label} on GPUs "{env_extra.get("GPUS", env_extra.get("GPU", ""))}"')
        r = subprocess.run(cmd, cwd=PKG_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        msg = f'{label}: exit {r.returncode} after {(time.time()-t0)/3600:.2f} h'
        (log.info if r.returncode == 0 else log.error)(msg)
        if r.returncode != 0:
            with lock:
                failed.append(label)

    def worker(g):
        while True:
            with lock:
                job = q.pop(0) if q else None
            if job is not None:
                run(['bash', 'scripts/run_arm.sh', cfg['_config_path'], *map(str, job)], {'GPUS': g}, run_name(*job))
                continue
            if not want_k4:
                return
            with lock:
                if k4_state['taken']:
                    return
                k4_state['taken'] = True
            while not all(job_done(cfg, *d) for d in deps):
                if any(run_name(*d) in failed for d in deps):
                    log.error('fixed-visit analysis skipped: a required run failed')
                    return
                time.sleep(60)
            run(['bash', 'scripts/run_k4.sh', cfg['_config_path'], str(k4['seed']), ' '.join(map(str, k4['ks'])),
                 ' '.join(expand(cfg, x) for x in k4['arms'])], {'GPU': g.split(',')[0]}, 'K4')
            return

    th = [threading.Thread(target=worker, args=(g,), daemon=True) for g in groups]
    for t in th:
        t.start()
    for t in th:
        t.join()
    log.info(f'plan finished; failed: {failed or "none"}  (per-job logs: {work(cfg, "logs", "scripts")})')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
