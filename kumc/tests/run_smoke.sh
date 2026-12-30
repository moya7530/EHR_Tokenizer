#!/usr/bin/env bash
# End-to-end smoke test on synthetic KUMC-format CSVs (CPU).
# SMOKE_JOBS=5 runs five of the ten small training jobs at the same time (about 4 cores each).
# Usage: bash tests/run_smoke.sh [workdir]
#        LAYOUT=original bash tests/run_smoke.sh [workdir]   # original CDM layout (KUMC_<SITE>/, period files, day dates)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
D=${1:-$PWD/smoke_test}          # default: <package>/smoke_test (git-ignored); /tmp may be small
mkdir -p "$D"
if [ "${LAYOUT:-export}" = original ]; then
  $PY tests/make_synthetic.py "$D/raw_export" --patients 400
  $PY tests/to_original_layout.py "$D/raw_export" "$D/raw"
else
  $PY tests/make_synthetic.py "$D/raw" --patients 400
fi
$PY - "$D" <<'EOF'
import os, sys, yaml
d = sys.argv[1]
c = yaml.safe_load(open('configs/default.yaml'))
c['paths'].update(raw_root=f'{d}/raw', work_root=f'{d}/work', run_root=f'{d}/runs', result_root=f'{d}/results',
                  log_root=f'{d}/logs', tmp_root=None, concept_csv=None)
c['preprocess'].update(n_shards=4, workers=4, chunksize=100000)
c['tokenizer'].update(taus=[5, 20, 50], main_tau=20, random_match_tau=5, atomic_min_count=1)
c['tasks_file'] = f'{d}/tasks.yaml'
c['pretrain'].update(max_steps=20, eval_steps=10, save_steps=10, eval_size=50, num_workers=2, batch_size=8, eval_batch_size=8,
                    save_total_limit=1, save_only_model=True)
c['probe']['n_boot'] = 50
c['plan'] = {'gpu_groups': [''] * int(os.environ.get('SMOKE_JOBS', '1')),   # CPU
             'jobs': [['our', 'atomic', 42], ['our', 'ehr_tau{main}', 42], ['our', 'bpe_m{main}', 42],
                      ['gpt', 'atomic', 42], ['our', 'atomic', 1],
                      ['cehr', 'atomic', 42], ['cehr', 'ehr_tau{main}', 42],
                      ['llama', 'atomic', 42], ['llama', 'ehr_tau{main}', 42], ['our', 'ehr_tau5', 42]],
             'k4': {'seed': 42, 'ks': [1, 2], 'arms': ['atomic', 'ehr_tau{main}', 'bpe_m{main}']},
             'compare': [x for x in c['plan']['compare'] if x['name'] != 'our_tau'] + [
                 {'name': 'our_tau', 'backbone': 'our', 'ref': 'element', 'require_any': ['tau5'],
                  'probes': ['probe_mean_selected', 'probe_mean_lr'],
                  'arms': {'element': 'atomic', 'tau20': 'ehr_tau{main}', 'tau5': 'ehr_tau5'}}]}
c['label_fraction'].update(fracs=[0.5], draws=1)
c['probe']['settings']['lr'].update(Cs=[0.01, 1.0], max_iter=100)
c['fewshot'].update(ks=[2, 4, 8], draws=2, Cs=[0.01, 1.0])
c['revstats']['brier'].update(n_boot=100, fine_bins=5)
c['revstats']['ngram'].update(max_samples=2000, workers=4)
c['revstats']['orderinfo'].update(max_patients=300)
yaml.safe_dump(c, open(f'{d}/smoke.yaml', 'w'), sort_keys=False)
t = yaml.safe_load(open('configs/tasks_kumc.yaml')); t['min_train_pos'] = 5
yaml.safe_dump(t, open(f'{d}/tasks.yaml', 'w'), sort_keys=False)
EOF
C=$D/smoke.yaml
export CUDA_VISIBLE_DEVICES=""
PY=$PY bash scripts/run_all.sh "$C"
$PY -m kumc_ehr.analysis topk --config "$C" --k 5
for p in "$D/work/store" "$D/runs/our_atomic_s42/final" "$D/runs/our_atomic_s42/emb/atomic/probe_mean_base_short" \
         "$D/runs/gpt_atomic_s42/emb/atomic_dec/.probes_done" "$D/results/compare/our_main__probe_mean_selected.json" \
         "$D/results/compare/cehr_main__probe_mean_selected.json" "$D/results/compare/llama_main__probe_mean_selected.json" \
         "$D/results/compare/k4" "$D/results/analysis/k2_task_catalog.csv" "$D/results/summary.md" \
         "$D/logs/scripts" "$D/logs/tensorboard"; do [ -e "$p" ] || { echo "MISSING OUTPUT $p"; exit 1; }; done
echo "--- re-run (everything must be skipped)"
PY=$PY bash scripts/run_all.sh "$C" | grep -E "skip|done |TODO" | head -20
echo "--- alternative evaluation sensitivity (run_arm.sh ran it for seed 42; by hand: internal added)"
GPU= PY=$PY EVAL_SETS="external internal" bash scripts/run_ms_probe.sh "$C" our 42 "atomic ehr_tau20"
$PY -m kumc_ehr.report --config "$C" > /dev/null
for p in "$D/work/cache/atomic_oldest/meta.json" "$D/work/cache/atomic_dec_oldest/meta.json" \
         "$D/runs/our_atomic_s42/emb/atomic/probe_cls_ms/_skipped.json" "$D/runs/our_atomic_s1/emb/atomic/.probes_done" \
         "$D/runs/our_atomic_s42/emb/atomic_oldest/probe_mean_selected_internal/_skipped.json" \
         "$D/results/compare/our_main_ms_recent__probe_cls_ms.json" "$D/results/compare/our_main_ms_oldest__probe_cls_ms.json" \
         "$D/results/compare/our_main_ms_oldest__probe_mean_selected.json" "$D/results/compare/our_main_ms_oldest__probe_cls_ms_internal.json" \
         "$D/results/compare/llama_main_ms_oldest__probe_cls_ms.json" "$D/results/compare/cehr_main_ms_recent__probe_cls_ms.json"; do
  [ -e "$p" ] || { echo "MISSING OUTPUT $p"; exit 1; }; done
[ ! -e "$D/runs/our_atomic_s1/emb/atomic_oldest" ] || { echo "ms sensitivity ran for seed 1 (plan.ms_sensitivity.seeds = [42])"; exit 1; }
grep -q "our_main_ms_oldest" "$D/results/summary.md" || { echo "summary.md lacks the ms comparisons"; exit 1; }
echo "--- run_probes.sh (new probes for finished runs, count baseline, few-shot, token statistics, report)"
GPUS=cpu PY=$PY BASELINE_WORKERS=2 bash scripts/run_probes.sh "$C" > /dev/null
for p in "$D/runs/gpt_atomic_s42/emb/atomic_dec/probe_mean_selected_short/_skipped.json" \
         "$D/runs/cehr_atomic_s42/emb/atomic/probe_cls_selected/_skipped.json" \
         "$D/runs/baseline_counts/probe_counts_lr/_skipped.json" "$D/runs/baseline_counts/probe_counts_lr_internal/_skipped.json" \
         "$D/results/analysis/tokstats.csv" "$D/results/compare/cehr_main__probe_cls_selected.json" \
         "$D/results/compare/llama_main__probe_mean_selected_short.json" "$D/results/compare/our_main__probe_mean_selected__s42.json"; do
  [ -e "$p" ] || { echo "MISSING OUTPUT $p"; exit 1; }; done
grep -q "AUROC shortfall removed" "$D/results/summary.md" || { echo "summary.md lacks the AUROC / relative table"; exit 1; }
grep -q "| counts |" "$D/results/summary.md" || { echo "summary.md lacks the count baseline"; exit 1; }
for p in "$D/runs/our_atomic_s42/emb/atomic/probe_concat_selected_internal/_skipped.json" \
         "$D/runs/gpt_atomic_s42/emb/atomic_dec/probe_cls_lr/_skipped.json" \
         "$D/runs/our_ehr_tau20_s42/emb/ehr_tau20/probe_mean_selected_frac0.5_d0/_skipped.json" \
         "$D/runs/our_atomic_s42/emb/atomic/fewshot_lr/results.json" "$D/results/compare/our_tau__probe_mean_lr.json" \
         "$D/results/compare/our_main__probe_mean_selected_frac0.5.json" "$D/results/compare/llama_main__probe_concat_lr.json"; do
  [ -e "$p" ] || { echo "MISSING OUTPUT $p"; exit 1; }; done
[ ! -e "$D/runs/our_ehr_tau5_s42/emb/ehr_tau5_oldest" ] || { echo "ms sensitivity ran for a tau-sensitivity arm"; exit 1; }
for h in "Probe choice on validation" "Label efficiency" "Few-shot" "our_tau · probe_mean_lr"; do
  grep -q "$h" "$D/results/summary.md" || { echo "summary.md lacks: $h"; exit 1; }; done
for p in "$D/results/analysis/brier/our_main__probe_mean_selected.csv" "$D/results/analysis/brier/our_main__probe_mean_selected_own.csv" \
         "$D/results/analysis/brier/llama_main__probe_mean_selected_internal.csv" "$D/results/analysis/table2_ngram.csv" \
         "$D/results/analysis/flops.csv" "$D/results/analysis/orderinfo.csv" "$D/results/analysis/taskwise.csv"; do
  [ -e "$p" ] || { echo "MISSING OUTPUT $p"; exit 1; }; done
for p in "$D/runs/llama_atomic_s42/emb/atomic_dec/probe_mean_selected_frac0.5_d0_transfer/_skipped.json" \
         "$D/runs/cehr_atomic_s42/emb/atomic/fewshot_lr_internal/results.json" \
         "$D/results/compare/cehr_main__probe_mean_selected_frac0.5_internal.json"; do        # 
  [ -e "$p" ] || { echo "MISSING OUTPUT $p"; exit 1; }; done
grep -q "Label-efficiency summary" "$D/results/summary.md" || { echo "summary.md lacks: Label-efficiency summary"; exit 1; }
for h in "Per-task consistency" "Brier robustness" "Table II" "Encoding cost" "Timestamps inside" "Figure data"; do
  grep -q "$h" "$D/results/summary.md" || { echo "summary.md lacks: $h"; exit 1; }; done
grep -q "Comparisons that failed" "$D/results/summary.md" && { echo "a comparison failed (see $D/logs/report_*.log)"; exit 1; }
echo "SMOKE TEST PASSED ($D)"
