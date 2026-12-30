#!/usr/bin/env bash
# Fill in missing probes / analyses of finished runs, without pretraining or re-extracting.
#   1. probes: scripts/run_arm.sh for every finished run whose own job is complete (.probes_done) and not running
#      in another run_arm.sh; run_arm.sh skips every probe that is newer than the embeddings, so only missing
#      probes run (untruncated subset for every backbone, CLS / last-token pooling; missing
#      alternative sensitivity of the ms_sensitivity seeds is filled in as well). One job per GPU in GPUS.
#      + concat pooling, logistic-regression probes, label-fraction probes (config label_fraction)
#      + matched-negative sets (CPU, once for every arm: python -m kumc_ehr.matched; MATCHED_WORKERS=8) before
#      the probe jobs, the probe retrained on them (<main probe>_matched) and the untruncated subset with the main probe
#   2. count baseline (CPU, no pretraining): python -m kumc_ehr.baseline   (skipped when done; BASELINE=0 skips)
#   2b. few-shot (CPU): python -m kumc_ehr.fewshot per finished run of config fewshot.backbones
#       (skipped when done; FEWSHOT=0 skips; FEWSHOT_WORKERS=16 processes; log <log_root>/fewshot.log)
#   3. token statistics (CPU): python -m kumc_ehr.analysis tokstats
#   4. report
# Safe while pretraining runs on the same GPUs (probes need ~1-3 GB of GPU memory each).
#
# Usage: GPUS="0 1 2 3" bash scripts/run_probes.sh configs/local.yaml      (GPUS="cpu" = CPU only; GPUS=0,1,2,3 also works)
#        BASELINE_WORKERS=8 (count-baseline processes; ~1-2 GB RAM each)
# Log:   <log_root>/run_probes_<time>.log
set -euo pipefail
CFG=$(readlink -f "$1")
PY=${PY:-python}; GPUS=${GPUS:-0}
GPUS=${GPUS//,/ }          # GPUS=2,3 (no quotes needed) = GPUS="2 3"
cd "$(dirname "$0")/.."
get() { $PY -m kumc_ehr.paths --config "$CFG" --get "$1"; }
LOG=$(get log_root); mkdir -p "$LOG"
exec > >(tee -a "$LOG/run_probes_$(date +%Y%m%d_%H%M%S).log") 2>&1
step() { echo "[$(date '+%F %T')] $*"; }
RUNS=$(get run_root)

# finished, complete runs: "<bb> <arm> <seed> <tag>"
Q=$LOG/run_probes_queue_$$.txt
$PY - "$CFG" > "$Q" <<'EOF'
import glob, json, os, sys
from kumc_ehr.common import cache_name, load_config, work
cfg = load_config(sys.argv[1])
for m in sorted(glob.glob(work(cfg, 'runs', '*', 'final', 'meta.json'))):
    r = json.load(open(m))
    d = os.path.dirname(os.path.dirname(m))
    pre = f"{r['backbone']}_{r['arm']}_s{r['seed']}"
    name = os.path.basename(d)
    if name.startswith(pre) and os.path.exists(os.path.join(d, 'emb', cache_name(r['backbone'], r['arm']), '.probes_done')):
        print(r['backbone'], r['arm'], r['seed'], name[len(pre):] or '-')
EOF
step "probes for finished runs (GPUs: $GPUS):"; awk '{print "  "$1" "$2" s"$3($4=="-"?"":$4)}' "$Q"

# matched-negative sets (train and test, every task; shared by every arm and backbone) before the GPU jobs
step "matched-negative sets (CPU; up-to-date sets are skipped)"
nice -n 10 $PY -m kumc_ehr.matched --config "$CFG" --workers "${MATCHED_WORKERS:-8}" > "$LOG/matched_sets.log" 2>&1 \
  && step "  done ($(tail -n1 "$LOG/matched_sets.log"))" || step "  FAILED ($LOG/matched_sets.log)"

next_job() { ( flock 9; head -n1 "$Q"; sed -i 1d "$Q" ) 9>"$Q.lock"; }
run_job() {
  local g=$1 bb=$2 arm=$3 seed=$4 tag=$5
  [ "$tag" = - ] && tag=
  if pgrep -f "scripts/run_arm.sh .* $bb $arm $seed\$" >/dev/null; then
    step "  [skip] $bb $arm s$seed$tag: its own run_arm.sh is running"; return; fi
  step "  GPU $g: $bb $arm s$seed$tag"
  GPUS=${g/cpu/} TAG=$tag PY=$PY bash scripts/run_arm.sh "$CFG" "$bb" "$arm" "$seed" >/dev/null 2>&1 \
    && step "  done: $bb $arm s$seed$tag" || step "  FAILED: $bb $arm s$seed$tag ($LOG/scripts/run_arm_${bb}_${arm}_s${seed}${tag}_*.log)"
}
pids=()
for g in $GPUS; do
  ( while j=$(next_job) && [ -n "$j" ]; do run_job "$g" $j; done ) &
  pids+=($!)
done
wait "${pids[@]}"          # (a bare wait would also wait for the log's tee)
rm -f "$Q" "$Q.lock"

if [ "${BASELINE:-1}" = 1 ]; then
  if [ -f "$RUNS/baseline_counts/meta.json" ]; then step "count baseline: done ($RUNS/baseline_counts)"
  else step "count baseline (CPU)"
    nice -n 10 $PY -m kumc_ehr.baseline --config "$CFG" --workers "${BASELINE_WORKERS:-8}" > "$LOG/baseline_counts.log" 2>&1 \
      && step "  done" || step "  FAILED ($LOG/baseline_counts.log)"
  fi
fi
# few-shot (CPU) for the finished runs of config fewshot.backbones (skipped when done)
if [ "${FEWSHOT:-1}" = 1 ]; then
  FS=$($PY - "$CFG" <<'EOF'
import glob, json, os, sys
from kumc_ehr.common import cache_name, load_config, work
cfg = load_config(sys.argv[1])
bbs = (cfg.get('fewshot') or {}).get('backbones') or []
for m in sorted(glob.glob(work(cfg, 'runs', '*', 'final', 'meta.json'))):
    r = json.load(open(m))
    e = os.path.join(os.path.dirname(os.path.dirname(m)), 'emb', cache_name(r['backbone'], r['arm']))
    if r['backbone'] in bbs and os.path.exists(os.path.join(e, '.probes_done')):
        print(e)
EOF
  )
  step "few-shot (CPU): $(echo $FS | wc -w) runs"
  for E in $FS; do
    nice -n 10 $PY -m kumc_ehr.fewshot --config "$CFG" --emb "$E" --workers "${FEWSHOT_WORKERS:-16}" >> "$LOG/fewshot.log" 2>&1 \
      && step "  done: $E" || step "  FAILED: $E ($LOG/fewshot.log)"
  done
fi
step "token statistics (CPU)"
nice -n 10 $PY -m kumc_ehr.analysis tokstats --config "$CFG" > "$LOG/tokstats.log" 2>&1 && step "  done" || step "  FAILED ($LOG/tokstats.log)"

step "report"
G1=$(echo "$GPUS" | awk '{print $1}'); RG=$(echo $GPUS | tr ' ' '\n' | { grep -v cpu || true; } | paste -sd, -)   # comparisons in parallel on every GPU
CUDA_VISIBLE_DEVICES=${G1/cpu/} $PY -m kumc_ehr.report --config "$CFG" ${RG:+--gpus $RG}
step "done -> $(get result_root)/summary.md"
