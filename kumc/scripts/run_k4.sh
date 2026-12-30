#!/usr/bin/env bash
# Fixed number of most recent visits k, same samples for every k and arm (patients
# with fewer than k visits keep all of theirs); the probe is retrained for every k. Uses the existing
# pretrained runs (our backbone) — no extra pretraining.
# Usage: GPU=0 bash scripts/run_k4.sh configs/default.yaml 42 "1 2 3 5 10" "atomic ehr_tau5000 bpe_m5000"
# Output: <result_root>/compare/k4/k<k>_<setting>_s<seed>.{json,csv}; log: <log_root>/scripts/run_k4_<time>.log
set -euo pipefail
CFG=$(readlink -f "$1"); SEED=${2:-42}; KS=${3:-"1 2 3 5 10"}; ARMS=${4:-"atomic ehr_tau5000 bpe_m5000"}
PY=${PY:-python}; GPU=${GPU-0}   # empty = CPU
cd "$(dirname "$0")/.."
get() { $PY -m kumc_ehr.paths --config "$CFG" --get "$1"; }
LOG=$(get log_root)/scripts; mkdir -p "$LOG"
exec > >(tee -a "$LOG/run_k4_$(date +%Y%m%d_%H%M%S).log") 2>&1
TMP=$(get tmp_root); [ -n "$TMP" ] && { mkdir -p "$TMP"; export TMPDIR=$TMP; }
WORK=$(get work_root); RUNS=$(get run_root); RES=$(get result_root)
for K in $KS; do
  for A in $ARMS; do
    [ -f "$WORK/cache/${A}_k$K/meta.json" ] || $PY -m kumc_ehr.cache --config "$CFG" --arm "$A" --last_k_visits "$K"
    RUN=$RUNS/our_${A}_s$SEED
    CUDA_VISIBLE_DEVICES=$GPU $PY -m kumc_ehr.extract --config "$CFG" --run "$RUN" --arm "$A" --cache_name "${A}_k$K" --device cuda:0
    for S in selected base; do
      CUDA_VISIBLE_DEVICES=$GPU $PY -m kumc_ehr.probe --config "$CFG" --emb "$RUN/emb/${A}_k$K" --setting $S --device cuda:0 --eval_sets external
    done
  done
  REF=$(echo $ARMS | cut -d' ' -f1)
  for S in selected base; do
    R=""; for A in $ARMS; do R="$R $A=$RUNS/our_${A}_s$SEED/emb/${A}_k$K"; done
    CUDA_VISIBLE_DEVICES=$GPU $PY -m kumc_ehr.compare --config "$CFG" --probe probe_mean_$S --ref $REF --runs $R \
        --out "$RES/compare/k4/k${K}_${S}_s$SEED.json"
  done
done
$PY -m kumc_ehr.analysis compression --config "$CFG"     # truncation rate of every k cache
