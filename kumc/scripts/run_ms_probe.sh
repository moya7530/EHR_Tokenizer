#!/usr/bin/env bash
# Alternative evaluation sensitivity for FINISHED runs (no pretraining). Two factors:
#   probe : current (mean pooling, setting selected)  vs  alternative (setting ms: CLS / last token, 1:1
#           undersampling, plain Linear, Adam 1e-4, batch 64, early stopping on val AUROC)
#   input : most recent 512 tokens (current)  vs  first 512 tokens (alternative code; cache <cache>_oldest)
# The fourth cell (current probe x recent input) is the plan's own probe_mean_selected.
# scripts/run_arm.sh calls this for the seeds in config plan.ms_sensitivity.seeds (default 42) after its probes;
# run it by hand for runs that finished before. Comparisons: python -m kumc_ehr.report
# (<name>_ms_recent__probe_cls_ms, <name>_ms_oldest__probe_cls_ms, <name>_ms_oldest__probe_mean_selected).
#
# Usage: GPU=0 bash scripts/run_ms_probe.sh configs/local.yaml <backbone> <seed> "<arm> [<arm> ...]"
#        e.g. GPU=0 bash scripts/run_ms_probe.sh configs/local.yaml our 42 "atomic ehr_tau5000 bpe_m5000"
#        eval sets = config plan.ms_sensitivity.eval_sets (default external); EVAL_SETS="..." overrides
#        GPU= (empty) runs on CPU. Finished steps are skipped on a re-run.
# Output: <run>/emb/<cache>/probe_cls_ms*/ (gpt/llama: last token), <run>/emb/<cache>_oldest/{probe_cls_ms*,probe_mean_selected*}/
set -euo pipefail
CFG=$(readlink -f "$1"); BB=$2; SEED=$3; ARMS=$4
PY=${PY:-python}; GPU=${GPU-0}
cd "$(dirname "$0")/.."
get() { $PY -m kumc_ehr.paths --config "$CFG" --get "$1"; }
LOG=$(get log_root)/scripts; mkdir -p "$LOG"
exec > >(tee -a "$LOG/run_ms_probe_${BB}_s${SEED}_$(date +%Y%m%d_%H%M%S).log") 2>&1
TMP=$(get tmp_root); [ -n "$TMP" ] && { mkdir -p "$TMP"; export TMPDIR=$TMP; }
WORK=$(get work_root); RUNS=$(get run_root)
EVAL_SETS=${EVAL_SETS:-$($PY -c "import sys; from kumc_ehr.common import load_config
print(' '.join((load_config(sys.argv[1])['plan'].get('ms_sensitivity') or {}).get('eval_sets') or ['external']))" "$CFG")}
DEC=""; SUF=""; case "$BB" in gpt|llama) DEC=--decoder; SUF=_dec ;; esac
DEV=cuda:0; [ -z "$GPU" ] && DEV=cpu
echo "[$(date '+%F %T')] alternative evaluation sensitivity: $BB s$SEED arms [$ARMS] eval sets [$EVAL_SETS] GPU '${GPU}'"

probed() {   # probed <emb dir> <probe dir base>: every requested eval set finished (probe writes _skipped.json last)
  local s; for n in $EVAL_SETS; do s=""; [ "$n" = external ] || s=_$n
    [ -f "$1/$2$s/_skipped.json" ] || return 1; done
}
for A in $ARMS; do
  RUN=$RUNS/${BB}_${A}_s$SEED; C=$A$SUF; CO=${C}_oldest
  [ -f "$RUN/emb/$C/meta.json" ] || { echo "missing $RUN/emb/$C — finish the job ($BB $A $SEED) first"; exit 1; }
  mkdir -p "$WORK/cache"
  ( flock 9; [ -f "$WORK/cache/$CO/meta.json" ] || $PY -m kumc_ehr.cache --config "$CFG" --arm "$A" $DEC --truncate oldest ) \
      9>"$WORK/cache/.$CO.lock"
  [ -f "$RUN/emb/$CO/meta.json" ] || \
    CUDA_VISIBLE_DEVICES=$GPU $PY -m kumc_ehr.extract --config "$CFG" --run "$RUN" --arm "$A" --cache_name "$CO" --device $DEV
  for E in $C $CO; do
    probed "$RUN/emb/$E" probe_cls_ms || \
      CUDA_VISIBLE_DEVICES=$GPU $PY -m kumc_ehr.probe --config "$CFG" --emb "$RUN/emb/$E" --setting ms --eval_sets $EVAL_SETS --device $DEV
  done
  probed "$RUN/emb/$CO" probe_mean_selected || \
    CUDA_VISIBLE_DEVICES=$GPU $PY -m kumc_ehr.probe --config "$CFG" --emb "$RUN/emb/$CO" --setting selected --eval_sets $EVAL_SETS --device $DEV
done
echo "[$(date '+%F %T')] done: $BB s$SEED [$ARMS]  (comparisons: python -m kumc_ehr.report --config $CFG)"
