#!/usr/bin/env bash
# compression-matched BPE (arm bpe_c<main_tau>)
#   1. merges compmatch : per merge domain, the shortest BPE prefix whose token count on the merge corpus is <= that of
#                         ehr_tau<main_tau> (BPE trained further when needed) -> <work>/vocab/bpe_c<t>, <work>/merges/main/compmatch.json
#   2. store + cache    : python -m kumc_ehr.store arm / python -m kumc_ehr.cache (CPU)
#   3. run_arm.sh       : pretraining -> embeddings -> every probe (incl. label fraction) for each seed in SEEDS
#   4. few-shot (CPU) for those runs, then the report (comparisons our_bpec, our_ehr_vs_bpec; Table II gets the arm)
# Finished steps are skipped, so the script can be re-run after an interruption.
# Usage: GPUS=2,3 SEEDS=42 bash scripts/run_bpec.sh configs/local.yaml          (SEEDS="42 1 2" for three seeds)
#        STOP_AFTER=vocab bash scripts/run_bpec.sh C   (steps 1-2 only, CPU: check compmatch.json first)
# Log: <log_root>/run_bpec_<time>.log
set -euo pipefail
CFG=$(readlink -f "$1")
PY=${PY:-python}; GPUS=${GPUS-0,1}; SEEDS=${SEEDS:-42}; STOP_AFTER=${STOP_AFTER:-}
cd "$(dirname "$0")/.."
get() { $PY -m kumc_ehr.paths --config "$CFG" --get "$1"; }
LOG=$(get log_root); mkdir -p "$LOG"
exec > >(tee -a "$LOG/run_bpec_$(date +%Y%m%d_%H%M%S).log") 2>&1
step() { echo "[$(date '+%F %T')] $*"; }
WORK=$(get work_root)
T=$($PY -c "import sys; from kumc_ehr.common import load_config; print(load_config(sys.argv[1])['tokenizer']['main_tau'])" "$CFG")
ARM=bpe_c$T
step "compression-matched BPE: $ARM (GPUs $GPUS, seeds $SEEDS)"

if [ -f "$WORK/vocab/$ARM/meta.json" ] && [ -f "$WORK/merges/main/compmatch.json" ]; then step "1 compmatch: done"
else step "1 compmatch (CPU)"; $PY -m kumc_ehr.merges compmatch --config "$CFG"; fi
$PY - "$WORK/merges/main/compmatch.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
print('   domain        EHR merges  BPE merges  EHR tokens   BPE tokens   reached')
for r in c['domains']:
    print(f"   {r['domain']:<12} {r['ehr_merges']:>10} {r['bpe_merges']:>11} {r['ehr_tokens']:>11} {r['bpe_tokens']:>12}   {r['reached']}")
t = c['total']
print(f"   total        {t['ehr_merges']:>10} {t['bpe_merges']:>11} {t['ehr_tokens']:>11} {t['bpe_tokens']:>12}   "
      f"(merge corpus tokens {t['corpus_tokens']})")
EOF
if [ -f "$WORK/store/$ARM/offsets.npy" ] && [ "$WORK/store/$ARM/offsets.npy" -nt "$WORK/vocab/$ARM/meta.json" ]; then step "2 store: done"
else step "2 store $ARM (CPU)"; $PY -m kumc_ehr.store arm --arm "$ARM" --config "$CFG"; fi
if [ -f "$WORK/cache/$ARM/meta.json" ] && [ "$WORK/cache/$ARM/meta.json" -nt "$WORK/store/$ARM/offsets.npy" ]; then step "2 cache: done"
else step "2 cache $ARM (CPU)"; $PY -m kumc_ehr.cache --config "$CFG" --arm "$ARM"; fi
[ "$STOP_AFTER" = vocab ] && { step "stop after vocab/store/cache (STOP_AFTER=vocab)"; exit 0; }

RUNS=$(get run_root)
for S in $SEEDS; do
  step "3 run_arm our $ARM s$S (GPUs $GPUS; log <log_root>/scripts/run_arm_our_${ARM}_s${S}_*.log)"
  GPUS=$GPUS PY=$PY bash scripts/run_arm.sh "$CFG" our "$ARM" "$S" > /dev/null 2>&1 \
    && step "  done" || { step "  FAILED: see $LOG/scripts/run_arm_our_${ARM}_s${S}_*.log"; exit 1; }
  if [ "${FEWSHOT:-1}" = 1 ]; then
    step "4 few-shot (CPU) our $ARM s$S"
    nice -n 10 $PY -m kumc_ehr.fewshot --config "$CFG" --emb "$RUNS/our_${ARM}_s$S/emb/$ARM" --workers "${FEWSHOT_WORKERS:-16}" \
      >> "$LOG/fewshot.log" 2>&1 && step "  done" || step "  FAILED ($LOG/fewshot.log)"
  fi
done
if [ "${REPORT:-1}" = 1 ]; then
  step "report"
  G1=$(echo "$GPUS" | cut -d, -f1)
  CUDA_VISIBLE_DEVICES=$G1 $PY -m kumc_ehr.report --config "$CFG" ${GPUS:+--gpus $GPUS} > /dev/null
  step "done -> $(get result_root)/summary.md"
fi
