#!/usr/bin/env bash
# CPU part of the pipeline, in stages:
#   prep    1 preprocessing (CSV -> events)          split   2 patient split (fixed once)
#   vocab   3 atomic vocab + atomic token store
#   tok     4–6 tokenizer training: corpus, merges, assembly (main = Anam+Guro, overlap = 3 sites)
#   stores  7 token stores of every arm              tasks   8 downstream samples
#   caches  9 downstream caches                      report  vocab overlap + compression tables
# Usage:
#   bash scripts/run_data.sh configs/default.yaml                 # all stages
#   FROM=tok bash scripts/run_data.sh configs/default.yaml        # from tokenizer training on
#   ONLY="tok stores" bash scripts/run_data.sh configs/default.yaml
# Finished stages are skipped on a re-run (marker <work_root>/.done/<stage>); FORCE=1 re-runs them.
# Output: work_root / result_root of the config; this script's log: <log_root>/scripts/run_data_<time>.log
set -euo pipefail
CFG=$(readlink -f "${1:-configs/default.yaml}")
PY=${PY:-python}
cd "$(dirname "$0")/.."
get() { $PY -m kumc_ehr.paths --config "$CFG" --get "$1"; }
LOG=$(get log_root)/scripts; mkdir -p "$LOG"
exec > >(tee -a "$LOG/run_data_$(date +%Y%m%d_%H%M%S).log") 2>&1
TMP=$(get tmp_root); [ -n "$TMP" ] && { mkdir -p "$TMP"; export TMPDIR=$TMP; }
cfgval() { $PY -c "from kumc_ehr.common import load_config as L; c = L('$CFG'); print($1)"; }   # merged config
TAUS=$(cfgval "' '.join(map(str, c['tokenizer']['taus']))")
RTAU=$(cfgval "c['tokenizer']['random_match_tau']")
STAGES="prep split vocab tok stores tasks caches report"
FROM=${FROM:-prep}; ONLY=${ONLY:-}
DONE=$(get work_root)/.done; mkdir -p "$DONE"
selected() {   # listed in ONLY, or at/after FROM
  if [ -n "$ONLY" ]; then [[ " $ONLY " == *" $1 "* ]]; return; fi
  local on=0; for s in $STAGES; do [ "$s" = "$FROM" ] && on=1; [ "$s" = "$1" ] && return $((1 - on)); done; return 1
}
run_stage() {  # selected and (not finished yet, or FORCE=1)
  selected "$1" || return 1
  if [ -f "$DONE/$1" ] && [ -z "${FORCE:-}" ]; then echo "[skip] stage $1 already done ($(cat "$DONE/$1"))"; return 1; fi
  return 0
}
mark() { date '+%F %T' > "$DONE/$1"; }
step() { echo "[$(date '+%F %T')] $*"; }
ARMS=""; for T in $TAUS; do ARMS="$ARMS ehr_tau$T bpe_m$T"; done; ARMS="$ARMS random_m$RTAU"

$PY -m kumc_ehr.paths --config "$CFG" --create
if run_stage prep;  then step "1 preprocess"; $PY -m kumc_ehr.preprocess --config "$CFG"; mark prep; fi
if run_stage split; then
  if [ -f "$(get work_root)/splits.parquet" ]; then step "2 split exists (kept)"; else step "2 split"; $PY -m kumc_ehr.split --config "$CFG"; fi
  mark split
fi
if run_stage vocab; then step "3 atomic vocab + store"; $PY -m kumc_ehr.store vocab --config "$CFG"; $PY -m kumc_ehr.store atomic --config "$CFG"; mark vocab; fi
if run_stage tok; then
  for SET in main overlap; do
    step "4 corpus ($SET)";   $PY -m kumc_ehr.merges corpus   --config "$CFG" --set $SET
    step "5 merges ($SET)";   $PY -m kumc_ehr.merges train    --config "$CFG" --set $SET
    step "6 assemble ($SET)"; $PY -m kumc_ehr.merges assemble --config "$CFG" --set $SET
  done
  mark tok
fi
if run_stage stores; then for A in $ARMS; do step "7 store $A"; $PY -m kumc_ehr.store arm --arm $A --config "$CFG"; done; mark stores; fi
if run_stage tasks;  then step "8 tasks"; $PY -m kumc_ehr.tasks --config "$CFG"; mark tasks; fi
if run_stage caches; then
  # derived caches (GPT-2 / LLaMA3 *_dec, *_k<k>) are rebuilt on demand from these -> drop stale ones
  WORK=$(get work_root)
  rm -rf "${WORK:?}"/cache/*_dec "${WORK:?}"/cache/*_k[0-9]*
  ls "$(get run_root)"/*/emb/*/.probes_done >/dev/null 2>&1 && echo "[warn] caches rebuilt: existing embeddings/probes under run_root are from the old caches; delete <run_root>/*/emb to redo them"
  for A in atomic $ARMS; do step "9 cache $A"; $PY -m kumc_ehr.cache --config "$CFG" --arm $A; done; mark caches; fi
if run_stage report; then
  step "report: vocab overlap / compression"
  $PY -m kumc_ehr.analysis overlap --config "$CFG"
  $PY -m kumc_ehr.analysis compression --config "$CFG"
  mark report
fi
step "done"
