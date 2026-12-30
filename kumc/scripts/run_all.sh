#!/usr/bin/env bash
# One command for the whole KUMC pipeline:
#   1. data + tokenizers (CPU): preprocessing, split, atomic vocab, tokenizer training, token stores,
#      tasks, caches, vocab overlap            (scripts/run_data.sh; finished stages are skipped)
#   2. integrity checks                     (tests/check_pipeline.py; stops here on failure)
#   3. GPU plan (config `plan`): pretraining -> embeddings -> probes per job, fixed-visit analysis  (kumc_ehr.run_plan)
#   4. report: comparisons and analyses -> <result_root>/summary.md  (kumc_ehr.report)
# Re-running continues where it stopped. Usage:
#   bash scripts/run_all.sh configs/local.yaml
#   SKIP_GPU=1 bash scripts/run_all.sh configs/local.yaml      # stop after step 2
# Logs: <log_root>/scripts/run_all_<time>.log (+ per-step logs)
set -euo pipefail
CFG=$(readlink -f "${1:-configs/default.yaml}")
PY=${PY:-python}
cd "$(dirname "$0")/.."
LOG=$($PY -m kumc_ehr.paths --config "$CFG" --get log_root)/scripts; mkdir -p "$LOG"
exec > >(tee -a "$LOG/run_all_$(date +%Y%m%d_%H%M%S).log") 2>&1
step() { echo; echo "######## [$(date '+%F %T')] $*"; }

step "0 paths";            $PY -m kumc_ehr.paths --config "$CFG" --create
step "1 data + tokenizers"; PY=$PY bash scripts/run_data.sh "$CFG"
step "2 integrity checks";  $PY tests/check_pipeline.py "$CFG"
if [ -n "${SKIP_GPU:-}" ]; then echo "SKIP_GPU set: stopping before pretraining"; exit 0; fi
step "3 GPU plan";          $PY -m kumc_ehr.run_plan --config "$CFG" || echo "some GPU jobs failed — see the run_plan log; the report covers the finished ones"
step "4 report";            $PY -m kumc_ehr.report --config "$CFG"
echo; echo "summary: $($PY -m kumc_ehr.paths --config "$CFG" --get result_root)/summary.md"
