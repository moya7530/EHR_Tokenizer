#!/usr/bin/env bash
# GPU part for one (backbone, arm, seed): pretrain -> embeddings -> probes (both settings, the untruncated
# subset for every backbone and CLS / last-token pooling; concat pooling, the logistic-regression probe and
# the label-fraction probes with the main pooling,
# untruncated subset with the main pooling, probe retrained on matched negatives)
# [-> alternative evaluation sensitivity, scripts/run_ms_probe.sh, for plan.ms_sensitivity.seeds].
# Usage: GPUS=0,1 bash scripts/run_arm.sh configs/default.yaml our ehr_tau5000 42
#        GPUS=2,3 bash scripts/run_arm.sh configs/default.yaml gpt atomic 42        # backbones: our cehr gpt llama
# Resume a stopped run: RESUME=<run_root>/our_ehr_tau5000_s42/checkpoint-XXXX TAG=r GPUS=0,1 bash scripts/run_arm.sh C our ehr_tau5000 42
#   -> trains <run_root>/our_ehr_tau5000_s42r from that checkpoint, then embeds / probes the resumed run.
# Output: <run_root>/<bb>_<arm>_s<seed><tag>/ ; log: <log_root>/scripts/run_arm_<bb>_<arm>_s<seed><tag>_<time>.log
set -euo pipefail
CFG=$(readlink -f "$1"); BB=$2; ARM=$3; SEED=${4:-42}
PY=${PY:-python}
GPUS=${GPUS-0,1}          # empty = CPU
TAG=${TAG:-}
RESUME=${RESUME:-}
NG=$(echo "$GPUS" | tr ',' '\n' | wc -l)
cd "$(dirname "$0")/.."
get() { $PY -m kumc_ehr.paths --config "$CFG" --get "$1"; }
NAME=${BB}_${ARM}_s${SEED}${TAG}
LOG=$(get log_root)/scripts; mkdir -p "$LOG"
exec > >(tee -a "$LOG/run_arm_${NAME}_$(date +%Y%m%d_%H%M%S).log") 2>&1
TMP=$(get tmp_root); [ -n "$TMP" ] && { mkdir -p "$TMP"; export TMPDIR=$TMP; }
WORK=$(get work_root)
RUN=$(get run_root)/$NAME
CACHE=$ARM; case "$BB" in gpt|llama) CACHE=${ARM}_dec ;; esac
FIRST=$(echo "$GPUS" | cut -d, -f1)
echo "[$(date '+%F %T')] $NAME on GPUs $GPUS -> $RUN"

# decoder cache is built here (not in run_data.sh); also needed when caches were rebuilt after pretraining
# gpt and llama share it: the lock keeps two jobs of the same arm from building it at the same time
if [ "$CACHE" != "$ARM" ]; then
  ( flock 9; [ -f "$WORK/cache/$CACHE/meta.json" ] || $PY -m kumc_ehr.cache --config "$CFG" --arm "$ARM" --decoder ) 9>"$WORK/cache/.$CACHE.lock"
fi
if [ ! -f "$RUN/final/pytorch_model.bin" ]; then
  CUDA_VISIBLE_DEVICES=$GPUS $PY -m torch.distributed.run --nproc_per_node="$NG" --master_port=$((29500 + RANDOM % 1000)) \
      -m kumc_ehr.pretrain --config "$CFG" --arm "$ARM" --backbone "$BB" --seed "$SEED" --tag "$TAG" \
      ${RESUME:+--resume_from "$RESUME"}
fi
if [ -f "$RUN/emb/$CACHE/meta.json" ] && [ "$RUN/emb/$CACHE/meta.json" -nt "$WORK/cache/$CACHE/meta.json" ]; then
  echo "[skip] embeddings exist (newer than the cache): $RUN/emb/$CACHE"
else
  CUDA_VISIBLE_DEVICES=$FIRST $PY -m kumc_ehr.extract --config "$CFG" --run "$RUN" --arm "$ARM" --cache_name "$CACHE" --device cuda:0
fi
# probes (untruncated-sample subset and CLS / last-token pooling for every backbone; a probe whose
# output is newer than the embeddings is skipped, so a re-run only adds missing probes)
ES=$($PY -c "import sys; from kumc_ehr.common import load_config; from kumc_ehr.tasks import eval_sets, load_tasks
print(' '.join(eval_sets(load_tasks(load_config(sys.argv[1])))))" "$CFG")
# only the eval sets whose output is missing or older than the embeddings are fitted (a set added to the
# config later, e.g. label_fraction internal / transfer, does not redo the existing ones)
missing() { local s n m=""; for n in ${SETS:-$ES}; do s=""; [ "$n" = external ] || s=_$n
  [ "$RUN/emb/$CACHE/$1$s/_skipped.json" -nt "$RUN/emb/$CACHE/meta.json" ] || m="$m $n"; done; echo $m; }
probe() { local d=$1 m; shift; m=$(missing "$d")
  if [ -z "$m" ]; then echo "[skip] $d (newer than the embeddings)"
  else CUDA_VISIBLE_DEVICES=$FIRST $PY -m kumc_ehr.probe --config "$CFG" --emb "$RUN/emb/$CACHE" --device cuda:0 "$@" \
    --eval_sets $m; fi; }
probe probe_mean_selected --setting selected
probe probe_mean_base --setting base
probe probe_mean_selected_short --setting selected --short_only     # samples untruncated in the atomic cache
probe probe_mean_base_short --setting base --short_only
probe probe_cls_selected --setting selected --pool cls             # CLS (our, cehr) / last real token (gpt, llama)
# [mean ; CLS / last token] pooling, converged L2 logistic regression (C by validation AUPRC)
probe probe_concat_selected --setting selected --pool concat
probe probe_mean_lr --setting lr
probe probe_cls_lr --setting lr --pool cls
probe probe_concat_lr --setting lr --pool concat
# label efficiency (config label_fraction; selected probe on a fraction of the train patients, same draws for every arm)
# with the backbone's main pooling (config probe.main_pool; decoders: concat -> probe_concat_selected_frac*)
read -r LF_ON LF_FRACS LF_DRAWS LF_SETS LF_POOL <<< "$($PY -c "import sys; from kumc_ehr.common import load_config, main_pool
cfg = load_config(sys.argv[1]); c = cfg.get('label_fraction') or {}
print(int(sys.argv[2] in (c.get('backbones') or [])), ','.join(f'{f:g}' for f in c.get('fracs') or [0]), c.get('draws', 0),
      ','.join(c.get('eval_sets') or ['external']), main_pool(cfg, sys.argv[2]))" "$CFG" "$BB")"
if [ "$LF_ON" = 1 ]; then
  for F in ${LF_FRACS//,/ }; do for ((D = 0; D < LF_DRAWS; D++)); do
    SETS=${LF_SETS//,/ } probe probe_${LF_POOL}_selected_frac${F}_d$D --setting selected --pool "$LF_POOL" --train_frac "$F" --draw $D
  done; done
fi
# untruncated subset with the main probe where the main pooling is not mean (decoders: probe_concat_selected_short)
[ "$LF_POOL" = mean ] || probe probe_${LF_POOL}_selected_short --setting selected --pool "$LF_POOL" --short_only
# matched negatives with probe retraining -> probe_<main pool>_selected_matched (config matched;
# element / main EHR / merge-matched BPE / compression-matched BPE arms only, not the tau-sensitivity arms).
# The matched sets are the same for every arm and backbone: built once under a lock (no-op when up to date).
MT=$($PY -c "import sys; from kumc_ehr.common import load_config; from kumc_ehr.run_plan import expand
c = load_config(sys.argv[1]); m = c.get('matched') or {}
print(int(sys.argv[2] in (m.get('backbones') or []) and
          sys.argv[3] in {expand(c, x) for x in ('atomic', 'ehr_tau{main}', 'bpe_m{main}', 'bpe_c{main}')}))" "$CFG" "$BB" "$ARM")
if [ "$MT" = 1 ]; then
  mkdir -p "$WORK/tasks"
  ( flock 9; $PY -m kumc_ehr.matched --config "$CFG" --workers "${MATCHED_WORKERS:-4}" >> "$LOG/matched_sets.log" 2>&1 ) \
    9>"$WORK/tasks/.matched_build.lock" || echo "[warn] kumc_ehr.matched failed ($LOG/matched_sets.log); the probe builds its sets itself"
  probe probe_${LF_POOL}_selected_matched --setting selected --pool "$LF_POOL" --matched || \
    echo "[warn] matched-negative probe failed; the other probes are complete (re-run scripts/run_probes.sh; $LOG/matched_sets.log)"
fi
touch "$RUN/emb/$CACHE/.probes_done"
echo "[$(date '+%F %T')] done: $RUN/emb/$CACHE/probe_mean_{selected,base}"
# same-events control (config same_events): the element input is cut first, then merged
# (cache <cache>_tf, built once per arm under a lock) -> embeddings <run>/emb/<cache>_tf -> main probe, every eval set.
# Main EHR / merge-matched BPE / compression-matched BPE arms; the element arm needs nothing (its input is the same).
SE=$($PY -c "import sys; from kumc_ehr.common import load_config; from kumc_ehr.run_plan import expand
c = load_config(sys.argv[1]); m = c.get('same_events') or {}
print(int(sys.argv[2] in (m.get('backbones') or []) and
          sys.argv[3] in {expand(c, x) for x in ('ehr_tau{main}', 'bpe_m{main}', 'bpe_c{main}')}))" "$CFG" "$BB" "$ARM")
if [ "$SE" = 1 ]; then
  CT=${CACHE}_tf; DEC=""; if [ "$CACHE" != "$ARM" ]; then DEC=--decoder; fi
  mkdir -p "$WORK/cache"
  same_events() {
    ( flock 9; [ -f "$WORK/cache/$CT/meta.json" ] || $PY -m kumc_ehr.cache --config "$CFG" --arm "$ARM" $DEC --trunc_first ) \
        9>"$WORK/cache/.$CT.lock" || return 1
    if [ -f "$RUN/emb/$CT/meta.json" ] && [ "$RUN/emb/$CT/meta.json" -nt "$WORK/cache/$CT/meta.json" ]; then
      echo "[skip] same-events embeddings exist: $RUN/emb/$CT"
    else
      CUDA_VISIBLE_DEVICES=$FIRST $PY -m kumc_ehr.extract --config "$CFG" --run "$RUN" --arm "$ARM" --cache_name "$CT" --device cuda:0 || return 1
    fi
    ( CACHE=$CT; probe probe_${LF_POOL}_selected --setting selected --pool "$LF_POOL" ) || return 1
  }
  same_events || echo "[warn] same-events control failed; the other probes are complete (re-run scripts/run_probes.sh)"
fi
# alternative evaluation sensitivity (first-512 input, ms probe) for the seeds in plan.ms_sensitivity
# (only for the element / main EHR / matched BPE arms, not the tau-sensitivity arms)
MS=$($PY -c "import sys; from kumc_ehr.common import load_config; from kumc_ehr.run_plan import expand
c = load_config(sys.argv[1])
ok = sys.argv[2] in {expand(c, x) for x in ('atomic', 'ehr_tau{main}', 'bpe_m{main}')}
print(' '.join(map(str, (c['plan'].get('ms_sensitivity') or {}).get('seeds') or [])) if ok else '')" "$CFG" "$ARM")
if [ -z "$TAG" ] && [[ " $MS " == *" $SEED "* ]]; then
  GPU=$FIRST PY=$PY bash scripts/run_ms_probe.sh "$CFG" "$BB" "$SEED" "$ARM" || \
    echo "[warn] alternative sensitivity failed; the job's own results are complete (re-run scripts/run_ms_probe.sh by hand)"
fi
