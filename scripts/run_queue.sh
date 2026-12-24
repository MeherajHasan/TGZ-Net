#!/usr/bin/env bash
# Sequentially train/evaluate models; skips runs that already have summary.json.
# Usage: scripts/run_queue.sh <protocol> <seed> model1 model2 ...
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}  # PY=/path/to/python selects another interpreter
P=$1; S=$2; shift 2
export USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONWARNINGS=ignore
mkdir -p runs
for SPEC in "$@"; do
  # SPEC = model or model@negP (P = prob. of polyp-free crop negatives), e.g. segv_b0_rvh@neg0.2
  M=${SPEC%%@*}; NEG=0; TAG=""
  if [[ "$SPEC" == *@neg* ]]; then NEG=${SPEC##*@neg}; TAG="_neg$NEG"; fi
  OUT=runs/$P/$M$TAG/seed$S
  if [ -f "$OUT/summary.json" ]; then echo "skip $M"; continue; fi
  BS=16; AC=1; case $M in unet|cfanet|pranet|meganet|unetpp|*_el|*_mt_*|*_mt2_*|*_mtp_*|*_b8) BS=8; AC=2;; esac
  echo "$(date +%H:%M) start $P $M$TAG seed$S bs$BS x$AC" >> runs/queue.log
  mkdir -p "$OUT"
  if $PY scripts/train.py --model "$M" --protocol "$P" --seed "$S" --bs $BS --accum $AC --neg_p "$NEG" --tag "$TAG" > "$OUT/stdout.log" 2>&1; then
    echo "$(date +%H:%M) done  $P $M$TAG: $(tail -1 $OUT/stdout.log)" >> runs/queue.log
  else
    echo "$(date +%H:%M) FAIL  $P $M$TAG: $(grep -E 'Error|error' $OUT/stdout.log | tail -1)" >> runs/queue.log
  fi
done
echo "$(date +%H:%M) QUEUE FINISHED $P seed$S" >> runs/queue.log
