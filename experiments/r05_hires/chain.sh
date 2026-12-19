#!/usr/bin/env bash
# r05 (round A): r01 recipe at native 500 px on the 3080 Ti box. First the 3 reference folds, then the rest.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
S="$ROOT/experiments/r05_hires/STATUS"
ARGS="--res 500 --crop 256 --groups 4 --n_treat 32 --n_neg 12 --eval_ctx 96 --workers 4 --steps 6000"
echo "$(date -u +%FT%T) START r05 3 folds" >> $S
$PY -I experiments/r01_baseline/train_loso.py --out data/r05 --folds source_2,source_3,source_5 $ARGS \
  > experiments/r05_hires/run_a.log 2>&1 || echo "$(date -u +%FT%T) r05 part a FAILED" >> $S
echo "$(date -u +%FT%T) r05 3 folds done" >> $S
$PY -I experiments/r01_baseline/train_loso.py --out data/r05 --folds source_7,source_8,source_10,source_11,source_1,source_15 $ARGS \
  > experiments/r05_hires/run_b.log 2>&1 || echo "$(date -u +%FT%T) r05 part b FAILED" >> $S
echo "$(date -u +%FT%T) CHAIN DONE" >> $S
