#!/usr/bin/env bash
# 3080 Ti box chain (2026-11-30): resume r01 LOSO (finished folds are skipped), then r04a embeddings+LDA
# for every fold, then r02 assignment on r01 and r04a outputs. Status lines go to STATUS.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
S="$ROOT/experiments/r04a_embed_lda/STATUS"
echo "$(date -u +%FT%T) START r01" >> $S
$PY -I experiments/r01_baseline/train_loso.py --out data/r01 \
  --folds source_2,source_3,source_5,source_7,source_8,source_10,source_11,source_1,source_15 --steps 6000 \
  > experiments/r01_baseline/run_box.log 2>&1 || echo "$(date -u +%FT%T) r01 FAILED" >> $S
echo "$(date -u +%FT%T) r01 done" >> $S
for f in source_2 source_3 source_5 source_7 source_8 source_10 source_11 source_1 source_15; do
  [ -f data/r01/${f}_model.pt ] || { echo "missing model $f" >> $S; continue; }
  [ -f data/r04a/${f}_metrics.json ] && continue
  $PY -I experiments/r04a_embed_lda/embed_lda.py --r01 data/r01 --fold $f --out data/r04a \
    >> experiments/r04a_embed_lda/run_box.log 2>&1 || echo "$(date -u +%FT%T) r04a $f FAILED" >> $S
  echo "$(date -u +%FT%T) r04a $f done" >> $S
done
for v in raw centre_whiten; do
  $PY -I experiments/r02_assignment/assign.py data/r04a/$v --out experiments/r04a_embed_lda/assign_$v.json \
    > experiments/r04a_embed_lda/assign_$v.txt 2>&1
done
$PY -I experiments/r02_assignment/assign.py data/r01 --out experiments/r02_assignment/results_r01.json \
  > experiments/r02_assignment/results_r01.txt 2>&1
echo "$(date -u +%FT%T) CHAIN DONE" >> $S
