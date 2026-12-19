#!/usr/bin/env bash
# r07: after the aug seeds, 2 all-data seeds with the r05 recipe (no plate-group aug) for a mixed ensemble.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
S="experiments/r07_final/STATUS"
BASE="--res 500 --crop 256 --groups 4 --n_treat 32 --n_neg 12 --eval_ctx 96 --workers 4 --steps 6000"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "CHAIN DONE" $S; do sleep 120; done
for seed in 10 11; do
  $PY -I experiments/r01_baseline/train_loso.py --out data/r07_final_noaug --all_data --seed $seed $BASE \
    > experiments/r07_final/final_noaug_seed$seed.log 2>&1 && echo "$(date -u +%FT%T) noaug seed $seed DONE" >> $S \
    || echo "$(date -u +%FT%T) noaug seed $seed FAILED" >> $S
done
echo "$(date -u +%FT%T) NOAUG DONE" >> $S
