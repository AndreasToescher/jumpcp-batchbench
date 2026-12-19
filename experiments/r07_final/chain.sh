#!/usr/bin/env bash
# r07: (1) aug screen on 2 LOSO folds, (2) GPU stress on the aug models, (3) all-data final models, 3 seeds.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
S="experiments/r07_final/STATUS"
BASE="--res 500 --crop 256 --groups 4 --n_treat 32 --n_neg 12 --eval_ctx 96 --workers 4 --steps 6000"
AUG="--scale_aug 0.8,1.25 --chan_drop 0.15 --blur 0.3"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "$(date -u +%FT%T) START aug screen" >> $S
$PY -I experiments/r01_baseline/train_loso.py --out data/r07_aug --folds source_3,source_7 $BASE $AUG \
  > experiments/r07_final/screen.log 2>&1 && echo "$(date -u +%FT%T) screen DONE" >> $S || { echo "$(date -u +%FT%T) screen FAILED" >> $S; exit 1; }
$PY -I experiments/r07a_stress/gpu_stage.py --models r07_aug --tag aug_ --folds source_3,source_7 \
  --perts none,rescale0.8,rescale1.2,blank_rna > experiments/r07_final/stress.log 2>&1 \
  && echo "$(date -u +%FT%T) stress DONE" >> $S || echo "$(date -u +%FT%T) stress FAILED" >> $S
for seed in 0 1 2; do
  $PY -I experiments/r01_baseline/train_loso.py --out data/r07_final --all_data --seed $seed $BASE $AUG \
    > experiments/r07_final/final_seed$seed.log 2>&1 && echo "$(date -u +%FT%T) final seed $seed DONE" >> $S \
    || echo "$(date -u +%FT%T) final seed $seed FAILED" >> $S
done
echo "$(date -u +%FT%T) CHAIN DONE" >> $S
