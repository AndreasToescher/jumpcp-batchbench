#!/usr/bin/env bash
# r07a GPU stage rerun after OOM (source_3 rescale1.2): resumes (skips existing outputs), expandable segments;
# then scoring once extraction is done.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
S="experiments/r07a_stress/STATUS"
echo "$(date -u +%FT%T) START gpu_stage2" >> $S
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -I experiments/r07a_stress/gpu_stage.py \
  --folds source_2,source_3,source_5,source_7 >> experiments/r07a_stress/gpu_stage.log 2>&1 \
  && echo "$(date -u +%FT%T) gpu_stage2 DONE" >> $S || echo "$(date -u +%FT%T) gpu_stage2 FAILED" >> $S
until grep -q "extract DONE" $S; do sleep 60; done
sleep 120   # let the first chain's score_gpu (if any) finish
$PY -I experiments/r07a_stress/score_gpu.py > experiments/r07a_stress/score_gpu2.log 2>&1 \
  && echo "$(date -u +%FT%T) score_gpu2 DONE" >> $S || echo "$(date -u +%FT%T) score_gpu2 FAILED" >> $S
