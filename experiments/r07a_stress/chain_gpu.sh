#!/usr/bin/env bash
# r07a GPU stage chain: (CPU) perturbed features for 4 folds now; (GPU) perturbed CNN eval after the r05 chain;
# then scoring. Status lines in experiments/r07a_stress/STATUS.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
S="experiments/r07a_stress/STATUS"
FOLDS="source_2 source_3 source_5 source_7"
(
  for f in $FOLDS; do for p in rescale0.8 rescale1.2 blank_rna gain0.6; do
    nice -n 5 $PY -I experiments/r07a_stress/extract_perturbed.py --fold $f --pert $p --n_jobs 28 \
      >> experiments/r07a_stress/extract.log 2>&1 || echo "$(date -u +%FT%T) extract $f $p FAILED" >> $S
  done; done
  echo "$(date -u +%FT%T) extract DONE" >> $S
) &
until grep -q "CHAIN DONE" experiments/r05_hires/STATUS; do sleep 120; done
echo "$(date -u +%FT%T) START gpu_stage" >> $S
$PY -I experiments/r07a_stress/gpu_stage.py --folds $(echo $FOLDS | tr ' ' ,) > experiments/r07a_stress/gpu_stage.log 2>&1 \
  && echo "$(date -u +%FT%T) gpu_stage DONE" >> $S || echo "$(date -u +%FT%T) gpu_stage FAILED" >> $S
wait
until grep -q "stage1b DONE\|stage1b FAILED" $S; do sleep 60; done
$PY -I experiments/r07a_stress/score_gpu.py > experiments/r07a_stress/score_gpu.log 2>&1 \
  && echo "$(date -u +%FT%T) score_gpu DONE" >> $S || echo "$(date -u +%FT%T) score_gpu FAILED" >> $S
