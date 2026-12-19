#!/usr/bin/env bash
# waits for the r01 LOSO run (PID in r01_baseline/run.pid), then runs r04a for every fold, then r02 on the LDA logits
set -u
C=/home/bond/AgenticKaggle/competitions/jumpcp-batchbench
PY=/home/bond/AgenticKaggle/.venv/bin/python
cd $C
P=$(cat experiments/r01_baseline/run.pid)
while kill -0 $P 2>/dev/null; do sleep 30; done
echo "$(date -u +%FT%T) r01 finished"
for f in source_2 source_3 source_5 source_7 source_8 source_10 source_11 source_1 source_15; do
  [ -f data/r01/${f}_model.pt ] || { echo "missing model $f"; continue; }
  [ -f data/r04a/${f}_metrics.json ] && continue
  $PY -I experiments/r04a_embed_lda/embed_lda.py --r01 data/r01 --fold $f --out data/r04a 2>&1 | grep -v Warning
done
for v in raw centre_whiten; do
  $PY -I experiments/r02_assignment/assign.py data/r04a/$v --out experiments/r04a_embed_lda/assign_$v.json
done
$PY -I experiments/r02_assignment/assign.py data/r01 --out experiments/r02_assignment/results_r01.json
echo "$(date -u +%FT%T) CHAIN DONE"
