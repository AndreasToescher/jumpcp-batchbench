#!/usr/bin/env bash
# waits for the r05 chain (all 9 CNN folds) and r07a stage 1, then runs stage 1b on all folds
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
until grep -q "CHAIN DONE" experiments/r05_hires/STATUS; do sleep 120; done
until [ -f experiments/r07a_stress/stage1.json ] && grep -q "== blend" experiments/r07a_stress/stage1.log; do sleep 60; done
echo "$(date -u +%FT%T) START stage1b" >> experiments/r07a_stress/STATUS
"$PY" -I experiments/r07a_stress/stage1b.py > experiments/r07a_stress/stage1b.log 2>&1 \
  && echo "$(date -u +%FT%T) stage1b DONE" >> experiments/r07a_stress/STATUS \
  || echo "$(date -u +%FT%T) stage1b FAILED" >> experiments/r07a_stress/STATUS
