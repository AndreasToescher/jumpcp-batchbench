#!/bin/bash
# NodeWrangler container job for the public submission repo layout (Dockerfile and code at the repo root).
# cwd = the repo (snapshot of a fresh clone), $NW_WORKDIR/bundle = test set + reference prediction.
# usage: bash experiments/r08_screens/docker_test/build_and_test_repo.sh [cpu|gpu]
#   cpu: no GPU, JCP_DEVICE=cpu forced
#   gpu: GPU visible, device chosen automatically (CUDA if usable, else CPU fallback)
set -euo pipefail
MODE="${1:-cpu}"
mkdir -p out
SRC="${NW_WORKDIR:-$PWD}/bundle"
echo "cwd=$PWD workdir=${NW_WORKDIR:-} src=$SRC mode=$MODE" | tee out/paths.txt
sha256sum -c assets.sha256 | tee out/sha256.txt
cp -rL "$SRC" bundle_local
ls -la . assets bundle_local | tee out/context.txt
docker build -t jcp-sub:repo-test . 2>&1 | tee out/build.log
docker image inspect jcp-sub:repo-test --format '{{.Id}} {{.Size}}' | tee out/image.txt
if [ "$MODE" = "gpu" ]; then
  GPU_ARGS="--gpus all"
  DEV_ENV=""
else
  GPU_ARGS=""
  DEV_ENV="-e JCP_DEVICE=cpu"
fi
docker run --rm --network none $GPU_ARGS $DEV_ENV \
  -e JCP_NJOBS="${NW_THREADS:-8}" \
  -v "$PWD/bundle_local":/bundle:ro -v "$PWD/out":/out \
  -v "$PWD/experiments/r08_screens/docker_test/docker_smoke.py":/smoke.py:ro \
  -w /submission jcp-sub:repo-test python /smoke.py 2>&1 | tee out/run.log
