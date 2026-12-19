#!/bin/bash
# NodeWrangler container job: build the submission image from ctx/ (code) + bundle/assets, run it offline on the
# bundle's test set, compare with the venv reference. Outputs: out/ (build log, smoke json, image digest).
set -euo pipefail
mkdir -p out
# --input-ro mounts live in the workspace ($NW_WORKDIR), not in the code snapshot dir (cwd), and they are
# links into the node store: dereference them into a plain local copy that podman can bind-mount.
SRC="${NW_WORKDIR:-$PWD}/bundle"
echo "cwd=$PWD workdir=${NW_WORKDIR:-} src=$SRC" | tee out/paths.txt
cp -rL "$SRC" bundle_local
cp -rL bundle_local/assets ctx/assets
ls -la ctx ctx/assets | tee out/context.txt
docker build -t jcp-sub:test ctx 2>&1 | tee out/build.log
docker image inspect jcp-sub:test --format '{{.Id}} {{.Size}}' | tee out/image.txt
docker run --rm --network none -e JCP_DEVICE=cpu -e JCP_NJOBS="${NW_THREADS:-8}" \
  -v "$PWD/bundle_local":/bundle:ro -v "$PWD/out":/out -v "$PWD/docker_smoke.py":/smoke.py:ro \
  -w /submission jcp-sub:test python /smoke.py 2>&1 | tee out/run.log
