#!/usr/bin/env bash
# Resumable download of JUMP-CP-2k files from HF (the hf CLI stalled on 2026-11-30).
# usage: download.sh <dest_dir> <repo_path> [<repo_path> ...]
# Exits non-zero if any file failed after the retries.
set -u
if [ "$#" -lt 2 ]; then
  echo "usage: $0 <dest_dir> <repo_path> [<repo_path> ...]" >&2
  exit 2
fi
DEST=$1; shift
BASE=https://huggingface.co/datasets/ai-lab-jku/jumpcp-challenge-datasets/resolve/main
fail=0
for f in "$@"; do
  target="$DEST/$f"
  mkdir -p "$(dirname "$target")"
  ok=0
  for try in $(seq 1 50); do
    if curl -sSL --fail -C - --speed-limit 1000000 --speed-time 60 -o "$target" "$BASE/$f"; then
      ok=1
      break
    fi
    echo "$(date -u +%FT%T) retry $try $f"
    sleep 5
  done
  if [ "$ok" -ne 1 ] || [ ! -s "$target" ]; then
    echo "$(date -u +%FT%T) FAILED $f" >&2
    fail=1
  else
    echo "$(date -u +%FT%T) done $f $(stat -c %s "$target")"
  fi
done
exit "$fail"
