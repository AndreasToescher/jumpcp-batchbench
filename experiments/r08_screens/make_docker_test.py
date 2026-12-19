"""Bundle for the container test of the submission: a small test set, the final assets and a reference prediction.

Test set: source_3, the first target plate and the first 4 compound plates (sorted keys), all their images in a
shuffled order, plus their negcons from the negsub20 subset (<= 20 per plate). The final assets were trained on
source_3, so the score is in-sample: the bundle checks that the container reproduces the venv, nothing more.

Reference: submission.Submission run in the project venv (torch 2.6) on the CPU with the final assets.

Output dir (default data/r08/docker_test):
  assets/    copy of assets/ (5 CNN checkpoints, heads.npz, dino.pth), from the repo root or submission/
  test/      images.npy, neg_images.npy, meta.json, neg_meta.json, labels.npy, groups.npy
  ref_lp.npy reference log-probabilities (N, 2000) float32 (generated with JCP_RETURN_LOG=1),
             ref.json (time, score)

usage: python -I make_docker_test.py [--out data/r08/docker_test]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jcp_common import load_meta, paths, subset_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "r08" / "docker_test"))
    ap.add_argument("--source", default="source_3")
    ap.add_argument("--n_cmp", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "test").mkdir(parents=True, exist_ok=True)
    df, neg = load_meta(500)
    p = paths(500)
    size = df.groupby("plate_key").image_id.transform("size").values
    s = df.source_id.values == a.source
    tplates = sorted(set(df.plate_key.values[s & (size >= 250)]))
    cplates = sorted(set(df.plate_key.values[s & (size < 250)]))
    plates = tplates[:1] + cplates[:a.n_cmp]
    rows = np.where(np.isin(df.plate_key.values, plates))[0]
    rows = np.random.default_rng(0).permutation(rows)
    images = np.load(p["images"], mmap_mode="r")
    X = np.asarray(images[np.sort(rows)])[np.argsort(np.argsort(rows))]
    nd = p["neg_images"].parent
    neg = neg.iloc[np.load(nd / "negsub20_idx.npy")].reset_index(drop=True)
    ne = np.where(np.isin(neg.plate_key.values, plates))[0]
    XN = np.asarray(np.load(nd / "negsub20_images.npy", mmap_mode="r")[ne])
    meta = [[str(df.source_id.values[i]), str(df.batch_id.values[i]), str(df.plate_id.values[i])] for i in rows]
    nmeta = [[str(neg.source_id.values[i]), str(neg.batch_id.values[i]), str(neg.plate_id.values[i])] for i in ne]
    np.save(out / "test" / "images.npy", X)
    np.save(out / "test" / "neg_images.npy", XN)
    np.save(out / "test" / "labels.npy", df.label.values[rows])
    np.save(out / "test" / "groups.npy", df.group.values[rows].astype(str))
    (out / "test" / "meta.json").write_text(json.dumps(meta))
    (out / "test" / "neg_meta.json").write_text(json.dumps(nmeta))
    print(f"test set: {len(rows)} images on {len(plates)} plates {plates}, {len(ne)} negcons", flush=True)
    if (out / "assets").exists():
        shutil.rmtree(out / "assets")
    src_assets = ROOT / "assets"
    if not src_assets.is_dir():
        src_assets = ROOT / "submission" / "assets"
    shutil.copytree(src_assets, out / "assets")
    os.environ["JCP_ASSETS"] = str(out / "assets")
    os.environ["JCP_DEVICE"] = "cpu"
    os.environ["JCP_RETURN_LOG"] = "1"   # write the reference as log-probabilities for docker_smoke.py
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / "submission") not in sys.path:
        sys.path.insert(0, str(ROOT / "submission"))
    from submission import Submission
    t0 = time.time()
    sub = Submission()
    sub.adapt(X, meta, XN, nmeta)
    lp = sub.predict(X, meta, XN, nmeta)
    dt = time.time() - t0
    np.save(out / "ref_lp.npy", lp)
    r = subset_scores(lp.argmax(1), df.label.values[rows], df.group.values[rows])
    r.update(seconds=dt, n=len(rows), n_neg=len(ne), plates=plates, device="cpu", torch="venv")
    (out / "ref.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
