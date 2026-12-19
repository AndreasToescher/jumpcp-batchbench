"""r07 offline server simulation: run submission.Submission end to end on one held-out public source.

Heads fitted without the source (fit_heads.py --holdout), CNN = the r05 LOSO fold model of that source (trained
without it), test images / negcons = that source's raw uint8 images (negcons: the negsub20 subset, <= 20 / plate).
Metadata is passed as (source, batch, plate) tuples in a shuffled image order to check the order handling.

usage: python -I simulate.py --fold source_3 --assets <dir with heads.npz + cnn_*.pt>
"""
from __future__ import annotations

import argparse
import json
import os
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
    ap.add_argument("--fold", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", default=None, help="result json (default: next to this script)")
    a = ap.parse_args()
    os.environ["JCP_ASSETS"] = a.assets
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / "submission") not in sys.path:
        sys.path.insert(0, str(ROOT / "submission"))
    from submission import Submission
    df, neg = load_meta(500)
    p = paths(500)
    images = np.load(p["images"], mmap_mode="r")
    nd = p["neg_images"].parent
    sub = np.load(nd / "negsub20_idx.npy")
    neg = neg.iloc[sub].reset_index(drop=True)
    neg_images = np.load(nd / "negsub20_images.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    te = rng.permutation(np.where(df.source_id.values == a.fold)[0])
    ne = np.where(neg.source_id.values == a.fold)[0]
    t0 = time.time()
    X = np.asarray(images[np.sort(te)])[np.argsort(np.argsort(te))]  # sorted read, then shuffled order
    XN = np.asarray(neg_images[ne])
    print(f"loaded {X.shape} + {XN.shape} in {time.time()-t0:.0f}s", flush=True)
    meta = list(zip(df.source_id.values[te], df.batch_id.values[te], df.plate_id.values[te]))
    nmeta = list(zip(neg.source_id.values[ne], neg.batch_id.values[ne], neg.plate_id.values[ne]))
    t0 = time.time()
    s = Submission()
    s.adapt(X, meta, XN, nmeta)
    lp = s.predict(X, meta, XN, nmeta)
    dt = time.time() - t0
    assert lp.shape == (len(te), 2000) and lp.dtype == np.float32 and np.isfinite(lp).all()
    r = subset_scores(lp.argmax(1), df.label.values[te], df.group.values[te])
    r.update(fold=a.fold, seconds=dt, n=len(te), n_neg=len(ne))
    print(json.dumps(r), flush=True)
    (Path(a.out) if a.out else HERE / f"simulate_{a.fold}.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
