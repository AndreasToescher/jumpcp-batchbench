"""r07a GPU stage, CPU side: re-extract r06 features of one held-out source under an image perturbation.
Writes data/r07a/feats_<fold>_<pert>.npy, rows = df rows of that source in ascending order.
usage: python -I extract_perturbed.py --fold source_2 --pert rescale0.8 [--n_jobs 32]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "r06_features"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from jcp_common import load_meta, paths  # noqa: E402

D = HERE.parents[1] / "data" / "r07a"


def _chunk(path, rows, kind):
    import features as FT
    import perturb_images as PI
    imgs = PI.apply(np.load(path, mmap_mode="r")[rows], kind)
    return np.stack([FT.image_feats(np.ascontiguousarray(im)) for im in imgs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--pert", required=True)
    ap.add_argument("--n_jobs", type=int, default=32)
    a = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    out = D / f"feats_{a.fold}_{a.pert}.npy"
    if out.exists():
        print("exists", out); return
    df, _ = load_meta(500)
    rows = np.where(df.source_id.values == a.fold)[0]
    t0 = time.time()
    parts = Parallel(n_jobs=a.n_jobs, batch_size=1)(
        delayed(_chunk)(str(paths(500)["images"]), rows[i:i + 32], a.pert) for i in range(0, len(rows), 32))
    np.save(out, np.concatenate(parts))
    print(out, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
