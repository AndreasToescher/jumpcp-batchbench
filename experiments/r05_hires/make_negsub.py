"""Compact 500 px negcon subset for HDD-backed training: up to K negcons per plate (seeded), read in file order.
Writes data/raw/negcons/500x500/negsub{K}_images.npy and negsub{K}_idx.npy (rows of the full negcon file).

usage: python -I make_negsub.py [--k 20]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jcp_common import load_meta, paths  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=20); a = ap.parse_args()
_, neg = load_meta(500)
rng = np.random.default_rng(0)
idx = np.sort(np.concatenate([rng.permutation(v)[:a.k] for v in neg.groupby("plate_key").indices.values()]))
p = paths(500)
src = np.load(p["neg_images"], mmap_mode="r")
d = p["neg_images"].parent
out = np.lib.format.open_memmap(d / f"negsub{a.k}_images.npy.tmp", mode="w+", dtype=np.uint8, shape=(len(idx),) + src.shape[1:])
t0 = time.time()
for s in range(0, len(idx), 512):
    out[s:s + 512] = src[idx[s:s + 512]]
    if s % 5120 == 0:
        print(s, len(idx), f"{time.time()-t0:.0f}s", flush=True)
out.flush(); del out
(d / f"negsub{a.k}_images.npy.tmp").rename(d / f"negsub{a.k}_images.npy")
np.save(d / f"negsub{a.k}_idx.npy", idx)
print("done", len(idx), f"{time.time()-t0:.0f}s")
