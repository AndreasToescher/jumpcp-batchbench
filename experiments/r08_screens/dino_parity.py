"""r08b: the shipped DINOv2 inference (submission/jcp_pipeline.dino_embed) reproduces the screened embeddings
(data/r08/<tag>_train.npy from dino_embed.py) on the first rows of the training array.

usage: python -I dino_parity.py [--tag dino --name vit_small_patch14_dinov2.lvd142m --n 256]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission"))
from jcp_common import paths  # noqa: E402
import jcp_pipeline as JP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dino")
    ap.add_argument("--name", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--save", default=None, help="also save the timm state dict here (the submission asset)")
    a = ap.parse_args()
    import torch
    arr = np.load(paths(500)["images"], mmap_mode="r")
    ref = np.load(ROOT / "data" / "r08" / f"{a.tag}_train.npy", mmap_mode="r")[:a.n].astype(np.float32)
    if a.save:
        m = JP.build_dino(a.name, None, "cpu")
        torch.save(m.state_dict(), a.save)
        w = a.save
    else:
        w = None
    E = JP.dino_embed(arr[:a.n], a.name, w, "cuda").astype(np.float32)
    d = np.abs(E - ref)
    cos = (E * ref).sum(-1) / (np.linalg.norm(E, axis=-1) * np.linalg.norm(ref, axis=-1))
    print(f"max abs diff {d.max():.4g}, mean abs diff {d.mean():.4g}, ref mean abs {np.abs(ref).mean():.4g}, "
          f"min cosine {cos.min():.6f}", flush=True)
    assert cos.min() > 0.999, "shipped DINOv2 embedding differs from the screened one"
    print("PARITY OK", flush=True)


if __name__ == "__main__":
    main()
