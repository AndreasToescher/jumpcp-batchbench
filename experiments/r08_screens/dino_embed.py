"""r08b: frozen DINOv2 ViT-S/14 (LVD-142M self-supervised, natural web images; Apache 2.0; via timm
'vit_small_patch14_dinov2.lvd142m') embeddings of every training image, one channel at a time.

Each of the 5 channels -> grey image replicated to RGB, scaled to [0, 1], ImageNet mean/std, resized
500 -> 448 px (32 x 32 patches of 14 px), embedding = [CLS, mean of patch tokens] (2 x 384).
Output (N, 5, 768) float16 in data/r08/dino_<set>.npy, rows in the metadata order.

usage: python -I dino_embed.py --set train   (or negsub20) [--model vit_base_patch14_dinov2.lvd142m --tag dinob]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jcp_common import paths  # noqa: E402

D = ROOT / "data"
RES = 448
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build(dev, name="vit_small_patch14_dinov2.lvd142m"):
    import timm
    m = timm.create_model(name, pretrained=True, img_size=RES, num_classes=0)
    return m.to(dev).eval()


@torch.no_grad()
def embed(m, x_u8, dev):
    """x_u8 (B, H, W, 5) uint8 -> (B, 5, 2 * width) float16."""
    x = torch.from_numpy(np.ascontiguousarray(x_u8)).to(dev).permute(0, 3, 1, 2).float() / 255.0
    B = x.shape[0]
    x = Fn.interpolate(x, size=(RES, RES), mode="bilinear", antialias=True, align_corners=False)
    x = x.reshape(B * 5, 1, RES, RES).expand(-1, 3, -1, -1)
    x = (x - MEAN.to(dev)) / STD.to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t = m.forward_features(x)                       # (B*5, 1 + reg + P, 384)
    t = t.float()
    cls = t[:, 0]
    pat = t[:, m.num_prefix_tokens:].mean(1)
    return torch.cat([cls, pat], 1).view(B, 5, -1).half().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="train", choices=["train", "negsub20"])
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--tag", default="dino", help="output prefix: data/r08/<tag>_<set>.npy")
    a = ap.parse_args()
    dev = torch.device("cuda")
    p = paths(500)
    arr = np.load(p["images"] if a.set == "train" else p["neg_images"].parent / "negsub20_images.npy", mmap_mode="r")
    out = D / "r08"; out.mkdir(parents=True, exist_ok=True)
    m = build(dev, a.model)
    E = np.zeros((len(arr), 5, 2 * m.num_features), np.float16)
    t0 = time.time()
    for s in range(0, len(arr), a.bs):
        E[s:s + a.bs] = embed(m, arr[s:s + a.bs], dev)
        if (s // a.bs) % 500 == 0:
            print(f"{s}/{len(arr)} {time.time()-t0:.0f}s", flush=True)
    np.save(out / f"{a.tag}_{a.set}.npy", E)
    print(f"done {E.shape} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
