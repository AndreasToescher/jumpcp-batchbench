"""Image-level perturbations for r07a (applied identically to treated images and negcons of the held-out source).
  rescale0.8 / rescale1.2  bilinear resize of the whole field (other microscope magnification / pixel size)
  blank_rna                RNA channel (index 1) set to 0 (as in source 15)
  gain0.6                  all channels x 0.6 (dimmer acquisition)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IMAGE_PERTS = ["rescale0.8", "rescale1.2", "blank_rna", "gain0.6"]


def apply(x: np.ndarray, kind: str) -> np.ndarray:
    """x uint8 (B, H, W, 5) -> uint8 (B, H', W', 5)."""
    x = np.asarray(x)
    if kind == "none":
        return x
    if kind.startswith("rescale"):
        s = float(kind[len("rescale"):])
        t = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float()
        h = int(round(x.shape[1] * s))
        t = F.interpolate(t, size=(h, h), mode="bilinear", align_corners=False, antialias=s < 1)
        return t.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    if kind == "blank_rna":
        y = x.copy(); y[..., 1] = 0
        return y
    if kind.startswith("gain"):
        s = float(kind[len("gain"):])
        return np.clip(np.rint(x.astype(np.float32) * s), 0, 255).astype(np.uint8)
    raise ValueError(kind)


class View:
    """Array-like view that applies a perturbation on read: v[idx] -> perturbed uint8 batch."""

    def __init__(self, arr, kind):
        self.arr, self.kind = arr, kind
        self.shape = arr.shape

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, idx):
        b = self.arr[idx]
        single = b.ndim == 3
        out = apply(b[None] if single else b, self.kind)
        return out[0] if single else out
