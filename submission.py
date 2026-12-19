"""JUMP-CP BatchBench submission (Andreas Töscher): hand-crafted feature LDA + plate-BN ResNet18 ensemble
+ frozen DINOv2 profile LDA,
learned plate-type router. See README.md for the method and jcp_pipeline.py for the exact steps.

Server interface:
    sub = Submission()
    sub.adapt(test_images, test_metadata, negcon_images, negcon_metadata)
    pred = sub.predict(test_images, test_metadata, negcon_images, negcon_metadata)  # (N, 2000), input order
"""
from __future__ import annotations

import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import jcp_pipeline as JP  # noqa: E402

ASSETS = Path(os.environ.get("JCP_ASSETS", HERE / "assets"))
LAM = 3.0
DINO_MU = float(os.environ.get("JCP_DINO_MU", 1.0))   # weight of the DINOv2 member (used when heads.npz has d_*)
RETURN_LOG = os.environ.get("JCP_RETURN_LOG", "0") == "1"   # default: probabilities, like the baselines


_META_COLS = ("Metadata_Source", "Metadata_Batch", "Metadata_Plate")


def _rows(meta):
    """(source, batch, plate) string triples. Accepts what the official loader accepts: a sequence of tuples or of
    mappings with the Metadata_* keys; also a pandas DataFrame with those columns."""
    if hasattr(meta, "columns") and hasattr(meta, "to_dict"):
        meta = meta.to_dict("records")
    out = []
    for i, m in enumerate(meta):
        if isinstance(m, Mapping):
            out.append(tuple(str(m[c]) for c in _META_COLS))
        else:
            m = tuple(m)
            if len(m) != 3:
                raise ValueError(f"metadata row {i}: expected (source, batch, plate), got {len(m)} values")
            out.append(tuple(str(v) for v in m))
    return out


def _cuda_usable():
    """(ok, reason): can this torch build run representative kernels on the visible CUDA device?"""
    import torch
    try:
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() is False"
        cc = torch.cuda.get_device_capability(torch.cuda.current_device())
        major, minor = int(cc[0]), int(cc[1])
        arch = f"sm_{major}{minor}"
        archs = [str(a) for a in torch.cuda.get_arch_list()]

        def compatible(a):
            if a.startswith("sm_"):
                digits = a[3:]
                if len(digits) >= 2 and digits.isdigit():
                    return int(digits[:-1]) == major and int(digits[-1]) <= minor
            if a.startswith("compute_"):
                digits = a[8:]
                if len(digits) >= 2 and digits.isdigit():
                    amaj, amin = int(digits[:-1]), int(digits[-1])
                    return amaj <= major and (amaj < major or amin <= minor)
            return False

        if archs and not any(compatible(a) for a in archs):
            return False, f"device {arch} has no compatible kernels in torch build ({', '.join(archs)})"
        # Exercise the operations the pipeline needs before committing to CUDA.
        x = torch.ones(16, device="cuda")
        y = x * 2.0 + 1.0
        mat = torch.ones((4, 4), device="cuda") @ torch.ones((4, 4), device="cuda")
        img = torch.ones((1, 1, 8, 8), device="cuda")
        kern = torch.ones((1, 1, 3, 3), device="cuda")
        conv = torch.nn.functional.conv2d(img, kern)
        torch.cuda.synchronize()
        if not bool(torch.isfinite(y).all() and torch.isfinite(mat).all() and torch.isfinite(conv).all()):
            return False, "CUDA probe returned non-finite values"
        return True, arch
    except Exception as e:  # unsupported device / no kernel image / driver error
        return False, f"{type(e).__name__}: {e}"


_SEP = "\x1f"   # ASCII unit separator: ids stay collision-free even if they contain "/"


def _keys(meta):
    meta = _rows(meta)
    src = np.array([m[0] for m in meta], dtype=object)
    bat = np.array([_SEP.join(m[:2]) for m in meta], dtype=object)
    pl = np.array([_SEP.join(m) for m in meta], dtype=object)
    return src, bat, pl


class Submission:
    def __init__(self):
        self.ckpts = sorted(ASSETS.glob("cnn_*.pt"))
        if not self.ckpts:
            raise FileNotFoundError(f"no CNN checkpoints in {ASSETS}")
        z = np.load(ASSETS / "heads.npz")
        self.H = {k: z[k] for k in z.files}
        self.dino = "d_P" in self.H
        self.dino_name = str(self.H["d_name"]) if self.dino else None
        if not np.all(self.H["r_sd"] > 0):
            raise ValueError("heads.npz: router r_sd must be positive")
        if self.dino and not (ASSETS / "dino.pth").exists():
            raise FileNotFoundError(f"heads.npz has DINOv2 heads but {ASSETS / 'dino.pth'} is missing")
        JP.log(f"Submission: {len(self.ckpts)} CNN checkpoints, heads T {len(self.H['clsT'])} / C {len(self.H['clsC'])}, "
               f"DINOv2 member {'on (' + self.dino_name + f', mu {DINO_MU})' if self.dino else 'off'}")

    def adapt(self, test_images, test_metadata, negcon_images, negcon_metadata) -> None:
        # all adaptation is per plate inside predict() (plate statistics, per-source whitening, router)
        return None

    def predict(self, test_images, test_metadata, negcon_images, negcon_metadata) -> np.ndarray:
        n = len(test_images)
        if n != len(test_metadata):
            raise ValueError("test_images and test_metadata must have equal length")
        if len(negcon_images) != len(negcon_metadata):
            raise ValueError("negcon_images and negcon_metadata must have equal length")
        if n == 0:
            return np.empty((0, JP.NUM_CLASSES), np.float32)
        t0 = time.time()
        src, bat, pl = _keys(test_metadata)
        nsrc, _, npl = _keys(negcon_metadata) if len(negcon_metadata) else (np.array([]), None, np.array([]))
        n_pl = len(set(pl))
        JP.log(f"predict: {n} images, {len(set(src))} sources, {n_pl} plates, {len(nsrc)} negcons, "
               f"{JP.n_cpus()} usable CPUs")
        if n > 5000 and n_pl == 1:
            raise ValueError("all images share one plate key: metadata not parsed as (source, batch, plate)")
        # 1. features first: forked CPU workers, before CUDA is initialised in this process
        F = JP.extract_features(test_images, n_jobs=int(os.environ.get("JCP_NJOBS", 0)) or None)
        JP.log(f"features done {time.time() - t0:.0f}s")
        W = JP.feature_profiles(F, pl, bat, src)
        del F
        # 2. CNN ensemble with per-plate BN statistics
        import torch
        dev = os.environ.get("JCP_DEVICE") or "auto"
        if dev in ("auto", "cuda"):
            ok, why = _cuda_usable()
            if ok:
                dev = "cuda"
            else:
                JP.log(f"warning: CUDA not usable ({why}); falling back to CPU")
                dev = "cpu"
        JP.log(f"device {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else " (no usable CUDA: slow)"))
        C = JP.cnn_log_probs(self.ckpts, test_images, pl, src, negcon_images, npl, nsrc, device=dev)
        JP.log(f"cnn done {time.time() - t0:.0f}s")
        # 3. DINOv2 member (frozen ViT embeddings -> plate z -> PCA -> per-source whitening)
        Wd = None
        if self.dino:
            E = JP.dino_embed(test_images, self.dino_name, ASSETS / "dino.pth", dev)
            Wd = JP.dino_profiles(E, pl, bat, src, self.H["d_mu"], self.H["d_P"])
            del E
            JP.log(f"dino done {time.time() - t0:.0f}s")
        # 4. heads, router, blend
        lp, pT = JP.combine(W, C, pl, self.H, LAM, Wd, DINO_MU)
        JP.log(f"done {time.time() - t0:.0f}s; plates routed to the target head: "
               f"{len(set(pl[pT > 0.5]))} of {len(set(pl))}")
        if not np.isfinite(lp).all():
            raise FloatingPointError("non-finite predictions")
        if RETURN_LOG:
            return lp
        p = np.exp(lp.astype(np.float64))
        return (p / p.sum(1, keepdims=True)).astype(np.float32)
