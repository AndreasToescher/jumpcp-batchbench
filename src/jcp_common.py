"""Shared helpers for the JUMP-CP BatchBench experiments.

Data layout (HF dataset ai-lab-jku/jumpcp-challenge-datasets, downloaded to data/raw):
  2k/<res>/.../train_data_images.npy   (N, H, W, 5) uint8
  2k/<res>/.../train_data_labels.npy   (N,) int64 in [0, 2000)
  2k/<res>/.../train_data_metadata.npz image_id, source_id, batch_id, plate_id, group
  negcons/<res>/negcons_train_data_images.npy + _metadata.npz
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
NUM_CLASSES = 2000
# share of each subset in the private test set (challenge report, Table 1)
TEST_MIX = {"poscon": 16691 / 46150, "target": 25352 / 46150, "rest": 4107 / 46150}
SOURCES = ["source_1", "source_2", "source_3", "source_5", "source_7",
           "source_8", "source_10", "source_11", "source_15"]
HELD_OUT_SOURCES = ["source_4", "source_6", "source_9", "source_13"]


def _check_sources(names, what):
    extra = sorted(set(str(v) for v in names) - set(SOURCES))
    if extra:
        raise ValueError(f"{what}: sources {extra} are not in the public allowlist {SOURCES}")


def paths(res: int):
    if res == 200:
        img = RAW / "2k/200x200/final"
    else:
        img = RAW / "2k/500x500"
    neg = RAW / f"negcons/{res}x{res}"
    return {
        "images": img / "train_data_images.npy",
        "labels": img / "train_data_labels.npy",
        "meta": img / "train_data_metadata.npz",
        "neg_images": neg / "negcons_train_data_images.npy",
        "neg_meta": neg / "negcons_train_data_metadata.npz",
    }


def load_meta(res: int = 200):
    p = paths(res)
    m = np.load(p["meta"])
    df = pd.DataFrame({k: m[k] for k in ["image_id", "source_id", "batch_id", "plate_id", "group"]})
    df["group"] = df["group"].str.lower()
    df["label"] = np.load(p["labels"])
    df["plate_key"] = df.source_id + "/" + df.plate_id
    n = np.load(p["neg_meta"])
    neg = pd.DataFrame({k: n[k] for k in ["image_id", "source_id", "batch_id", "plate_id"]})
    neg["plate_key"] = neg.source_id + "/" + neg.plate_id
    _check_sources(df.source_id.unique(), "training metadata")
    _check_sources(neg.source_id.unique(), "negative-control metadata")
    return df, neg


def load_images(res: int = 200, in_ram: bool = True):
    p = paths(res)
    mode = None if in_ram else "r"
    return np.load(p["images"], mmap_mode=mode), np.load(p["neg_images"], mmap_mode=mode)


def negcon_stats(neg_images, neg: pd.DataFrame, keys, max_per_plate: int = 64, stride: int = 4, seed: int = 0):
    """Per-plate, per-channel mean and std of the negative-control pixels.

    Plates without negcons fall back to the pooled stats of their source.
    Returns dict plate_key -> (mean[5], std[5]) float32.
    """
    rng = np.random.default_rng(seed)
    out, by_src = {}, {}
    for pk, idx in neg.groupby("plate_key").indices.items():
        idx = np.sort(rng.permutation(idx)[:max_per_plate])
        x = np.asarray(neg_images[idx][:, ::stride, ::stride, :], dtype=np.float32).reshape(-1, 5)
        mu, sd = x.mean(0), x.std(0)
        out[pk] = (mu, sd)
        by_src.setdefault(pk.split("/")[0], []).append((mu, sd))
    src_stats = {s: (np.mean([a for a, _ in v], 0), np.mean([b for _, b in v], 0)) for s, v in by_src.items()}
    for pk in keys:
        if pk not in out:
            out[pk] = src_stats[pk.split("/")[0]]
    return out


def subset_scores(pred: np.ndarray, y: np.ndarray, group: np.ndarray) -> dict:
    """Accuracy per subset plus overall and test-mix weighted accuracy."""
    ok = pred == y
    r = {"overall": float(ok.mean()), "n": int(len(y))}
    mix, wsum = 0.0, 0.0
    for g, w in TEST_MIX.items():
        sel = group == g
        if sel.any():
            r[g] = float(ok[sel].mean())
            mix += w * r[g]
            wsum += w
    r["test_mix"] = mix / wsum if wsum else float("nan")
    return r
