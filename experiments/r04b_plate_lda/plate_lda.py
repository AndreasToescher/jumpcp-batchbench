"""r04b: plate-type-routed LDA on r01 CNN embeddings (protocol idea credited to batchbench-simple).

The robust per-plate scaling and covariance whitening below are an independent implementation of the
published profiling recipe (normalise each plate by median/MAD, then whiten with a shrunk covariance).

Per LOSO fold, on cached embeddings (r04a {fold}_allemb.npz):
  1. Z = robust z-score of every embedding dim within its plate (median / MAD of the plate's treated images)
  2. W = whiten Z within each (source, plate type) group, shrunk covariance (1-s)C + s*tr(C)/d*I
  3. plate type from plate size (>= 250 -> target plate)
  4. target plates: LDA over TARGET+POSCON classes, fit on training target plates
     compound plates: LDA over the 8 POSCON classes, fit on training compound-plate POSCONs
  5. optional blend with the CNN head: score = log p_lda + lam * log p_cnn (restricted to the same classes)
No labels of the held-out source are used (steps 1-3 use only its images and plate sizes).

usage: python -I plate_lda.py --emb data/r04a --r01 data/r01 --folds source_2,... --out results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from jcp_common import load_meta, subset_scores, TEST_MIX, SOURCES  # noqa: E402


def _median_and_mad(block):
    loc = np.median(block, axis=0)
    dev = np.median(np.abs(block - loc[None, :]), axis=0) * 1.4826
    return loc, dev


def plate_z(F, keys):
    """Robust z-score within each plate, clipped to [-20, 20]."""
    out = np.empty_like(F)
    for idx in _groups(keys):
        loc, scale = _median_and_mad(F[idx])
        out[idx] = (F[idx] - loc) / (scale + 1e-3 * np.abs(loc) + 1e-6)
    return np.clip(out, -20, 20)


def whiten_groups(Z, keys, shrink):
    """Whitening per group with covariance shrunk towards a scaled identity."""
    out = np.zeros_like(Z)
    for idx in _groups(keys):
        nr = len(idx)
        if nr < 2:
            continue
        centred = Z[idx] - Z[idx].mean(axis=0, keepdims=True)
        cov = np.cov(centred, rowvar=False)
        dim = cov.shape[0]
        shrunk = (1 - shrink) * cov + shrink * (np.trace(cov) / dim) * np.eye(dim)
        eigval, eigvec = np.linalg.eigh(shrunk)
        inv_sqrt = eigvec / np.sqrt(np.maximum(eigval, 1e-12))
        out[idx] = (centred @ inv_sqrt) @ eigvec.T
    return out


def _groups(keys):
    _, inv = np.unique(keys, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--r01", required=True)
    ap.add_argument("--folds", default=",".join(SOURCES))
    ap.add_argument("--shrink", type=float, default=0.2)
    ap.add_argument("--size_thr", type=int, default=250)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df, _ = load_meta(200)
    y, g = df.label.values, df.group.values
    keys = df.plate_key.values
    size = df.groupby("plate_key").image_id.transform("size").values
    tplate = size >= a.size_thr
    grp = df.source_id.values + np.where(tplate, "/T", "/C")
    pos_ids = np.sort(df.loc[df.group == "poscon", "label"].unique())
    rows = []
    for fold in a.folds.split(","):
        z = np.load(Path(a.emb) / f"{fold}_allemb.npz")
        F = z["emb"].astype(np.float32)
        W = whiten_groups(plate_z(F, keys), grp, a.shrink)
        tr = df.source_id.values != fold
        te = ~tr
        lo = log_softmax(np.load(Path(a.r01) / f"{fold}_logits.npy").astype(np.float32), 1)
        idx = np.load(Path(a.r01) / f"{fold}_idx.npy")
        cnn = np.full((len(df), lo.shape[1]), -1e4, np.float32); cnn[idx] = lo
        preds = {}
        fits = {}
        for kind, trmask, temask in [
            ("T", tr & tplate & np.isin(g, ["target", "poscon"]), te & tplate),
            ("C", tr & ~tplate & (g == "poscon"), te & ~tplate),
        ]:
            if not temask.any():
                continue
            lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(W[trmask], y[trmask])
            P = lda.predict_log_proba(W[temask])
            C = cnn[temask][:, lda.classes_]
            C = C - np.logaddexp.reduce(C, 1, keepdims=True)
            fits[kind] = (temask, lda.classes_, P, C)
        res = {"fold": fold}
        for lam in [0.0, 0.25, 0.5, 1.0, 2.0, "cnn"]:
            pred = np.full(len(df), -1)
            for kind, (temask, cls, P, C) in fits.items():
                S = C if lam == "cnn" else P + lam * C
                pred[temask] = cls[S.argmax(1)]
            res[str(lam)] = subset_scores(pred[te], y[te], g[te])
        rows.append(res)
        print(fold, " | ".join(f"lam {k}: mix {v['test_mix']:.3f} pc {v.get('poscon', np.nan):.3f} tg {v.get('target', np.nan):.3f}"
                               for k, v in res.items() if k != "fold"), flush=True)
    mean = {}
    for k in rows[0]:
        if k == "fold":
            continue
        m = {s: float(np.nanmean([r[k].get(s, np.nan) for r in rows])) for s in TEST_MIX}
        m["test_mix"] = sum(TEST_MIX[s] * m[s] for s in TEST_MIX)
        mean[k] = m
        print(f"fold-mean lam {k}: " + " ".join(f"{s} {v:.3f}" for s, v in m.items()))
    Path(a.out).write_text(json.dumps({"folds": rows, "fold_mean": mean, "args": vars(a)}, indent=1))


if __name__ == "__main__":
    main()
