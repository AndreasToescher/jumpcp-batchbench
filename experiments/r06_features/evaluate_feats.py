"""r06 LOSO evaluation of hand-crafted features (features.py) with the r04b protocol:
per-plate robust z-score per tile -> tile mean -> per (source, plate type) shrunk whitening -> routed LDA
(target plates: TARGET+POSCON classes; compound plates: 8 POSCON classes), optional HGB on compound plates,
optional blend with r01 CNN log-probs. Saves per-fold routed log-prob matrices (2000 cols) for later blends.

usage: python -I evaluate_feats.py --feats data/r06/train_feats.npy [--r01 data/r01] --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "r04b_plate_lda"))
from jcp_common import load_meta, subset_scores, TEST_MIX, SOURCES, NUM_CLASSES  # noqa: E402
from plate_lda import plate_z, whiten_groups  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--r01", default=None)
    ap.add_argument("--folds", default=",".join(SOURCES))
    ap.add_argument("--shrink", type=float, default=0.2)
    ap.add_argument("--hgb", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, _ = load_meta(200)
    y, g, keys = df.label.values, df.group.values, df.plate_key.values
    F = np.load(a.feats).astype(np.float32)
    if F.ndim == 2:
        F = F[:, None]
    N, T, d = F.shape
    keep = F.reshape(-1, d).std(0) > 0
    F = F[:, :, keep]
    Z = plate_z(F.reshape(N * T, -1), np.repeat(keys, T)).reshape(N, T, -1).mean(1)
    size = df.groupby("plate_key").image_id.transform("size").values
    tplate = size >= 250
    W = whiten_groups(Z, df.source_id.values + np.where(tplate, "/T", "/C"), a.shrink)
    print(f"features {d} ({keep.sum()} non-constant), tiles {T}", flush=True)
    rows = []
    for fold in a.folds.split(","):
        tr = df.source_id.values != fold
        te = ~tr
        cnn = None
        if a.r01:
            lo = log_softmax(np.load(Path(a.r01) / f"{fold}_logits.npy").astype(np.float32), 1)
            idx = np.load(Path(a.r01) / f"{fold}_idx.npy")
            cnn = np.full((N, NUM_CLASSES), -1e4, np.float32); cnn[idx] = lo
        fits = {}
        for kind, trm, tem in [("T", tr & tplate & np.isin(g, ["target", "poscon"]), te & tplate),
                               ("C", tr & ~tplate & (g == "poscon"), te & ~tplate)]:
            if not tem.any():
                continue
            lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(W[trm], y[trm])
            P = lda.predict_log_proba(W[tem])
            if kind == "C" and a.hgb:
                h = HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=0).fit(Z[trm], y[trm])
                assert (h.classes_ == lda.classes_).all()
                P = np.log(0.5 * np.exp(P) + 0.5 * h.predict_proba(Z[tem]) + 1e-9)
            C = None
            if cnn is not None:
                C = cnn[tem][:, lda.classes_]
                C = C - np.logaddexp.reduce(C, 1, keepdims=True)
            fits[kind] = (tem, lda.classes_, P, C)
        # save routed feature log-probs (r02-compatible layout)
        full = np.full((N, NUM_CLASSES), -1e4, np.float32)
        for tem, cls, P, _ in fits.values():
            full[np.ix_(tem, cls)] = P
        np.save(out / f"{fold}_logits.npy", full[te].astype(np.float16))
        np.save(out / f"{fold}_idx.npy", np.where(te)[0])
        res = {"fold": fold}
        lams = [0.0] + ([0.25, 0.5, 1.0, 2.0, 3.0, 4.0, "cnn"] if cnn is not None else [])
        for lam in lams:
            pred = np.full(N, -1)
            for tem, cls, P, C in fits.values():
                S = C if lam == "cnn" else P + lam * (C if C is not None else 0)
                pred[tem] = cls[S.argmax(1)]
            res[str(lam)] = subset_scores(pred[te], y[te], g[te])
        (out / f"{fold}_metrics.json").write_text(json.dumps(res["0.0"], indent=1))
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
        print(f"fold-mean lam {k}: " + " ".join(f"{s} {v:.3f}" for s, v in m.items()), flush=True)
    (out / "results.json").write_text(json.dumps({"folds": rows, "fold_mean": mean, "args": vars(a)}, indent=1))


if __name__ == "__main__":
    main()
