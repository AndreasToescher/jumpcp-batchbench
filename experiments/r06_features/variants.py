"""r06 variant screen on cached features: normalisation / whitening / tile handling / classifier.
Each variant: routed (target / compound plates) classifier, 9-fold LOSO, fold-mean test-mix (no CNN blend).
usage: python -I variants.py --feats data/r06/train_feats.npy [--variants a,b] [--neg_feats ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "r04b_plate_lda"))
from jcp_common import load_meta, subset_scores, TEST_MIX, SOURCES  # noqa: E402
from plate_lda import plate_z, whiten_groups, _groups  # noqa: E402


def signed_log(F):
    return np.sign(F) * np.log1p(np.abs(F))


def run(W, df, tplate, y, g, kind="lda", shrink="auto", Wt=None):
    """Wt: optional (N, T, d) per-tile whitened features for tile-sample training."""
    rows = []
    for fold in SOURCES:
        tr = df.source_id.values != fold; te = ~tr
        pred = np.full(len(df), -1)
        for trm, tem in [(tr & tplate & np.isin(g, ["target", "poscon"]), te & tplate),
                         (tr & ~tplate & (g == "poscon"), te & ~tplate)]:
            if not tem.any():
                continue
            if Wt is not None:
                T = Wt.shape[1]
                clf = LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrink).fit(
                    Wt[trm].reshape(-1, Wt.shape[2]), np.repeat(y[trm], T))
                P = clf.predict_log_proba(Wt[tem].reshape(-1, Wt.shape[2])).reshape(tem.sum(), T, -1).mean(1)
            else:
                clf = LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrink).fit(W[trm], y[trm])
                P = clf.predict_log_proba(W[tem])
            pred[tem] = clf.classes_[P.argmax(1)]
        rows.append(subset_scores(pred[te], y[te], g[te]))
    m = {s: float(np.nanmean([r.get(s, np.nan) for r in rows])) for s in TEST_MIX}
    m["test_mix"] = sum(TEST_MIX[s] * m[s] for s in TEST_MIX)
    m["per_fold_mix"] = [round(r["test_mix"], 3) for r in rows]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--variants", default="base,shr0.1,shr0.4,nowhite,srconly,slog,tiles,lda0.05,lda0.3")
    ap.add_argument("--out", default=str(HERE / "variants.json"))
    a = ap.parse_args()
    df, _ = load_meta(200)
    y, g, keys = df.label.values, df.group.values, df.plate_key.values
    F0 = np.load(a.feats).astype(np.float32)
    N, T, d = F0.shape
    size = df.groupby("plate_key").image_id.transform("size").values
    tplate = size >= 250
    grp = df.source_id.values + np.where(tplate, "/T", "/C")
    res = {}
    for v in a.variants.split(","):
        F = signed_log(F0) if v == "slog" else F0
        Zt = plate_z(F.reshape(N * T, d), np.repeat(keys, T)).reshape(N, T, d)
        Z = Zt.mean(1)
        shrink = {"shr0.1": 0.1, "shr0.4": 0.4}.get(v, 0.2)
        G = df.source_id.values if v == "srconly" else grp
        if v == "nowhite":
            W = Z
        else:
            W = whiten_groups(Z, G, shrink)
        Wt = None
        if v == "tiles":   # whiten tiles with the image-level transform's group (apply per tile, centred by group tile mean)
            Wt = np.stack([whiten_groups(Zt[:, t], G, shrink) for t in range(T)], 1)
        lshr = {"lda0.05": 0.05, "lda0.3": 0.3}.get(v, "auto")
        res[v] = run(W, df, tplate, y, g, shrink=lshr, Wt=Wt)
        print(v, json.dumps(res[v]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
