"""r08b: DINOv2 embeddings through the profiling pipeline, alone and as a third blend member (9-fold LOSO).

  e_i = [CLS, mean patch] per channel (5 x 768) -> per-plate shrunk robust z-score (as the hand-crafted features,
  no signed log) -> PCA 512 (fit on the training sources of the fold) -> whitening per source -> LDA heads T / C
  blend: s = log p_feat + mu * log p_dino + lam * log p_cnn (per head, renormalised), routing = the learned
  router of the shipped pipeline (feature-based), lam = 3; mu grid.
CNN = r05 OOF logits (one model per fold).

usage: python -I dino_eval.py [--mus 0,0.5,1,2]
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(HERE.parent / "r07_final"))
sys.path.insert(0, str(HERE.parent / "r07a_stress"))
from jcp_common import load_meta, subset_scores, SOURCES, TEST_MIX, NUM_CLASSES  # noqa: E402
import jcp_pipeline as JP  # noqa: E402
from fit_heads import fit, lda  # noqa: E402

D = ROOT / "data"
LAM = 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mus", default="0,0.5,1,2")
    ap.add_argument("--pca", type=int, default=512)
    ap.add_argument("--emb", default="dino", help="data/r08/<emb>_train.npy")
    ap.add_argument("--out", default="dino_eval.json")
    a = ap.parse_args()
    mus = [float(v) for v in a.mus.split(",")]
    df, _ = load_meta(500)
    y, g, src = df.label.values, df.group.values, df.source_id.values
    tplate = df.groupby("plate_key").image_id.transform("size").values >= 250
    pos_ids = np.sort(df.loc[g == "poscon", "label"].unique())
    batch = src + "/" + df.batch_id.values
    pk = df.plate_key.values
    F = np.load(D / "r06" / "train_feats.npy", mmap_mode="r")
    E = np.load(D / "r08" / f"{a.emb}_train.npy", mmap_mode="r")
    W = np.zeros((len(df), F.shape[2]), np.float32)
    Z = np.zeros((len(df), E.shape[1] * E.shape[2]), np.float32)
    for s in SOURCES:
        r = np.where(src == s)[0]
        W[r] = JP.feature_profiles(np.asarray(F[r]), pk[r], batch[r], src[r])
        Z[r] = JP.shrunk_plate_z(np.asarray(E[r]).astype(np.float32).reshape(len(r), 1, -1), pk[r], batch[r])
    cnn = np.full((len(df), NUM_CLASSES), -1e4, np.float32)
    for f in SOURCES:
        cnn[np.load(D / "r05" / f"{f}_idx.npy")] = log_softmax(np.load(D / "r05" / f"{f}_logits.npy").astype(np.float32), 1)
    print("profiles ready", flush=True)
    res = {mu: [] for mu in mus}
    res["dino_alone"] = []
    for f in SOURCES:
        tr = np.where(src != f)[0]; te = np.where(src == f)[0]
        mu0 = Z[tr].mean(0)
        _, _, Vt = np.linalg.svd(Z[tr][::4] - mu0, full_matrices=False)
        P = Vt[:a.pca].T
        Wd = np.zeros((len(df), a.pca), np.float32)
        for s in SOURCES:
            r = np.where(src == s)[0]
            Wd[r] = JP.whiten_by((Z[r] - mu0) @ P, src[r])
        mT = tplate[tr] & np.isin(g[tr], ["target", "poscon"]); mC = ~tplate[tr] & (g[tr] == "poscon")
        dT = lda(Wd[tr][mT], y[tr][mT]); dC = lda(Wd[tr][mC], y[tr][mC])
        H = fit([s for s in SOURCES if s != f], W, df, tplate, cnn, pos_ids)
        _, pT = JP.combine(W[te], cnn[te], pk[te], H, LAM)
        hard = pT > 0.5
        PTf = JP.lda_log_proba(W[te], H["coefT"], H["icptT"]); PCf = JP.lda_log_proba(W[te], H["coefC"], H["icptC"])
        assert (dT.classes_ == H["clsT"]).all() and (dC.classes_ == H["clsC"]).all()
        PTd = dT.predict_log_proba(Wd[te]); PCd = dC.predict_log_proba(Wd[te])
        Ct = JP.renorm(cnn[te][:, H["clsT"]]); Cc = JP.renorm(cnn[te][:, H["clsC"]])

        def score(ST, SC):
            out = np.full((len(te), NUM_CLASSES), -1e30, np.float32)
            out[np.ix_(hard, H["clsT"])] = ST[hard]
            out[np.ix_(~hard, H["clsC"])] = SC[~hard]
            return subset_scores(out.argmax(1), y[te], g[te])
        res["dino_alone"].append(dict(fold=f, **score(PTd, PCd)))
        line = [f"dino alone {res['dino_alone'][-1]['test_mix']:.3f}"]
        for mu in mus:
            r = score(PTf + mu * PTd + LAM * Ct, PCf + mu * PCd + LAM * Cc)
            res[mu].append(dict(fold=f, **r)); line.append(f"mu {mu}: {r['test_mix']:.3f}")
        print(f, " | ".join(line), flush=True)
    for k, R in res.items():
        m = {s: np.nanmean([r.get(s, np.nan) for r in R]) for s in TEST_MIX}
        mix = sum(TEST_MIX[s] * m[s] for s in TEST_MIX if not np.isnan(m[s]))
        print(f"fold-mean {k}: mix {mix:.3f} " + " ".join(f"{s} {v:.3f}" for s, v in m.items())
              + f" worst {min(r['test_mix'] for r in R):.3f}", flush=True)
    (HERE / a.out).write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
