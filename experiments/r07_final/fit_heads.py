"""r07: fit the feature heads (LDA T / C) and the learned plate-type router for the submission.

Same recipe as r07a stage 1b (route learned_nosize, norm shrunk), but through submission/jcp_pipeline.py so the
CV numbers are produced by the shipped inference code:
  W        whitened profiles per source (jcp_pipeline.feature_profiles)
  heads    LDA (eigen, auto shrinkage): T on target-plate TARGET+POSCON images, C on compound-plate POSCON images
  router   logistic regression (balanced, C=1) on (ispf share, ispc share, nn_sim) of augmented training plates;
           ispf from out-of-fold LDAs, ispc from out-of-fold r05 CNN logits

modes:
  python -I fit_heads.py --out heads.npz                       all 9 sources (final)
  python -I fit_heads.py --out h.npz --holdout source_3        heads/router without source_3 (simulation; router CNN
                                                               descriptor still uses the global r05 OOF matrix)
  python -I fit_heads.py --cv --lams 1,2,3,4                   9-fold component screen through combine() (one r05 CNN
                                                               per fold; router CNN descriptor not fully nested)
  ... --dino dino [--pca 512 --mus 0,1]                         adds the DINOv2 member (r08b; d_* arrays in heads.npz)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(HERE.parent / "r07a_stress"))
from jcp_common import load_meta, subset_scores, SOURCES, TEST_MIX, NUM_CLASSES  # noqa: E402
import jcp_pipeline as JP  # noqa: E402
from stage1b import augmented_plates  # noqa: E402

D = ROOT / "data"


def lda(X, y):
    return LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(X, y)


def fit(sources, W, df, tplate, cnn, pos_ids, seed=1):
    """heads + router from the rows of `sources`; returns dict of numpy arrays (jcp_pipeline.combine format)."""
    y, g, src = df.label.values, df.group.values, df.source_id.values
    allr = np.arange(len(df))
    rows = allr[np.isin(src, sources)]
    mT = tplate[rows] & np.isin(g[rows], ["target", "poscon"]); mC = ~tplate[rows] & (g[rows] == "poscon")
    lT = lda(W[rows][mT], y[rows][mT]); lC = lda(W[rows][mC], y[rows][mC])
    # out-of-fold POSCON indicator of head T for every row of `sources`
    ispf = np.zeros(len(df), bool)
    for f in sources:
        tr = rows[src[rows] != f]; te = rows[src[rows] == f]
        mt = tplate[tr] & np.isin(g[tr], ["target", "poscon"])
        l = lda(W[tr][mt], y[tr][mt])
        ispf[te] = np.isin(l.classes_[l.predict_log_proba(W[te]).argmax(1)], pos_ids)
    ispc = np.isin(cnn.argmax(1), pos_ids)
    aug = augmented_plates(df, rows, tplate, np.random.default_rng(seed))
    X = np.array([[ispf[rr].mean(), ispc[rr].mean(), JP.nn_sim(W[rr])] for rr, _ in aug])
    Y = np.array([t for _, t in aug])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X - mu) / sd, Y)
    return dict(clsT=lT.classes_, coefT=lT.coef_, icptT=lT.intercept_, clsC=lC.classes_, coefC=lC.coef_,
                icptC=lC.intercept_, pos_ids=pos_ids, r_mu=mu, r_sd=sd, r_coef=lr.coef_[0], r_icpt=lr.intercept_[0])


def dino_fit(sources, Z, df, tplate, pca):
    """PCA (fit on the rows of `sources`, every 4th row) + LDA heads on whitened DINOv2 profiles."""
    y, g, src = df.label.values, df.group.values, df.source_id.values
    rows = np.where(np.isin(src, sources))[0]
    d_mu = Z[rows].mean(0)
    _, _, Vt = np.linalg.svd(Z[rows][::4] - d_mu, full_matrices=False)
    d_P = np.ascontiguousarray(Vt[:pca].T).astype(np.float32)
    Wd = dino_W(Z, src, d_mu, d_P)
    mT = tplate[rows] & np.isin(g[rows], ["target", "poscon"]); mC = ~tplate[rows] & (g[rows] == "poscon")
    dT = lda(Wd[rows][mT], y[rows][mT]); dC = lda(Wd[rows][mC], y[rows][mC])
    return dict(d_mu=d_mu.astype(np.float32), d_P=d_P, d_clsT=dT.classes_, d_coefT=dT.coef_, d_icptT=dT.intercept_,
                d_clsC=dC.classes_, d_coefC=dC.coef_, d_icptC=dC.intercept_), Wd


def dino_W(Z, src, d_mu, d_P):
    Wd = np.zeros((len(Z), d_P.shape[1]), np.float32)
    for s in SOURCES:
        r = np.where(src == s)[0]
        Wd[r] = JP.whiten_by(((Z[r] - d_mu) @ d_P).astype(np.float32), src[r])
    return Wd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--lams", default="1,2,3,4")
    ap.add_argument("--r05", default=str(D / "r05"))
    ap.add_argument("--dino", default=None, help="embedding tag: data/r08/<tag>_train.npy (adds the d_* heads)")
    ap.add_argument("--pca", type=int, default=512)
    ap.add_argument("--dino_name", default="vit_small_patch14_dinov2.lvd142m", help="timm name, stored in heads.npz")
    ap.add_argument("--cv_out", default=None, help="CV result file (default: next to this script)")
    ap.add_argument("--mus", default="1", help="CV: DINOv2 blend weights (with --dino)")
    a = ap.parse_args()
    df, _ = load_meta(500)
    y, g, src = df.label.values, df.group.values, df.source_id.values
    size = df.groupby("plate_key").image_id.transform("size").values
    tplate = size >= 250
    pos_ids = np.sort(df.loc[g == "poscon", "label"].unique())
    F = np.load(D / "r06" / "train_feats.npy", mmap_mode="r")
    batch = df.source_id.values + "/" + df.batch_id.values
    W = np.zeros((len(df), F.shape[2]), np.float32)
    for s in SOURCES:  # per-source processing, as at test time
        r = np.where(src == s)[0]
        W[r] = JP.feature_profiles(np.asarray(F[r]), df.plate_key.values[r], batch[r], src[r])
    cnn = np.full((len(df), NUM_CLASSES), -1e4, np.float32)
    for f in SOURCES:
        cnn[np.load(Path(a.r05) / f"{f}_idx.npy")] = log_softmax(np.load(Path(a.r05) / f"{f}_logits.npy").astype(np.float32), 1)
    Z = None
    if a.dino:
        E = np.load(D / "r08" / f"{a.dino}_train.npy", mmap_mode="r")
        Z = np.zeros((len(df), E.shape[1] * E.shape[2]), np.float32)
        for s in SOURCES:
            r = np.where(src == s)[0]
            Z[r] = JP.shrunk_plate_z(np.asarray(E[r]).astype(np.float32).reshape(len(r), 1, -1),
                                     df.plate_key.values[r], batch[r])
    print("profiles ready", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.cv_out:
        Path(a.cv_out).parent.mkdir(parents=True, exist_ok=True)
    if not a.cv:
        sources = [s for s in SOURCES if s != a.holdout]
        H = fit(sources, W, df, tplate, cnn, pos_ids)
        if Z is not None:
            Hd, _ = dino_fit(sources, Z, df, tplate, a.pca)
            assert (Hd["d_clsT"] == H["clsT"]).all() and (Hd["d_clsC"] == H["clsC"]).all()
            H.update(Hd, d_name=np.array(a.dino_name))
        np.savez(a.out, **H)
        print("saved", a.out, {k: v.shape for k, v in H.items()}, flush=True)
        return
    lams = [float(v) for v in a.lams.split(",")]
    mus = [float(v) for v in a.mus.split(",")] if a.dino else [0.0]
    combos = [(lam, mu) for lam in lams for mu in mus]
    res = {c: [] for c in combos}
    for f in SOURCES:
        trs = [s for s in SOURCES if s != f]
        H = fit(trs, W, df, tplate, cnn, pos_ids)
        Wd = None
        if Z is not None:
            Hd, Wd = dino_fit(trs, Z, df, tplate, a.pca)
            H.update(Hd)
        te = np.where(src == f)[0]
        for lam, mu in combos:
            lp, pT = JP.combine(W[te], cnn[te], df.plate_key.values[te], H, lam,
                                None if Wd is None else Wd[te], mu)
            r = subset_scores(lp.argmax(1), y[te], g[te])
            r["route_acc"] = float(((pT > 0.5) == tplate[te]).mean())
            res[(lam, mu)].append(dict(fold=f, **r))
        print(f, " | ".join(f"lam {c[0]} mu {c[1]}: {res[c][-1]['test_mix']:.3f} (route {res[c][-1]['route_acc']:.3f})"
                            for c in combos), flush=True)
    for c in combos:
        m = {s: np.nanmean([r.get(s, np.nan) for r in res[c]]) for s in TEST_MIX}
        mix = sum(TEST_MIX[s] * m[s] for s in TEST_MIX if not np.isnan(m[s]))
        print(f"fold-mean lam {c[0]} mu {c[1]}: mix {mix:.3f} " + " ".join(f"{s} {v:.3f}" for s, v in m.items())
              + f" worst {min(r['test_mix'] for r in res[c]):.3f}", flush=True)
    name = "cv_heads.json" if not a.dino else f"cv_heads_{a.dino}.json"
    (Path(a.cv_out) if a.cv_out else HERE / name).write_text(json.dumps({f"lam{k[0]}_mu{k[1]}": v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
