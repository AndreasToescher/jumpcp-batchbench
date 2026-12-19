"""r07a GPU stage scoring: blend of perturbed features (extract_perturbed.py) and perturbed CNN logits (gpu_stage.py),
routed by plate size or by the stage-1b learned router (trained on unperturbed training sources).
usage: python -I score_gpu.py [--folds ...] [--norms plate,shrunk]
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
sys.path.insert(0, str(HERE))
import stress as S  # noqa: E402
import stage1b as B  # noqa: E402
import perturb_images as PI  # noqa: E402

R7 = S.D / "r07a"
PERTS = ["none"] + PI.IMAGE_PERTS + ["sub50", "tgt_drop30", "cmp_merge8", "cmp_pos50"]
LAM = 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="source_2,source_3,source_5,source_7")
    ap.add_argument("--norms", default="plate,shrunk")
    ap.add_argument("--out", default=str(HERE / "gpu_stage.json"))
    a = ap.parse_args()
    df, _ = S.load_meta(500)
    y, g, src = df.label.values, df.group.values, df.source_id.values
    size = df.groupby("plate_key").image_id.transform("size").values
    tplate = size >= 250
    F = S.slog(np.load(S.D / "r06" / "train_feats.npy").astype(np.float32))
    pos_ids = np.sort(df.loc[g == "poscon", "label"].unique())
    N = len(df); allr = np.arange(N)
    cnn = np.full((N, S.NUM_CLASSES), -1e4, np.float32)
    for f in S.SOURCES:
        cnn[np.load(S.D / "r05" / f"{f}_idx.npy")] = log_softmax(np.load(S.D / "r05" / f"{f}_logits.npy").astype(np.float32), 1)
    ispc = np.isin(cnn.argmax(1), pos_ids)
    results = []
    for kind in a.norms.split(","):
        W = np.zeros((N, F.shape[2]), np.float32)
        for s in S.SOURCES:
            r = allr[src == s]
            W[r] = S.whiten_groups(S.build(F, r, df.plate_key.values[r], df, kind, None, {}, {}), np.full(len(r), s), 0.2)
        models, ispf = {}, np.zeros(N, bool)
        for f in S.SOURCES:
            tr = allr[src != f]; te = allr[src == f]
            mT = tplate[tr] & np.isin(g[tr], ["target", "poscon"]); mC = ~tplate[tr] & (g[tr] == "poscon")
            lT = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(W[tr][mT], y[tr][mT])
            lC = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(W[tr][mC], y[tr][mC])
            models[f] = (lT, lC)
            ispf[te] = np.isin(lT.classes_[lT.predict_log_proba(W[te]).argmax(1)], pos_ids)
        for f in a.folds.split(","):
            tr = allr[src != f]
            aug = B.augmented_plates(df, tr, tplate, np.random.default_rng(1))
            X = np.array([B.descr(rr, ispf, ispc, W[rr]) for rr, _ in aug]); Y = np.array([t for _, t in aug])
            mu, sd = X.mean(0), X.std(0) + 1e-6
            lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X - mu) / sd, Y)
            lT, lC = models[f]
            isposT = np.isin(lT.classes_, pos_ids)
            src_rows = np.where(src == f)[0]
            for pert in PERTS:
                stem = R7 / f"cnn_{f}_{pert}"
                if not Path(f"{stem}_logits.npy").exists():
                    continue
                rows = np.load(f"{stem}_rows.npy"); keys = np.load(f"{stem}_keys.npy").astype(object)
                C_all = log_softmax(np.load(f"{stem}_logits.npy").astype(np.float32), 1)
                Fte = F
                if pert in PI.IMAGE_PERTS:
                    fp = R7 / f"feats_{f}_{pert}.npy"
                    if not fp.exists():
                        continue
                    Fte = F.copy(); Fte[src_rows] = S.slog(np.load(fp).astype(np.float32))
                Wte = S.whiten_groups(S.build(Fte, rows, keys, df, kind, None, {}, {}), src[rows], 0.2)
                PT = lT.predict_log_proba(Wte); PC = lC.predict_log_proba(Wte)
                ispf_te = isposT[PT.argmax(1)]; ispc_te = np.isin(C_all.argmax(1), pos_ids)
                d = np.zeros((len(rows), 4))
                for gi in S._groups(keys):
                    d[gi] = [ispf_te[gi].mean(), ispc_te[gi].mean(), B.nn_sim(Wte[gi]), np.log(len(gi))]
                pl = lr.predict_proba((d - mu) / sd)[:, 1]
                nsz = np.exp(d[:, 3])

                def bl(P, cls):
                    C = C_all[:, cls]; C = C - np.logaddexp.reduce(C, 1, keepdims=True)
                    Sx = P + LAM * C
                    return Sx - np.logaddexp.reduce(Sx, 1, keepdims=True)

                def cnn_only(cls):
                    C = C_all[:, cls]
                    return C - np.logaddexp.reduce(C, 1, keepdims=True)
                for vname, (ST, SC) in {"feat": (PT, PC), "cnn": (cnn_only(lT.classes_), cnn_only(lC.classes_)),
                                        "blend": (bl(PT, lT.classes_), bl(PC, lC.classes_))}.items():
                    for route, pT in {"size": (nsz >= 250).astype(float), "learned_hard": (pl > 0.5).astype(float),
                                      "learned_soft": pl}.items():
                        P = np.zeros((len(rows), S.NUM_CLASSES), np.float32)
                        P[:, lT.classes_] += pT[:, None] * np.exp(ST)
                        P[:, lC.classes_] += (1 - pT)[:, None] * np.exp(SC)
                        r = S.subset_scores(P.argmax(1), y[rows], g[rows])
                        results.append(dict(fold=f, norm=kind, pert=pert, model=vname, route=route, **r))
            print(kind, f, "done", flush=True)
    Path(a.out).write_text(json.dumps(results))
    import pandas as pd
    R = pd.DataFrame(results)
    for model in ["feat", "cnn", "blend"]:
        M = R[R.model == model]
        print(f"\n== {model}: fold-mean test-mix [worst fold] ==")
        out = []
        for (norm, route), H in M.groupby(["norm", "route"]):
            line = {"norm": norm, "route": route}
            for pert in PERTS:
                Q = H[H.pert == pert]
                if not len(Q):
                    continue
                m = {s: Q[s].mean() for s in S.TEST_MIX if s in Q}
                mix = sum(S.TEST_MIX[s] * m[s] for s in S.TEST_MIX if not np.isnan(m[s]))
                line[pert] = f"{mix:.3f} [{Q.test_mix.min():.3f}]"
            out.append(line)
        print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
