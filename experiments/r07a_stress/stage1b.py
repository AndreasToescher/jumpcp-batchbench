"""r07a stage 1b: learned plate-type router vs size routing under the stage-1 perturbations.

Plate descriptors (from out-of-fold row predictions, so no plate is described by a model that saw it):
  s_feat   share of plate images the feature target-LDA assigns to a POSCON class
  s_cnn    share of plate images whose r05 CNN 2000-way argmax is a POSCON class
  nn_sim   mean nearest-neighbour cosine similarity of whitened feature profiles within the plate
           (compound plates: 4 replicate wells per POSCON; target plates: mostly singletons)
  log_n    log plate size
Router = logistic regression on the descriptors, class-balanced, trained on augmented plates of the training
sources only (target plates subsampled to 100/70/50/30 %, compound plates single / merged x2 / x4 / x8 within a
batch / subsampled 50 %), so plate size alone cannot separate the types.
Routes: size (>= 250), learned_hard (p_T > 0.5), learned_soft (probabilities mixed with p_T),
        learned_nosize (same without log_n).
Requires r05 logits for all 9 folds.

usage: python -I stage1b.py [--norms plate,shrunk]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stress as S  # noqa: E402

LAM = 2.0
ROUTES = ["size", "learned_hard", "learned_soft", "learned_nosize"]


def nn_sim(W):
    if len(W) < 2:
        return 0.0
    X = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-6)
    C = X @ X.T
    np.fill_diagonal(C, -1)
    return float(C.max(1).mean())


def descr(rows, ispf, ispc, W_rows):
    return [ispf[rows].mean(), ispc[rows].mean(), nn_sim(W_rows), np.log(len(rows))]


def augmented_plates(df, rows, tplate, rng):
    """List of (row array, is_target) for augmented plates built from `rows` (training sources)."""
    out = []
    pk = df.plate_key.values
    batch = df.source_id.values + "/" + df.batch_id.values
    plates = {}
    for r in rows:
        plates.setdefault(pk[r], []).append(r)
    by_batch = {}
    for p, rr in plates.items():
        rr = np.array(rr)
        if tplate[rr[0]]:
            for f in (1.0, 0.7, 0.5, 0.3):
                k = max(2, int(round(f * len(rr))))
                out.append((np.sort(rng.choice(rr, k, replace=False)), 1))
        else:
            out.append((rr, 0))
            if len(rr) >= 4:
                out.append((np.sort(rng.choice(rr, len(rr) // 2, replace=False)), 0))
            by_batch.setdefault(batch[rr[0]], []).append(rr)
    for b, lst in by_batch.items():
        for k in (2, 4, 8):
            order = rng.permutation(len(lst))
            for i in range(0, len(order) - k + 1, k):
                out.append((np.concatenate([lst[j] for j in order[i:i + k]]), 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norms", default="plate,shrunk")
    ap.add_argument("--r05", default=str(S.D / "r05"))
    ap.add_argument("--out", default=str(HERE / "stage1b.json"))
    ap.add_argument("--folds", default=",".join(S.SOURCES), help="folds scored in pass 2")
    ap.add_argument("--allow_missing", action="store_true", help="smoke only: tolerate missing r05 folds")
    a = ap.parse_args()
    df, neg = S.load_meta(500)
    y, g, src = df.label.values, df.group.values, df.source_id.values
    size = df.groupby("plate_key").image_id.transform("size").values
    tplate = size >= 250
    F = S.slog(np.load(S.D / "r06" / "train_feats.npy").astype(np.float32))
    pos_ids = np.sort(df.loc[g == "poscon", "label"].unique())
    N = len(df)
    allr = np.arange(N)
    # OOF CNN logits for every row
    cnn = np.full((N, S.NUM_CLASSES), -1e4, np.float32)
    for f in S.SOURCES:
        if a.allow_missing and not (Path(a.r05) / f"{f}_logits.npy").exists():
            continue
        cnn[np.load(Path(a.r05) / f"{f}_idx.npy")] = log_softmax(np.load(Path(a.r05) / f"{f}_logits.npy").astype(np.float32), 1)
    ispc = np.isin(cnn.argmax(1), pos_ids)
    results = []
    for kind in a.norms.split(","):
        t0 = time.time()
        # whitened profiles per source (fold independent with source-only whitening)
        W = np.zeros((N, F.shape[2]), np.float32)
        for s in S.SOURCES:
            r = allr[src == s]
            W[r] = S.whiten_groups(S.build(F, r, df.plate_key.values[r], df, kind, None, {}, {}), np.full(len(r), s), 0.2)
        # pass 1: per fold LDAs and OOF feature POSCON-share indicator
        models, ispf = {}, np.zeros(N, bool)
        for f in S.SOURCES:
            tr = allr[src != f]; te = allr[src == f]
            mT = tplate[tr] & np.isin(g[tr], ["target", "poscon"]); mC = ~tplate[tr] & (g[tr] == "poscon")
            lT = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(W[tr][mT], y[tr][mT])
            lC = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(W[tr][mC], y[tr][mC])
            models[f] = (lT, lC)
            ispf[te] = np.isin(lT.classes_[lT.predict_log_proba(W[te]).argmax(1)], pos_ids)
        print(kind, f"pass 1 {time.time()-t0:.0f}s", flush=True)
        # pass 2: per fold router + perturbation scoring
        for f in a.folds.split(","):
            rng = np.random.default_rng(1)
            tr = allr[src != f]; te0 = allr[src == f]
            aug = augmented_plates(df, tr, tplate, rng)
            X = np.array([descr(rr, ispf, ispc, W[rr]) for rr, _ in aug]); Y = np.array([t for _, t in aug])
            mu, sd = X.mean(0), X.std(0) + 1e-6
            lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X - mu) / sd, Y)
            lr_ns = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(((X - mu) / sd)[:, :3], Y)
            lT, lC = models[f]
            isposT = np.isin(lT.classes_, pos_ids)
            for pert in S.PERTS:
                prng = np.random.default_rng(0)
                rows, keys = S.perturb(pert, te0, df, tplate, prng)
                orig = {}
                Zte = S.build(F, rows, keys, df, kind, None, {}, orig)
                Wte = S.whiten_groups(Zte, src[rows], 0.2)
                PT = lT.predict_log_proba(Wte); PC = lC.predict_log_proba(Wte)
                ispf_te = isposT[PT.argmax(1)]
                groups = S._groups(keys)
                d = np.zeros((len(rows), 4))
                for gi in groups:
                    d[gi] = [ispf_te[gi].mean(), ispc[rows[gi]].mean(), nn_sim(Wte[gi]), np.log(len(gi))]
                pl = lr.predict_proba((d - mu) / sd)[:, 1]
                pl_ns = lr_ns.predict_proba(((d - mu) / sd)[:, :3])[:, 1]
                nsz = np.exp(d[:, 3])
                true_t = tplate[rows]
                route_acc = {"size": float(((nsz >= 250) == true_t).mean()), "learned_hard": float(((pl > 0.5) == true_t).mean()),
                             "learned_nosize": float(((pl_ns > 0.5) == true_t).mean())}

                def bl(P, cls):
                    C = cnn[rows][:, cls]; C = C - np.logaddexp.reduce(C, 1, keepdims=True)
                    Sx = P + LAM * C
                    return Sx - np.logaddexp.reduce(Sx, 1, keepdims=True)
                for vname, (ST, SC) in {"feat": (PT, PC), "blend": (bl(PT, lT.classes_), bl(PC, lC.classes_))}.items():
                    for route in ROUTES:
                        pT = {"size": (nsz >= 250).astype(float), "learned_hard": (pl > 0.5).astype(float),
                              "learned_soft": pl, "learned_nosize": (pl_ns > 0.5).astype(float)}[route]
                        P = np.zeros((len(rows), S.NUM_CLASSES), np.float32)
                        P[:, lT.classes_] += pT[:, None] * np.exp(ST)
                        P[:, lC.classes_] += (1 - pT)[:, None] * np.exp(SC)
                        r = S.subset_scores(P.argmax(1), y[rows], g[rows])
                        results.append(dict(fold=f, norm=kind, pert=pert, model=vname, route=route,
                                            image_route_acc=route_acc.get(route, route_acc["learned_hard"]), **r))
            print(kind, f, f"done {time.time()-t0:.0f}s", flush=True)
        Path(a.out).write_text(json.dumps(results))
    summarise(results)


def summarise(results):
    import pandas as pd
    R = pd.DataFrame(results)
    for model in R.model.unique():
        M = R[R.model == model]
        print(f"\n== {model}: fold-mean test-mix [worst fold] (image-weighted routing accuracy) ==")
        rows = []
        for (norm, route), H in M.groupby(["norm", "route"]):
            line = {"norm": norm, "route": route}
            for pert in S.PERTS:
                Q = H[H.pert == pert]
                m = {s: Q[s].mean() for s in S.TEST_MIX if s in Q}
                mix = sum(S.TEST_MIX[s] * m[s] for s in S.TEST_MIX if not np.isnan(m[s]))
                line[pert] = f"{mix:.3f} [{Q.test_mix.min():.3f}] ({Q.image_route_acc.mean():.3f})"
            rows.append(line)
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
