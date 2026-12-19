"""r07a stage 1: robustness of the r06 feature pipeline (and its blend with the r05 CNN) to private-set shifts.

Perturbations act on the held-out source only (its plate grouping / composition); training sources are untouched:
  none          as is
  sub50         random 50 % of the images of every plate           (smaller plates, noisier plate statistics)
  tgt_drop30    target plates lose 30 % of their images             (~224 images: size routing fails)
  tgt_merge2    target plates merged in pairs within a batch       (~640 images, duplicates: like the larger test plates)
  cmp_merge2    compound plates merged in pairs within a batch     (~76 images)
  cmp_merge8    compound plates merged in groups of 8              (~300 images: size routing fails)
  cmp_pos50     compound plates lose 50 % of their POSCON images   (composition shift towards REST)
Normalisation (per plate, robust z-score of signed-log features, tile mean):
  plate         median / MAD of the plate's treated images         (r06)
  shrunk        plate stats shrunk to the batch stats, w = n / (n + 16)
  hybrid        location = median of the plate's negcons, scale = MAD of the treated images
Whitening per source (no plate-type dependence). Routing between the target-plate LDA (301 classes) and the
compound-plate LDA (8 POSCONs):
  size          plate size >= 250                                    (r06, #1 entry)
  content       s < 0.3, s = share of plate images the target LDA assigns to a POSCON class
  soft          p_T = sigmoid((0.3 - s) / 0.07), probabilities mixed
CNN blend (folds with r05 logits): per model log p_LDA + lam * log p_CNN (renormalised on its classes), lam = 2.
Caveat: CNN logits are the unperturbed ones (the CNN's plate-BN statistics would also change; GPU stage later).

usage: python -I stress.py [--folds ...] [--r05 data/r05]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, expit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "r04b_plate_lda"))
from jcp_common import load_meta, paths, subset_scores, TEST_MIX, SOURCES, NUM_CLASSES  # noqa: E402
from plate_lda import whiten_groups, _groups  # noqa: E402

D = HERE.parents[1] / "data"
PERTS = ["none", "sub50", "tgt_drop30", "tgt_merge2", "cmp_merge2", "cmp_merge8", "cmp_pos50"]
NORMS = ["plate", "shrunk", "hybrid"]
ROUTES = ["size", "content", "soft"]
LAM = 2.0


def slog(F):
    return np.sign(F) * np.log1p(np.abs(F))


def perturb(name, rows, df, tplate, rng):
    """rows: held-out row ids. Returns (kept rows, new plate key per kept row)."""
    pk = df.plate_key.values[rows].astype(object)
    batch = (df.source_id.values[rows] + "/" + df.batch_id.values[rows]).astype(object)
    tp = tplate[rows]
    g = df.group.values[rows]
    keep = np.ones(len(rows), bool)
    new = pk.copy()
    if name == "sub50":
        keep = rng.random(len(rows)) < 0.5
    elif name == "tgt_drop30":
        keep = ~tp | (rng.random(len(rows)) >= 0.3)
    elif name == "cmp_pos50":
        keep = tp | (g != "poscon") | (rng.random(len(rows)) >= 0.5)
    elif name in ("tgt_merge2", "cmp_merge2", "cmp_merge8"):
        k = {"tgt_merge2": 2, "cmp_merge2": 2, "cmp_merge8": 8}[name]
        sel = tp if name.startswith("tgt") else ~tp
        for b in np.unique(batch[sel]):
            plates = sorted(set(pk[sel & (batch == b)]))
            rng.shuffle(plates)
            for i, p in enumerate(plates):
                new[pk == p] = f"{b}/merged{name}{i // k}"
    return rows[keep], new[keep]


def norm_rows(F, groups, kind, batch_of_group=None, ref=None):
    """F (n, T, d) rows of one set; groups list of row-index arrays -> Z (n, d) tile-mean robust z-scores."""
    n, T, d = F.shape
    Z = np.empty((n, T, d), np.float32)
    stats = []
    for idx in groups:
        X = F[idx].reshape(-1, d)
        med = np.median(X, 0); mad = 1.4826 * np.median(np.abs(X - med), 0)
        stats.append((med, mad, len(idx)))
    if kind == "shrunk":
        bstats = {}
        for b in set(batch_of_group):
            ii = np.concatenate([groups[j] for j in range(len(groups)) if batch_of_group[j] == b])
            X = F[ii].reshape(-1, d)
            med = np.median(X, 0); bstats[b] = (med, 1.4826 * np.median(np.abs(X - med), 0))
    for j, idx in enumerate(groups):
        med, mad, m = stats[j]
        if kind == "shrunk":
            w = m / (m + 16.0)
            bm, bd = bstats[batch_of_group[j]]
            med, mad = w * med + (1 - w) * bm, w * mad + (1 - w) * bd
        elif kind == "hybrid" and ref is not None and ref[j] is not None:
            med = np.median(ref[j].reshape(-1, d), 0)
        Z[idx] = (F[idx] - med) / (mad + 1e-3 * np.abs(med) + 1e-6)
    return np.clip(Z, -20, 20).mean(1)


def build(F, rows, keys, df, kind, negF, neg_by_plate, orig_plates_of):
    groups = _groups(keys)
    gkeys = [keys[gi[0]] for gi in groups]
    gidx = [rows[gi] for gi in groups]
    batch = [df.source_id.values[gi[0]] + "/" + df.batch_id.values[gi[0]] for gi in gidx]
    ref = None
    if kind == "hybrid":
        ref = []
        for k in gkeys:
            nr = [neg_by_plate[p] for p in orig_plates_of.get(k, [k]) if p in neg_by_plate]
            ref.append(negF[np.concatenate(nr)] if nr and sum(map(len, nr)) >= 8 else None)
    Zl = norm_rows(F[rows], groups, kind, batch, ref)
    return Zl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=",".join(SOURCES))
    ap.add_argument("--r05", default=str(D / "r05"))
    ap.add_argument("--out", default=str(HERE / "stage1.json"))
    a = ap.parse_args()
    df, neg = load_meta(500)
    nsub = np.load(paths(500)["neg_images"].parent / "negsub20_idx.npy")
    neg = neg.iloc[nsub].reset_index(drop=True)
    neg_by_plate = {k: v for k, v in neg.groupby("plate_key").indices.items()}
    y, g = df.label.values, df.group.values
    size = df.groupby("plate_key").image_id.transform("size").values
    tplate = size >= 250
    F = slog(np.load(D / "r06" / "train_feats.npy").astype(np.float32))
    negF = slog(np.load(D / "r06" / "negsub20_feats.npy").astype(np.float32))
    pos_ids = np.sort(df.loc[df.group == "poscon", "label"].unique())
    src = df.source_id.values
    all_rows = np.arange(len(df))
    results = []
    for fold in a.folds.split(","):
        t0 = time.time()
        tr_rows = all_rows[src != fold]
        te_rows0 = all_rows[src == fold]
        cnn = None
        lp = Path(a.r05) / f"{fold}_logits.npy"
        if lp.exists():
            lo = log_softmax(np.load(lp).astype(np.float32), 1)
            cnn = np.full((len(df), NUM_CLASSES), -1e4, np.float32)
            cnn[np.load(Path(a.r05) / f"{fold}_idx.npy")] = lo
        for kind in NORMS:
            # training side: true plates, fixed per (fold, norm)
            trk = df.plate_key.values[tr_rows]
            Ztr = build(F, tr_rows, trk, df, kind, negF, neg_by_plate, {})
            Wtr = whiten_groups(Ztr, src[tr_rows], 0.2)
            mT = tplate[tr_rows] & np.isin(g[tr_rows], ["target", "poscon"])
            mC = ~tplate[tr_rows] & (g[tr_rows] == "poscon")
            ldaT = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Wtr[mT], y[tr_rows][mT])
            ldaC = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Wtr[mC], y[tr_rows][mC])
            isposT = np.isin(ldaT.classes_, pos_ids)
            for pert in PERTS:
                rng = np.random.default_rng(0)
                rows, keys = perturb(pert, te_rows0, df, tplate, rng)
                orig = {}
                for r, k in zip(rows, keys):
                    orig.setdefault(k, set()).add(df.plate_key.values[r])
                Zte = build(F, rows, keys, df, kind, negF, neg_by_plate, orig)
                Wte = whiten_groups(Zte, src[rows], 0.2)
                PT = ldaT.predict_log_proba(Wte); PC = ldaC.predict_log_proba(Wte)
                sizes = {k: v for k, v in zip(*np.unique(keys, return_counts=True))}
                nsz = np.array([sizes[k] for k in keys])
                share = {}
                for gi in _groups(keys):
                    share[keys[gi[0]]] = float(isposT[PT[gi].argmax(1)].mean())
                s = np.array([share[k] for k in keys])
                variants = {"feat": (PT, PC)}
                if cnn is not None:
                    def bl(P, cls):
                        C = cnn[rows][:, cls]; C = C - np.logaddexp.reduce(C, 1, keepdims=True)
                        S = P + LAM * C
                        return S - np.logaddexp.reduce(S, 1, keepdims=True)
                    variants["blend"] = (bl(PT, ldaT.classes_), bl(PC, ldaC.classes_))
                for vname, (ST, SC) in variants.items():
                    for route in ROUTES:
                        if route == "size":
                            pT = (nsz >= 250).astype(float)
                        elif route == "content":
                            pT = (s < 0.3).astype(float)
                        else:
                            pT = expit((0.3 - s) / 0.07)
                        P = np.zeros((len(rows), NUM_CLASSES), np.float32)
                        P[:, ldaT.classes_] += pT[:, None] * np.exp(ST)
                        P[:, ldaC.classes_] += (1 - pT)[:, None] * np.exp(SC)
                        r = subset_scores(P.argmax(1), y[rows], g[rows])
                        results.append(dict(fold=fold, norm=kind, pert=pert, model=vname, route=route, **r))
            print(f"{fold} {kind} done {time.time()-t0:.0f}s", flush=True)
        Path(a.out).write_text(json.dumps(results))
    summarise(results)


def summarise(results):
    import pandas as pd
    R = pd.DataFrame(results)
    for model in R.model.unique():
        M = R[R.model == model]
        folds = sorted(M.fold.unique())
        print(f"\n== {model} (folds: {len(folds)}) fold-mean test-mix [worst fold] ==")
        rows = []
        for (norm, route), H in M.groupby(["norm", "route"]):
            line = {"norm": norm, "route": route}
            for pert in PERTS:
                Q = H[H.pert == pert]
                m = {s: Q[s].mean() for s in TEST_MIX if s in Q}
                mix = sum(TEST_MIX[s] * m[s] for s in TEST_MIX if s in m and not np.isnan(m[s]))
                line[pert] = f"{mix:.3f} [{Q.test_mix.min():.3f}]"
            rows.append(line)
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
