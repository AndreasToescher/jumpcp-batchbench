"""r02: per-plate assignment (lever L1) on out-of-fold logits.

No labels of the held-out source are used: plate type, POSCON mass and capacities are estimated
from plate size and the predicted probabilities only. Class sets (8 POSCON ids, 293 TARGET ids)
come from the training metadata.

Variants per plate:
  argmax   : plain argmax over 2000 classes
  mask     : argmax restricted to the classes allowed by the plate type
             (target plate -> TARGET + POSCON; compound plate -> POSCON + REST)
  hungarian: mask + capacity-constrained assignment (linear_sum_assignment with replicated columns)
  sinkhorn : mask + entropic OT with the same marginals, then argmax of the transport plan

usage: python -I assign.py <oof_dir> [--size_thr 250]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jcp_common import load_meta, subset_scores, TEST_MIX  # noqa: E402


def sinkhorn(logp, col_mass, iters=200, tau=1.0):
    """Rows sum to 1, columns sum to col_mass (rescaled to n). Returns plan (n, k)."""
    n = logp.shape[0]
    col = col_mass / col_mass.sum() * n
    K = logp / tau
    K = K - K.max(1, keepdims=True)
    lu = np.zeros(n); lv = np.zeros(K.shape[1])
    lc = np.log(np.maximum(col, 1e-12))
    for _ in range(iters):
        lu = -np.logaddexp.reduce(K + lv[None], axis=1)
        lv = lc - np.logaddexp.reduce(K + lu[:, None], axis=0)
    return K + lu[:, None] + lv[None]


def assign_plate(logp, pos_ids, tgt_ids, size_thr, method):
    """logp: (n, 2000) log-softmax. Returns predicted class ids (n,)."""
    n = len(logp)
    is_target_plate = n >= size_thr
    if method == "argmax":
        return logp.argmax(1), is_target_plate
    if is_target_plate:
        cls = np.concatenate([tgt_ids, pos_ids])
        sub = logp[:, cls]
        # POSCON count estimate = images whose masked argmax is a POSCON (robust to calibration)
        n_pc = max(float((sub.argmax(1) >= len(tgt_ids)).sum()), 1.0)
        if method == "mask":
            return cls[sub.argmax(1)], True
        n_t = max(n - n_pc, 1.0)
        cap = np.concatenate([np.full(len(tgt_ids), n_t / len(tgt_ids)), np.full(len(pos_ids), max(n_pc, 1.0) / len(pos_ids))])
        if method == "sinkhorn":
            return cls[sinkhorn(sub, cap).argmax(1)], True
        reps = np.ceil(cap - 1e-9).astype(int)               # TARGET: upper bound ceil(expected copies)
        reps[len(tgt_ids):] += 1                             # POSCON: one slot of slack (mass is estimated)
        cols = np.repeat(np.arange(len(cls)), reps)
        r, c = linear_sum_assignment(-sub[:, cols])
        out = np.empty(n, int); out[r] = cls[cols[c]]
        return out, True
    # compound plate: POSCONs balanced, REST as one slack column (label = best REST class)
    rest_mask = np.ones(logp.shape[1], bool); rest_mask[pos_ids] = False; rest_mask[tgt_ids] = False
    rest_lp = logp[:, rest_mask]
    rest_ids = np.where(rest_mask)[0]
    rest_best = rest_ids[rest_lp.argmax(1)]
    rest_max = rest_lp.max(1)                        # slack score = best REST class (argmax-consistent)
    sub = np.concatenate([logp[:, pos_ids], rest_max[:, None]], 1)
    n_pc = max(float((sub.argmax(1) < len(pos_ids)).sum()), 1.0)
    if method == "mask":
        k = sub.argmax(1)
        return np.where(k < len(pos_ids), pos_ids[np.minimum(k, len(pos_ids) - 1)], rest_best), False
    n_r = max(n - n_pc, 0.5)
    cap = np.concatenate([np.full(len(pos_ids), max(n_pc, 1.0) / len(pos_ids)), [n_r]])
    if method == "sinkhorn":
        k = sinkhorn(sub, cap).argmax(1)
    else:
        reps = np.ceil(cap + 1e-9).astype(int); reps[:-1] += 1; reps[-1] = n
        cols = np.repeat(np.arange(len(cap)), reps)
        r, c = linear_sum_assignment(-sub[:, cols])
        k = np.empty(n, int); k[r] = cols[c]
    return np.where(k < len(pos_ids), pos_ids[np.minimum(k, len(pos_ids) - 1)], rest_best), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof_dir")
    ap.add_argument("--size_thr", type=int, default=250)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = Path(a.oof_dir)
    df, _ = load_meta(200)
    pos_ids = np.sort(df.loc[df.group == "poscon", "label"].unique())
    tgt_ids = np.sort(df.loc[df.group == "target", "label"].unique())
    methods = ["argmax", "mask", "hungarian", "sinkhorn"]
    allpred = {m: [] for m in methods}; ally, allg, rows = [], [], []
    for mf in sorted(d.glob("*_metrics.json")):
        fold = mf.name.replace("_metrics.json", "")
        idx = np.load(d / f"{fold}_idx.npy")
        lo = np.load(d / f"{fold}_logits.npy").astype(np.float32)
        logp = log_softmax(lo, axis=1)
        sub = df.iloc[idx]
        y, g = sub.label.values, sub.group.values
        res = {"fold": fold}
        type_ok = []
        for m in methods:
            pred = np.empty(len(idx), int)
            for pk, loc in sub.groupby("plate_key").indices.items():
                pred[loc], is_t = assign_plate(logp[loc], pos_ids, tgt_ids, a.size_thr, m)
                if m == "mask":
                    type_ok.append(is_t == (g[loc] == "target").any())
            res[m] = subset_scores(pred, y, g)
            allpred[m].append(pred)
        res["plate_type_acc"] = float(np.mean(type_ok))
        rows.append(res); ally.append(y); allg.append(g)
        print(fold, " ".join(f"{m}: mix {res[m]['test_mix']:.3f} pc {res[m].get('poscon', float('nan')):.3f} "
                             f"tg {res[m].get('target', float('nan')):.3f}" for m in methods),
              f"type_acc {res['plate_type_acc']:.3f}", flush=True)
    y = np.concatenate(ally); g = np.concatenate(allg)
    pooled = {m: subset_scores(np.concatenate(allpred[m]), y, g) for m in methods}
    # mean over folds of the per-subset accuracies (TARGET only over folds that have it)
    mean = {}
    for m in methods:
        mean[m] = {s: float(np.nanmean([r[m].get(s, np.nan) for r in rows])) for s in TEST_MIX}
        mean[m]["test_mix"] = sum(TEST_MIX[s] * mean[m][s] for s in TEST_MIX)
    print("\nmean over folds (test-mix from fold-mean subset accuracies):")
    for m in methods:
        print(f"  {m:10s} " + " ".join(f"{k} {v:.3f}" for k, v in mean[m].items()))
    out = Path(a.out) if a.out else Path(__file__).parent / f"results_{d.name}.json"
    out.write_text(json.dumps({"folds": rows, "pooled": pooled, "fold_mean": mean, "size_thr": a.size_thr}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
