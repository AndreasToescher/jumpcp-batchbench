"""r03: cross-plate prototype EM inside each held-out source (lever L2), on top of r02 assignment.

For source s, plates p, images i with embedding e_i (L2-normalised) and log-probs logp_ik:
  0. L = per-plate Hungarian assignment (r02)
  1. leave-one-plate-out prototypes  mu_k^(-p) = normalise( sum_{i not in p, L_i = k} e_i )
  2. score_ik = logp_ik + beta * cos(e_i, mu_k^(-p)) / T      (classes without a prototype keep logp)
  3. re-run the per-plate assignment on score, go to 1 (n_iter times)
Labels of the held-out source are never used.

usage: python -I proto.py <oof_dir> [--beta 1 --T 0.1 --iters 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "r02_assignment"))
from jcp_common import load_meta, subset_scores, TEST_MIX  # noqa: E402
from assign import assign_plate  # noqa: E402


def run_source(logp, emb, plate_keys, pos_ids, tgt_ids, size_thr, beta, T, iters, method="hungarian"):
    e = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6)
    plates = {pk: np.where(plate_keys == pk)[0] for pk in np.unique(plate_keys)}
    pred = np.empty(len(logp), int)
    for loc in plates.values():
        pred[loc], _ = assign_plate(logp[loc], pos_ids, tgt_ids, size_thr, method)
    hist = [pred.copy()]
    K = logp.shape[1]
    for _ in range(iters):
        tot = np.zeros((K, e.shape[1]), np.float32)
        np.add.at(tot, pred, e)
        new = np.empty_like(pred)
        for pk, loc in plates.items():
            own = np.zeros_like(tot)
            np.add.at(own, pred[loc], e[loc])
            mu = tot - own                                         # leave this plate out
            nrm = np.linalg.norm(mu, axis=1)
            has = nrm > 1e-6
            mu[has] /= nrm[has, None]
            sim = e[loc] @ mu.T                                    # (n_p, K)
            score = logp[loc] + np.where(has[None], beta * sim / T, 0.0)
            new[loc], _ = assign_plate(score, pos_ids, tgt_ids, size_thr, method)
        pred = new
        hist.append(pred.copy())
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof_dir")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=0.1)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--size_thr", type=int, default=250)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = Path(a.oof_dir)
    df, _ = load_meta(200)
    pos_ids = np.sort(df.loc[df.group == "poscon", "label"].unique())
    tgt_ids = np.sort(df.loc[df.group == "target", "label"].unique())
    rows = []
    for mf in sorted(d.glob("*_metrics.json")):
        fold = mf.name.replace("_metrics.json", "")
        idx = np.load(d / f"{fold}_idx.npy")
        logp = log_softmax(np.load(d / f"{fold}_logits.npy").astype(np.float32), axis=1)
        emb = np.load(d / f"{fold}_emb.npy").astype(np.float32)
        sub = df.iloc[idx]
        hist = run_source(logp, emb, sub.plate_key.values, pos_ids, tgt_ids, a.size_thr, a.beta, a.T, a.iters)
        res = {"fold": fold, "iters": [subset_scores(h, sub.label.values, sub.group.values) for h in hist]}
        rows.append(res)
        print(fold, " | ".join(f"it{i}: mix {r['test_mix']:.3f} pc {r.get('poscon', np.nan):.3f} tg {r.get('target', np.nan):.3f}"
                               for i, r in enumerate(res["iters"])), flush=True)
    mean = []
    for i in range(a.iters + 1):
        m = {s: float(np.nanmean([r["iters"][i].get(s, np.nan) for r in rows])) for s in TEST_MIX}
        m["test_mix"] = sum(TEST_MIX[s] * m[s] for s in TEST_MIX)
        mean.append(m)
        print(f"fold-mean it{i}: " + " ".join(f"{k} {v:.3f}" for k, v in m.items()))
    out = Path(a.out) if a.out else HERE / f"results_{d.name}_b{a.beta}_T{a.T}.json"
    out.write_text(json.dumps({"folds": rows, "fold_mean": mean, "args": vars(a)}, indent=1))


if __name__ == "__main__":
    main()
