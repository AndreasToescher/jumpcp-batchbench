"""r04a: profiling-style head on r01 CNN embeddings.

For one LOSO fold model (trained without the held-out source):
  1. embed every treated image and every negcon (per-plate BN groups, as at test time)
  2. per plate: subtract the mean negcon embedding of that plate            (plate centring)
  3. per source: whiten with the negcon covariance of that source (TVN-style, shrinkage eps)
  4. L2-normalise, fit LDA (shrinkage) on the training sources, predict the held-out source
Only unlabeled data of the held-out source (its images and negcons) enter steps 2-3.

usage: python -I embed_lda.py --r01 <r01_dir> --fold source_2 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "r01_baseline"))
from jcp_common import load_meta, load_images, negcon_stats, subset_scores, NUM_CLASSES  # noqa: E402
from train_loso import build_model, PlateBN, to_gpu_norm  # noqa: E402


@torch.no_grad()
def embed_all(model, df, neg, images, neg_images, stats, dev, max_neg=64, chunk=512):
    """Embeddings of all treated images and all negcons; each plate forms its BN group
    (treated + <= max_neg negcons). Negcons beyond max_neg are embedded with the plate's group statistics
    approximated by a second pass group of the same plate."""
    model.eval()
    emb = np.zeros((len(df), 512), np.float32)
    nemb = np.zeros((len(neg), 512), np.float32)
    neg_by_plate = neg.groupby("plate_key").indices
    rng = np.random.default_rng(0)
    plates = df.groupby("plate_key").indices
    for pk in sorted(set(plates) | set(neg_by_plate)):
        ti = np.sort(plates.get(pk, np.array([], int)))
        ni = np.sort(neg_by_plate.get(pk, np.array([], int)))
        ctx = np.sort(rng.permutation(ni)[:max_neg])
        rest = np.setdiff1d(ni, ctx)
        mu, sd = stats[pk]
        # pass 1: treated + context negcons
        if not len(ti):  # negcon-only plate: groups of <= 384 negcons
            for s in range(0, len(ni), 384):
                nemb[ni[s:s + 384]] = _fwd(model, neg_images[ni[s:s + 384]], mu, sd, dev)
            continue
        f = _fwd(model, np.concatenate([images[ti], neg_images[ctx]], 0), mu, sd, dev)
        emb[ti] = f[:len(ti)]; nemb[ctx] = f[len(ti):]
        # remaining negcons: embed in chunks together with the treated images (same plate statistics)
        for s in range(0, len(rest), chunk):
            r = rest[s:s + chunk]
            f = _fwd(model, np.concatenate([images[ti], neg_images[r]], 0), mu, sd, dev)
            nemb[r] = f[len(ti):]
    return emb, nemb


def _fwd(model, x, mu, sd, dev):
    xt = to_gpu_norm(x, np.repeat(mu[None], len(x), 0), np.repeat(sd[None], len(x), 0), dev)
    xt = xt.contiguous(memory_format=torch.channels_last)
    PlateBN.group_size = len(xt)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f = model.forward_head(model.forward_features(xt), pre_logits=True)
    PlateBN.group_size = None
    return f.float().cpu().numpy()


def normalise(emb, nemb, df, neg, eps=10.0):
    out = emb.copy()
    neg_by_plate = neg.groupby("plate_key").indices
    nc = nemb.copy()
    for pk, ti in df.groupby("plate_key").indices.items():
        ni = neg_by_plate.get(pk)
        if ni is None:  # no negcons on this plate: centre on the plate's own median
            c = np.median(emb[ti], 0)
        else:
            c = nemb[ni].mean(0)
        out[ti] -= c
    for pk, ni in neg_by_plate.items():
        nc[ni] -= nemb[ni].mean(0)
    neg_src = neg.groupby("source_id").indices
    for s, ti in df.groupby("source_id").indices.items():
        z = nc[neg_src[s]]
        cov = np.cov(z, rowvar=False)
        w, v = np.linalg.eigh(cov)
        W = (v / np.sqrt(w + eps * w.mean())) @ v.T          # ZCA: rotate back, comparable across sources
        out[ti] = out[ti] @ W
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r01", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    df, neg = load_meta(200)
    images, neg_images = load_images(200, in_ram=False)
    stats = negcon_stats(neg_images, neg, df.plate_key.unique())
    model = build_model().to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(Path(a.r01) / f"{a.fold}_model.pt", map_location=dev))
    t0 = time.time()
    cache = out / f"{a.fold}_allemb.npz"
    if cache.exists():
        z = np.load(cache); emb, nemb = z["emb"], z["nemb"]
    else:
        emb, nemb = embed_all(model, df, neg, images, neg_images, stats, dev)
        np.savez(cache, emb=emb.astype(np.float16), nemb=nemb.astype(np.float16))
    print(f"embedded in {time.time()-t0:.0f}s", flush=True)
    emb = emb.astype(np.float32); nemb = nemb.astype(np.float32)
    res = {}
    for name, Z in [("raw", emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6)),
                    ("centre+whiten", normalise(emb, nemb, df, neg))]:
        tr = (df.source_id != a.fold).values
        te = ~tr
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.1)
        lda.fit(Z[tr], df.label.values[tr])
        P = lda.predict_log_proba(Z[te])
        full = np.full((te.sum(), NUM_CLASSES), -1e4, np.float32)
        full[:, lda.classes_] = P
        pred = full.argmax(1)
        r = subset_scores(pred, df.label.values[te], df.group.values[te])
        res[name] = r
        print(name, json.dumps(r), flush=True)
        # r02-compatible layout: <out>/<variant>/<fold>_{idx,logits,metrics}
        vd = out / name.replace("+", "_"); vd.mkdir(exist_ok=True)
        np.save(vd / f"{a.fold}_logits.npy", full.astype(np.float16))
        np.save(vd / f"{a.fold}_idx.npy", np.where(te)[0])
        (vd / f"{a.fold}_metrics.json").write_text(json.dumps(r, indent=1))
    (out / f"{a.fold}_metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
