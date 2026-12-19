"""r08a: dihedral TTA (8 flips/transposes) for the plate-BN CNN, through the shipped jcp_pipeline.cnn_log_probs.

Per fold and model (r05 plain, r07_aug augmented; both LOSO fold models, trained without the fold):
CNN argmax test-mix with tta=1 vs tta=8, plus the full submission blend (features + CNN, learned router, lam 3)
with heads fitted without the fold. Logits saved to data/r08/tta_<model>_<fold>_<tta>.npy.

usage: python -I tta_screen.py --folds source_3,source_7 --models r05,r07_aug
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(HERE.parent / "r07_final"))
sys.path.insert(0, str(HERE.parent / "r07a_stress"))
from jcp_common import load_meta, paths, subset_scores, SOURCES, NUM_CLASSES  # noqa: E402
import jcp_pipeline as JP  # noqa: E402
from fit_heads import fit  # noqa: E402
from scipy.special import log_softmax  # noqa: E402

D = ROOT / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="source_3,source_7")
    ap.add_argument("--models", default="r05,r07_aug")
    a = ap.parse_args()
    out = D / "r08"; out.mkdir(exist_ok=True)
    df, neg = load_meta(500)
    y, g, src = df.label.values, df.group.values, df.source_id.values
    tplate = df.groupby("plate_key").image_id.transform("size").values >= 250
    pos_ids = np.sort(df.loc[g == "poscon", "label"].unique())
    p = paths(500)
    images = np.load(p["images"], mmap_mode="r")
    nd = p["neg_images"].parent
    neg = neg.iloc[np.load(nd / "negsub20_idx.npy")].reset_index(drop=True)
    neg_images = np.load(nd / "negsub20_images.npy", mmap_mode="r")
    F = np.load(D / "r06" / "train_feats.npy", mmap_mode="r")
    batch = src + "/" + df.batch_id.values
    W = np.zeros((len(df), F.shape[2]), np.float32)
    for s in SOURCES:
        r = np.where(src == s)[0]
        W[r] = JP.feature_profiles(np.asarray(F[r]), df.plate_key.values[r], batch[r], src[r])
    oof = np.full((len(df), NUM_CLASSES), -1e4, np.float32)
    for f in SOURCES:
        oof[np.load(D / "r05" / f"{f}_idx.npy")] = log_softmax(np.load(D / "r05" / f"{f}_logits.npy").astype(np.float32), 1)
    res = []
    for fold in a.folds.split(","):
        H = fit([s for s in SOURCES if s != fold], W, df, tplate, oof, pos_ids)
        te = np.where(src == fold)[0]
        ne = np.where(neg.source_id.values == fold)[0]
        X = np.asarray(images[te]); XN = np.asarray(neg_images[ne])
        pk = df.plate_key.values[te]
        for model in a.models.split(","):
            for tta in (1, 8):
                t0 = time.time()
                C = JP.cnn_log_probs([D / model / f"{fold}_model.pt"], X, pk, src[te], XN,
                                     neg.plate_key.values[ne], neg.source_id.values[ne], tta=tta)
                np.save(out / f"tta_{model}_{fold}_{tta}.npy", C.astype(np.float16))
                rc = subset_scores(C.argmax(1), y[te], g[te])
                lp, _ = JP.combine(W[te], C, pk, H, 3.0)
                rb = subset_scores(lp.argmax(1), y[te], g[te])
                r = dict(fold=fold, model=model, tta=tta, cnn=rc["test_mix"], cnn_target=rc.get("target"),
                         blend=rb["test_mix"], blend_target=rb.get("target"), seconds=time.time() - t0)
                res.append(r)
                print(json.dumps(r), flush=True)
    (HERE / "tta_screen.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
