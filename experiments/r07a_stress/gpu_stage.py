"""r07a GPU stage: r05 fold models evaluated on perturbed held-out sources.
Image perturbations (perturb_images.IMAGE_PERTS) change pixels of treated images and negcons (negcon stats recomputed);
grouping perturbations (stress.PERTS) change the plate groups the CNN's plate BN statistics are computed on
(merged plates use the union of their negcons). Writes data/r07a/cnn_<fold>_<pert>_{logits,rows,keys}.npy.
usage: python -I gpu_stage.py --folds source_2,source_3 [--perts ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "r01_baseline"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from jcp_common import load_meta, load_images, negcon_stats, paths, subset_scores, NUM_CLASSES  # noqa: E402
from train_loso import build_model, _forward_plate  # noqa: E402
import perturb_images as PI  # noqa: E402
import stress as S  # noqa: E402

D = HERE.parents[1] / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="source_2,source_3,source_5,source_7")
    ap.add_argument("--perts", default="none," + ",".join(PI.IMAGE_PERTS) + ",sub50,tgt_drop30,cmp_merge8,cmp_pos50")
    ap.add_argument("--ctx", type=int, default=96)
    ap.add_argument("--max_neg", type=int, default=64)
    ap.add_argument("--models", default="r05", help="model dir under data/")
    ap.add_argument("--tag", default="", help="output prefix tag, e.g. aug_")
    a = ap.parse_args()
    out = D / "r07a"; out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    df, neg = load_meta(500)
    images, _ = load_images(500, in_ram=False)
    nd = paths(500)["neg_images"].parent
    neg = neg.iloc[np.load(nd / "negsub20_idx.npy")].reset_index(drop=True)
    neg_images = np.load(nd / "negsub20_images.npy", mmap_mode="r")
    size = df.groupby("plate_key").image_id.transform("size").values
    tplate = size >= 250
    neg_by_plate = neg.groupby("plate_key").indices
    for fold in a.folds.split(","):
        model = build_model().to(dev).to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(D / a.models / f"{fold}_model.pt", map_location=dev))
        model.eval()
        te0 = np.where(df.source_id.values == fold)[0]
        for pert in a.perts.split(","):
            stem = out / f"cnn_{a.tag}{fold}_{pert}"
            if Path(f"{stem}_logits.npy").exists():
                continue
            t0 = time.time()
            img_kind = pert if pert in PI.IMAGE_PERTS else "none"
            grp_kind = pert if pert in S.PERTS else "none"
            rows, keys = S.perturb(grp_kind, te0, df, tplate, np.random.default_rng(0))
            imv = PI.View(images, img_kind); nv = PI.View(neg_images, img_kind)
            # negcons per new plate = union over the original plates it contains
            members = {}
            for r, k in zip(rows, keys):
                members.setdefault(k, set()).add(df.plate_key.values[r])
            logits = np.zeros((len(rows), NUM_CLASSES), np.float16)
            rng = np.random.default_rng(0)
            for k, origs in members.items():
                loc = np.where(keys == k)[0]
                nix = np.concatenate([neg_by_plate.get(p, np.array([], int)) for p in sorted(origs)]).astype(int)
                if len(nix) == 0:  # fall back to the source's negcons
                    nix = np.where(neg.source_id.values == fold)[0]
                    nix = rng.permutation(nix)[:64]
                nst = np.sort(rng.permutation(nix)[:a.max_neg])
                x_neg = nv[nst]
                xs = x_neg[:, ::5, ::5].reshape(-1, 5).astype(np.float32)
                mu, sd = xs.mean(0), xs.std(0)
                order = np.argsort(rows[loc])
                x = np.concatenate([imv[rows[loc][order]], x_neg], 0)
                f, lo = _forward_plate(model, x, mu, sd, dev, ctx_n=a.ctx)
                logits[loc[order]] = lo[:len(loc)].cpu().numpy().astype(np.float16)
            np.save(f"{stem}_logits.npy", logits); np.save(f"{stem}_rows.npy", rows)
            np.save(f"{stem}_keys.npy", keys.astype(str))
            r = subset_scores(logits.astype(np.float32).argmax(1), df.label.values[rows], df.group.values[rows])
            print(fold, pert, f"argmax mix {r['test_mix']:.3f} pc {r.get('poscon', np.nan):.3f} "
                  f"tg {r.get('target', np.nan):.3f}  {time.time()-t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
