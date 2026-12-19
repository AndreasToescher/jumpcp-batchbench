"""r06 screen 2: feature scales (500 / 200 / both) and plate normalisation reference (treated images vs negcons).
Tile-sample LDA (best of screen 1). usage: python -I variants2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "r04b_plate_lda"))
sys.path.insert(0, str(HERE))
from jcp_common import load_meta, paths  # noqa: E402
from plate_lda import whiten_groups, _groups  # noqa: E402
from variants import run, signed_log  # noqa: E402

D = HERE.parents[1] / "data" / "r06"


def plate_z_ref(F, keys, ref, ref_keys):
    """Robust z-score per plate with median/MAD taken from `ref` rows of the same plate (fallback: own rows)."""
    Z = np.empty_like(F)
    rg = {k: idx for k, idx in zip(*_keyed(ref_keys))}
    for k, idx in zip(*_keyed(keys)):
        R = ref[rg[k]] if k in rg and len(rg[k]) >= 8 else F[idx]
        med = np.median(R, 0)
        mad = 1.4826 * np.median(np.abs(R - med), 0)
        Z[idx] = (F[idx] - med) / (mad + 1e-3 * np.abs(med) + 1e-6)
    return np.clip(Z, -20, 20)


def _keyed(keys):
    gs = _groups(keys)
    return [keys[g[0]] for g in gs], gs


def main():
    df, neg = load_meta(500)
    nsub = np.load(paths(500)["neg_images"].parent / "negsub20_idx.npy")
    neg = neg.iloc[nsub].reset_index(drop=True)
    y, g, keys = df.label.values, df.group.values, df.plate_key.values
    size = df.groupby("plate_key").image_id.transform("size").values
    tplate = size >= 250
    grp = df.source_id.values + np.where(tplate, "/T", "/C")
    F500 = signed_log(np.load(D / "train_feats.npy").astype(np.float32))
    F200 = signed_log(np.load(D / "train_feats200.npy").astype(np.float32))
    N500 = signed_log(np.load(D / "negsub20_feats.npy").astype(np.float32))
    res = {}

    def tiles_w(F, Nref=None):
        N, T, d = F.shape
        if Nref is None:
            from plate_lda import plate_z
            Zt = plate_z(F.reshape(N * T, d), np.repeat(keys, T)).reshape(N, T, d)
        else:
            Zt = plate_z_ref(F.reshape(N * T, d), np.repeat(keys, T), Nref.reshape(-1, d),
                             np.repeat(neg.plate_key.values, Nref.shape[1])).reshape(N, T, d)
        return np.stack([whiten_groups(Zt[:, t], grp, 0.2) for t in range(T)], 1)

    for name, fn in [("500", lambda: tiles_w(F500)),
                     ("200", lambda: tiles_w(F200)),
                     ("500+200", lambda: np.concatenate([tiles_w(F500), tiles_w(F200)], 2)),
                     ("500 negref", lambda: tiles_w(F500, N500))]:
        Wt = fn()
        res[name] = run(None, df, tplate, y, g, Wt=Wt)
        print(name, json.dumps(res[name]), flush=True)
    (HERE / "variants2.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
