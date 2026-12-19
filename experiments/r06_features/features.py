"""r06: own hand-crafted Cell Painting features at native 500 px resolution.

Idea credit: hand-crafted features + per-plate robust z-scores + per-group whitening + LDA come from
CellProfiler-style profiling (Caicedo et al. 2017) and the BatchBench #1 entry batchbench-simple
(D. Probst). This file is our own implementation; it does not reuse their code.

Per 250x250 tile (4 per image), all on the native-resolution uint8 image:
  segmentation  nuclei = Otsu on smoothed DNA (rejected if the classes are not separated),
                split by distance-transform watershed; cells = watershed of the summed
                non-DNA stains from the nuclei seeds, restricted to an Otsu cell mask
  per cell      nucleus/cell morphology, per-channel mean intensity in nucleus / cytoplasm,
                aggregated over the tile's cells by median and IQR
  per channel   background-corrected intensity quantiles, nucleus/cytoplasm ratios,
                radial profile around nuclei, granularity spectrum (grey openings),
                spot density (LoG maxima), gradient energy, GLCM texture
  cross-channel Pearson correlation inside cells and in the cytoplasm
Output: (N, 4, F) float32. Run as a script on a .npy stack (memory-mapped) with joblib.

usage: python -I features.py <images.npy> <out.npy> [--n_jobs 40] [--limit N]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from skimage.feature import graycomatrix, graycoprops, peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops_table
from skimage.segmentation import watershed

TILE = 250
RADIAL = (-6, -2, 0, 3, 8, 15, 30)          # px from the nuclear edge (negative = inside), native res
GRAN = (3, 5, 9, 15, 23)                    # grey-opening sizes for the granularity spectrum
MIN_NUC = 40                                # px, smallest nucleus kept
SEP = 4.0                                   # Otsu class separation in background sds for a valid DNA split
MORPH = ("area", "eccentricity", "solidity", "major_axis_length", "minor_axis_length", "perimeter")


def _otsu_mask(a):
    if a.max() <= a.min():
        return np.zeros(a.shape, bool), 0.0
    t = threshold_otsu(a)
    return a > t, t


def segment(x):
    """x float32 (H, W, 5). Returns nuclei labels, cell labels, cell mask."""
    dna = ndi.gaussian_filter(x[..., 0], 1.5)
    m, _ = _otsu_mask(dna)
    nuc = np.zeros(dna.shape, np.int32)
    if m.any() and (~m).any() and dna[m].mean() - dna[~m].mean() >= SEP * (dna[~m].std() + 1e-6):
        m = ndi.binary_fill_holes(ndi.binary_opening(m, iterations=2))
        d = ndi.distance_transform_edt(m)
        lab0, n0 = ndi.label(m)
        if n0:
            pk = peak_local_max(ndi.gaussian_filter(d, 2), min_distance=7, labels=lab0, exclude_border=False)
            mk = np.zeros(d.shape, np.int32)
            mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
            nuc = watershed(-d, mk, mask=m)
            sizes = np.bincount(nuc.ravel())
            small = sizes < MIN_NUC; small[0] = False
            nuc[small[nuc]] = 0
    stain = ndi.gaussian_filter(np.log1p(x[..., 1:]).sum(-1), 1.5)
    cm, _ = _otsu_mask(stain)
    cm = ndi.binary_opening(cm) | (nuc > 0)
    if cm.sum() < 200:
        cm = np.ones_like(cm)
    cells = watershed(-stain, nuc, mask=cm) if nuc.max() else np.zeros_like(nuc)
    return nuc, cells, cm


def _robust(v):
    if len(v) == 0:
        return [0.0, 0.0]
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    return [q2, q3 - q1]


def tile_feats(img):
    x = img.astype(np.float32)
    nuc, cells, cm = segment(x)
    nm = nuc > 0
    cyto = cm & ~nm
    n = int(len(np.unique(nuc)) - 1)
    f = []
    # ---- morphology (per object, median + IQR) and counts
    if n:
        rp = regionprops_table(nuc, properties=MORPH)
        for p in MORPH:
            f += _robust(rp[p])
        cp = regionprops_table(cells, properties=("area", "solidity"))
        f += _robust(cp["area"]) + _robust(cp["solidity"])
        ca = np.bincount(cells.ravel(), minlength=nuc.max() + 1)[1:]
        na = np.bincount(nuc.ravel(), minlength=nuc.max() + 1)[1:]
        ok = ca > 0
        f += _robust(na[ok] / ca[ok])
        cen = np.array(ndi.center_of_mass(nm, nuc, np.unique(nuc)[1:]))
        if len(cen) > 1:
            dd = np.sqrt(((cen[:, None] - cen[None]) ** 2).sum(-1)); np.fill_diagonal(dd, np.inf)
            f += _robust(dd.min(1))
        else:
            f += [0.0, 0.0]
    else:
        f += [0.0] * (2 * len(MORPH) + 4 + 2 + 2)
    f += [float(n), nm.mean(), cm.mean()]
    # ---- per channel
    dist = ndi.distance_transform_edt(~nm) - ndi.distance_transform_edt(nm) if n else None
    ids = np.unique(cells)[1:] if n else None
    for c in range(5):
        raw = x[..., c]
        bg = np.percentile(raw[~cm], 20) if (~cm).sum() > 200 else np.percentile(raw, 2)
        a = raw - bg
        ac = a[cm]
        mu = max(float(ac.mean()), 1.0)
        f += [np.log1p(max(ac.mean(), 0)), np.log1p(bg), ac.std() / mu]
        f += list(np.percentile(ac, [5, 25, 50, 75, 95, 99.5]) / mu)
        # compartments
        mn = a[nm].mean() / mu if nm.any() else 0.0
        mc = a[cyto].mean() / mu if cyto.any() else 0.0
        f += [mn, mc, np.log((mn + 0.05) / (mc + 0.05))]
        # per cell nucleus / cytoplasm intensity, median+IQR over cells
        if n:
            cn = ndi.mean(a, np.where(nm, cells, 0), ids)
            cc = ndi.mean(a, np.where(cyto, cells, 0), ids)
            ct = ndi.sum(a, cells, ids)
            f += _robust(np.nan_to_num(cn) / mu) + _robust(np.nan_to_num(cc) / mu) + _robust(np.log1p(np.maximum(ct, 0)))
            # radial profile around nuclei
            for lo, hi in zip(RADIAL[:-1], RADIAL[1:]):
                r = cm & (dist > lo) & (dist <= hi)
                f.append(a[r].mean() / mu if r.any() else 0.0)
        else:
            f += [0.0] * (6 + len(RADIAL) - 1)
        # granularity: fraction of signal removed by successively larger grey openings
        prev = np.clip(a, 0, None)
        tot = prev[cm].sum() + 1e-6
        for s in GRAN:
            op = ndi.grey_opening(prev, size=(s, s))
            f.append((prev - op)[cm].sum() / tot)
            prev = op
        # spots: LoG maxima above a robust threshold, per 1000 cell px, two scales
        for s in (1.5, 3.0):
            lg = -ndi.gaussian_laplace(a, s)
            v = lg[cm]
            thr = np.median(v) + 4 * 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-6
            pk = (lg == ndi.maximum_filter(lg, 5)) & (lg > thr) & cm
            f.append(1e3 * pk.sum() / cm.sum())
        f.append(ndi.gaussian_gradient_magnitude(a, 1.0)[cm].mean() / mu)
        # GLCM on 16 levels of the cell intensity range, background pixels as level 0 (dropped)
        lo, hi = np.percentile(ac, [1, 99])
        q = (np.clip((a - lo) / (hi - lo + 1e-6), 0, 1) * 14 + 1).astype(np.uint8) * cm
        g = graycomatrix(q, (2, 6), (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4), levels=16, symmetric=True).astype(np.float64)
        g[0, 0] = 0
        g /= g.sum((0, 1), keepdims=True) + 1e-12
        for p in ("contrast", "homogeneity", "energy", "correlation", "dissimilarity"):
            f += list(graycoprops(g, p).mean(1))
    # ---- cross-channel correlations
    with np.errstate(invalid="ignore", divide="ignore"):
        iu = np.triu_indices(5, 1)
        f += list(np.corrcoef(x[cm].T)[iu])
        f += list(np.corrcoef(x[cyto].T)[iu]) if cyto.sum() > 10 else [0.0] * 10
    return np.nan_to_num(np.asarray(f, np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def image_feats(img):
    h = img.shape[0] // 2
    w = img.shape[1] // 2
    return np.stack([tile_feats(img[i:i + h, j:j + w]) for i in (0, h) for j in (0, w)])


def _chunk(path, lo, hi):
    imgs = np.load(path, mmap_mode="r")[lo:hi]
    return np.stack([image_feats(np.ascontiguousarray(im)) for im in imgs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("--n_jobs", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    n = np.load(a.images, mmap_mode="r").shape[0]
    hi = min(n, a.start + a.limit) if a.limit else n
    t0 = time.time()
    parts = Parallel(n_jobs=a.n_jobs, verbose=5, batch_size=1)(
        delayed(_chunk)(a.images, i, min(i + a.chunk, hi)) for i in range(a.start, hi, a.chunk))
    F = np.concatenate(parts)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, F)
    print(f"{F.shape} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
