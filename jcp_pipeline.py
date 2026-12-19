"""JUMP-CP BatchBench inference pipeline (r07): hand-crafted feature LDA + plate-BN CNN, learned plate-type router.

Self-contained (no training-code imports) so that the Docker image only needs this file, features.py and
submission.py. Validated against the LOSO experiments in experiments/r05_hires, r06_features, r07a_stress.

Pipeline for a set of test images with metadata (source, batch, plate) and their plate negcons:
  1. features  f_i in R^{4 x 253} per image (features.py, 4 tiles of 250 px), signed log
  2. per-plate robust z-score (median / MAD over the plate's images and tiles), plate statistics shrunk to the
     batch statistics with w = n / (n + 16); clip +-20; tile mean                          -> z_i in R^253
  3. whitening per source (covariance of the source's z, shrinkage 0.2 to the scaled identity) -> w_i
  4. two linear heads (LDA, solver eigen, auto shrinkage, fit on all 9 public sources):
       T: 301 classes (293 TARGET + 8 POSCON), fit on target-plate images
       C:   8 POSCON classes, fit on compound-plate POSCON images
  5. CNN: ResNet18 (5 channels, 500 px), BatchNorm statistics per plate (treated + <= 20 negcons, recorded on a
     96-image context), per-plate input standardisation from the plate negcons; mean log-softmax over seeds
  6. blend per head: s = log p_head + lam * log p_cnn|head classes, renormalised
  7. router per plate: logistic regression on (share of the plate predicted POSCON by head T, share predicted
     POSCON by the CNN, mean nearest-neighbour cosine similarity of the plate's w); p_T > 0.5 -> head T
  8. output: log probabilities over the 2,000 classes (classes outside the routed head get log 1e-30)
  optional third member (r08b, when heads.npz has d_* arrays): frozen DINOv2 ViT (self-supervised on LVD-142M
  natural images, timm weights, Apache 2.0), each channel as a grey RGB image at 448 px, e = [CLS, mean patch];
  per-plate shrunk robust z (as step 2), PCA (fit on the training sources), whitening per source, LDA heads
  T / C; added to the blend as s += mu * log p_dino (router unchanged)
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

NUM_CLASSES = 2000
SHRINK_N = 16.0       # plate-statistics shrinkage w = n / (n + SHRINK_N)
WHITEN_SHRINK = 0.2
MAX_NEG = 20          # negcons per plate for the CNN statistics and BN context (as in r05 training/eval)
CTX_N = 96            # BN-statistics context size per plate
CHUNK = 64


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def groups_of(keys):
    """list of index arrays, one per distinct key (sorted by key)."""
    keys = np.asarray(keys)
    _, inv = np.unique(keys, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)


def slog(F):
    return np.sign(F) * np.log1p(np.abs(F))


def log_softmax(x, axis=1):
    m = x.max(axis, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis, keepdims=True))


# ----------------------------------------------------------------------------- features (CPU, forked workers)
_IMAGES = None


def _feat_chunk(idx):
    from features import image_feats
    return idx, np.stack([image_feats(np.asarray(_IMAGES[i])) for i in idx])


def n_cpus():
    """CPUs this process may use: affinity mask and cgroup v2 quota (os.cpu_count() sees the whole host)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 2
    try:
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            n = min(n, max(1, int(int(q) / int(per))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def amp_dtype(dev):
    """bf16 where the GPU supports it (Ampere+, as validated), else fp16."""
    import torch
    if torch.device(dev).type != "cuda":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def extract_features(images, n_jobs=None, chunk=16):
    """(N, 4, 253) float32. Workers are forked and read `images` (memmap or array) copy-on-write.
    Must run before CUDA is initialised in this process."""
    global _IMAGES
    n = len(images)
    n_jobs = n_jobs or max(1, min(n_cpus() - 1, 32))
    out = None
    idx = [np.arange(s, min(n, s + chunk)) for s in range(0, n, chunk)]
    done = 0
    t0 = time.time()
    _IMAGES = images
    try:
        with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context("fork")) as ex:
            for ii, f in ex.map(_feat_chunk, idx, chunksize=1):
                if out is None:
                    out = np.zeros((n,) + f.shape[1:], np.float32)
                out[ii] = f
                done += len(ii)
                if done % (chunk * 200) < chunk:
                    log(f"features {done}/{n} ({done / (time.time() - t0):.1f} img/s)")
    finally:
        _IMAGES = None
    return out


# ----------------------------------------------------------------------------- feature normalisation
def _robust_location_scale(rows):
    """Per-column median and scaled median absolute deviation (1.4826 * MAD) of rows."""
    centre = np.median(rows, axis=0)
    spread = np.median(np.abs(rows - centre[None, :]), axis=0) * 1.4826
    return centre, spread


def shrunk_plate_z(F, plate_keys, batch_keys):
    """F (n, T, d) features -> (n, d) tile-mean robust z-scores; plate centre/MAD blended with the batch values."""
    n, T, d = F.shape
    out = np.empty((n, d), np.float32)
    batch_stats = {}
    for idx in groups_of(batch_keys):
        flat = F[idx].reshape(-1, d)
        batch_stats[batch_keys[idx[0]]] = _robust_location_scale(flat)
    for idx in groups_of(plate_keys):
        flat = F[idx].reshape(-1, d)
        c_plate, s_plate = _robust_location_scale(flat)
        c_batch, s_batch = batch_stats[batch_keys[idx[0]]]
        w = len(idx) / (len(idx) + SHRINK_N)
        centre = w * c_plate + (1.0 - w) * c_batch
        scale = w * s_plate + (1.0 - w) * s_batch
        z = (F[idx] - centre) / (scale + 1e-3 * np.abs(centre) + 1e-6)
        out[idx] = np.clip(z, -20.0, 20.0).mean(axis=1)
    return out


def whiten_by(Z, keys, shrink=WHITEN_SHRINK):
    """Per-group whitening with covariance shrunk towards a scaled identity."""
    out = np.zeros_like(Z)
    for idx in groups_of(keys):
        nr = len(idx)
        if nr < 2:
            continue
        block = Z[idx]
        centred = block - block.mean(axis=0, keepdims=True)
        cov = np.cov(centred, rowvar=False)
        dim = cov.shape[0]
        shrunk = (1.0 - shrink) * cov + shrink * (np.trace(cov) / dim) * np.eye(dim)
        eigval, eigvec = np.linalg.eigh(shrunk)
        scaled = eigvec / np.sqrt(np.maximum(eigval, 1e-12))
        out[idx] = (centred @ scaled) @ eigvec.T
    return out


def nn_sim(W):
    if len(W) < 2:
        return 0.0
    X = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-6)
    C = X @ X.T
    np.fill_diagonal(C, -1)
    return float(C.max(1).mean())


# ----------------------------------------------------------------------------- CNN (GPU)
def build_cnn():
    import timm
    import torch.nn as nn
    import torch

    class PlateBN(nn.BatchNorm2d):
        mode = "group"   # group: stats of the whole batch; record: stats of the batch, saved; frozen: saved stats

        def forward(self, x):
            if PlateBN.mode == "frozen":
                mean, var = self.saved
            else:
                xf = x.float()
                mean = xf.mean(dim=(0, 2, 3), keepdim=True)
                var = xf.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
                if PlateBN.mode == "record":
                    self.saved = (mean, var)
            y = (x.float() - mean) * torch.rsqrt(var + self.eps)
            y = y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
            return y.to(x.dtype)

    def swap(m):
        for name, ch in m.named_children():
            if isinstance(ch, nn.BatchNorm2d):
                nb = PlateBN(ch.num_features, eps=ch.eps)
                setattr(m, name, nb)
            else:
                swap(ch)
        return m
    m = timm.create_model("resnet18.a1_in1k", pretrained=False, in_chans=5, num_classes=NUM_CLASSES)
    return swap(m), PlateBN


def negcon_mu_sd(x_neg):
    xs = x_neg[:, ::5, ::5].reshape(-1, 5).astype(np.float32)
    return xs.mean(0), xs.std(0)


def _dihedral(t, k):
    if k & 1:
        t = t.flip(3)
    if k & 2:
        t = t.flip(2)
    if k & 4:
        t = t.transpose(2, 3)
    return t.contiguous(memory_format=__import__("torch").channels_last)


def cnn_log_probs(ckpts, images, plate_keys, source_keys, neg_images, neg_plate_keys, neg_source_keys,
                  device="cuda", seed=0, tta=1):
    """Mean log-softmax over checkpoints (and over the first `tta` of the 8 dihedral transforms), (N, 2000)
    float32. One BN context per plate (per-channel BN statistics are invariant to flips / transposes, so the
    context is recorded once, on the untransformed images)."""
    import torch
    model, PlateBN = build_cnn()
    dev = torch.device(device)
    model = model.to(dev).to(memory_format=torch.channels_last).eval()
    neg_plate_keys = np.asarray(neg_plate_keys); neg_source_keys = np.asarray(neg_source_keys)
    neg_by_plate = {neg_plate_keys[g[0]]: g for g in groups_of(neg_plate_keys)} if len(neg_plate_keys) else {}
    neg_by_source = {neg_source_keys[g[0]]: g for g in groups_of(neg_source_keys)} if len(neg_source_keys) else {}
    rng = np.random.default_rng(seed)
    plates = groups_of(plate_keys)
    plan = []  # per plate: rows, negcon rows, mu, sd, context permutation
    for gi in plates:
        pk = plate_keys[gi[0]]
        nix = neg_by_plate.get(pk)
        if nix is None or len(nix) == 0:
            nix = neg_by_source.get(source_keys[gi[0]], np.array([], int))
            nix = rng.permutation(nix)[:64]
        nst = np.sort(rng.permutation(nix)[:MAX_NEG]) if len(nix) else np.array([], int)
        plan.append((np.sort(gi), nst))
    out = np.zeros((len(images), NUM_CLASSES), np.float32)

    def prep(a, mu, sd):
        t = torch.from_numpy(np.ascontiguousarray(a)).to(dev, non_blocking=True).permute(0, 3, 1, 2).float()
        t = (t - torch.from_numpy(mu).to(dev).view(1, 5, 1, 1)) / (torch.from_numpy(sd).to(dev).view(1, 5, 1, 1) + 1.0)
        return t.contiguous(memory_format=torch.channels_last)

    def fwd(t):
        with torch.autocast("cuda", dtype=amp_dtype(dev), enabled=dev.type == "cuda"):
            return model(t).float()

    t0 = time.time()
    for ci, ck in enumerate(ckpts):
        sd_ = torch.load(ck, map_location="cpu", weights_only=True)
        model.load_state_dict(sd_)
        prng = np.random.default_rng(seed)
        with torch.no_grad():
            for pi, (rows, nst) in enumerate(plan):
                x_neg = np.asarray(neg_images[nst]) if len(nst) else np.zeros((0,) + images.shape[1:], np.uint8)
                x_t = np.asarray(images[rows])
                if len(x_neg):
                    mu, sd = negcon_mu_sd(x_neg)
                else:  # no negcons in the whole source: plate's own images
                    mu, sd = negcon_mu_sd(x_t)
                x = np.concatenate([x_t, x_neg], 0)
                if len(x) <= CTX_N:
                    PlateBN.mode = "group"
                    xt = prep(x, mu, sd)
                    lp = sum(torch.log_softmax(fwd(_dihedral(xt, k))[:len(rows)], 1) for k in range(tta)) / tta
                else:
                    ctx = np.sort(prng.permutation(len(x))[:CTX_N])
                    PlateBN.mode = "record"
                    fwd(prep(x[ctx], mu, sd))
                    PlateBN.mode = "frozen"
                    lp = 0
                    for k in range(tta):
                        lo = torch.cat([fwd(_dihedral(prep(x[s:s + CHUNK], mu, sd), k)) for s in range(0, len(x), CHUNK)])
                        lp = lp + torch.log_softmax(lo[:len(rows)], 1) / tta
                PlateBN.mode = "group"
                lp = lp.cpu().numpy()
                out[rows] += lp / len(ckpts)
                if pi % 200 == 0:
                    log(f"cnn ckpt {ci + 1}/{len(ckpts)} plate {pi}/{len(plan)} {time.time() - t0:.0f}s")
    del model
    torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------------- heads, router, blend
def lda_log_proba(W, coef, intercept):
    return log_softmax(W @ coef.T + intercept, 1)


def renorm(S):
    return S - np.logaddexp.reduce(S, 1, keepdims=True)


DINO_RES = 448
_IMNET_MEAN = (0.485, 0.456, 0.406)
_IMNET_STD = (0.229, 0.224, 0.225)


def build_dino(name, weights=None, device="cpu"):
    """timm DINOv2 ViT at 448 px without its head; weights = a saved state dict (no download at test time)."""
    import timm
    import torch
    m = timm.create_model(name, pretrained=weights is None, img_size=DINO_RES, num_classes=0)
    if weights is not None:
        m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return m.to(device).eval()


def dino_embed_batch(m, x_u8, device):
    """x_u8 (B, H, W, 5) uint8 -> (B, 5, 2 * width) float16: per channel [CLS, mean of patch tokens]."""
    import torch
    import torch.nn.functional as Fn
    dev = torch.device(device)
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(x_u8)).to(dev).permute(0, 3, 1, 2).float() / 255.0
        B = x.shape[0]
        x = Fn.interpolate(x, size=(DINO_RES, DINO_RES), mode="bilinear", antialias=True, align_corners=False)
        x = x.reshape(B * 5, 1, DINO_RES, DINO_RES).expand(-1, 3, -1, -1)
        mean = torch.tensor(_IMNET_MEAN, device=dev).view(1, 3, 1, 1)
        std = torch.tensor(_IMNET_STD, device=dev).view(1, 3, 1, 1)
        x = (x - mean) / std
        with torch.autocast(dev.type, dtype=amp_dtype(dev)):
            t = m.forward_features(x)
        t = t.float()
        e = torch.cat([t[:, 0], t[:, m.num_prefix_tokens:].mean(1)], 1)
        return e.view(B, 5, -1).half().cpu().numpy()


def dino_embed(images, name, weights, device, bs=16):
    m = build_dino(name, weights, device)
    E = None
    t0 = time.time()
    for s in range(0, len(images), bs):
        e = dino_embed_batch(m, images[s:s + bs], device)
        if E is None:
            E = np.zeros((len(images),) + e.shape[1:], np.float16)
        E[s:s + bs] = e
        if (s // bs) % 500 == 0:
            log(f"dino {s}/{len(images)} {time.time() - t0:.0f}s")
    del m
    return E


def dino_profiles(E, plate_keys, batch_keys, source_keys, d_mu, d_P):
    """(N, 5, k) embeddings -> whitened PCA profiles (N, p): plate z (shrunk) -> PCA -> whitening per source."""
    Z = shrunk_plate_z(np.asarray(E, np.float32).reshape(len(E), 1, -1), np.asarray(plate_keys),
                       np.asarray(batch_keys))
    return whiten_by(((Z - d_mu) @ d_P).astype(np.float32), np.asarray(source_keys))


def combine(W, cnn_lp, plate_keys, H, lam, Wd=None, mu=0.0):
    """W whitened features, cnn_lp (N, 2000) CNN log probs, H dict of head/router arrays -> (N, 2000) log probs
    and the per-row router probability p_T. Wd: whitened DINOv2 profiles (optional), weight mu."""
    clsT, clsC, pos = H["clsT"], H["clsC"], H["pos_ids"]
    PT = lda_log_proba(W, H["coefT"], H["icptT"])
    PC = lda_log_proba(W, H["coefC"], H["icptC"])
    ispf = np.isin(clsT[PT.argmax(1)], pos)
    ispc = np.isin(cnn_lp.argmax(1), pos)
    d = np.zeros((len(W), 3))
    for gi in groups_of(plate_keys):
        d[gi] = [ispf[gi].mean(), ispc[gi].mean(), nn_sim(W[gi])]
    z = (d - H["r_mu"]) / H["r_sd"]
    pT = 1.0 / (1.0 + np.exp(-(z @ H["r_coef"] + H["r_icpt"])))
    hard = (pT > 0.5).astype(np.float64)
    ST = PT + lam * renorm(cnn_lp[:, clsT])
    SC = PC + lam * renorm(cnn_lp[:, clsC])
    if Wd is not None and mu:
        ST = ST + mu * lda_log_proba(Wd, H["d_coefT"], H["d_icptT"])
        SC = SC + mu * lda_log_proba(Wd, H["d_coefC"], H["d_icptC"])
    ST, SC = renorm(ST), renorm(SC)
    P = np.zeros((len(W), NUM_CLASSES), np.float64)
    P[:, clsT] += hard[:, None] * np.exp(ST)
    P[:, clsC] += (1 - hard)[:, None] * np.exp(SC)
    return np.log(P + 1e-30).astype(np.float32), pT


def feature_profiles(F_raw, plate_keys, batch_keys, source_keys):
    """raw (N, 4, 253) features -> whitened profiles W (N, 253)."""
    F = F_raw.astype(np.float32)
    bad = ~np.isfinite(F)
    if bad.any():  # features.py already zeroes known 0/0 cases; anything left is treated the same way
        log(f"warning: {int(bad.sum())} non-finite feature values set to 0")
        F[bad] = 0
    Z = shrunk_plate_z(slog(F), np.asarray(plate_keys), np.asarray(batch_keys))
    return whiten_by(Z, np.asarray(source_keys))
