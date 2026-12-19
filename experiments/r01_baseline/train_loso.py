"""r01: leave-one-source-out baseline on JUMP-CP-2k-200.

Model: timm resnet18.a1_in1k (ImageNet weights, conv1 adapted to 5 channels), 2000-way head.
Domain handling:
  * input normalised per plate with that plate's negative-control mean/std per channel
  * every BatchNorm computes its statistics per *plate group* (ARM-BN / CS-ARM-BN style):
    a training step = G groups, each = n_treated images of one plate + n_neg negcons of the same plate;
    at test time a group = all images of one plate + up to 64 of its negcons.
Sampling: half the groups come from target plates, half from compound plates (test mix is 55 % TARGET).
Outputs per held-out source: logits (fp16), 512-d embeddings (fp16), metrics json.

usage: python -I train_loso.py --out <dir> [--folds source_2,...] [--steps 6000] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import queue
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jcp_common import SOURCES, NUM_CLASSES, load_meta, load_images, negcon_stats, subset_scores, paths  # noqa: E402


class PlateBN(nn.BatchNorm2d):
    """BatchNorm whose statistics are computed separately for each consecutive group of `group_size` samples.

    mode "group"  : statistics of the current batch groups (training, small-image evaluation)
    mode "record" : statistics of the whole batch, stored in self.saved (a plate's context forward)
    mode "frozen" : use self.saved (chunked evaluation of a plate too large for one forward)
    """
    group_size: int | None = None
    mode: str = "group"

    def forward(self, x):
        n, c, h, w = x.shape
        if PlateBN.mode == "frozen":
            mean, var = self.saved
            y = (x.float() - mean) * torch.rsqrt(var + self.eps)
            y = y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
            return y.to(x.dtype)
        g = n if PlateBN.mode == "record" else (PlateBN.group_size or n)
        xv = x.float().view(n // g, g, c, h, w)
        mean = xv.mean(dim=(1, 3, 4), keepdim=True)
        var = xv.var(dim=(1, 3, 4), unbiased=False, keepdim=True)
        if PlateBN.mode == "record":
            self.saved = (mean[0], var[0])
        y = ((xv - mean) * torch.rsqrt(var + self.eps)).view(n, c, h, w)
        y = y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        return y.to(x.dtype)


def swap_bn(m: nn.Module):
    for name, ch in m.named_children():
        if isinstance(ch, nn.BatchNorm2d):
            nb = PlateBN(ch.num_features, eps=ch.eps)
            nb.weight.data.copy_(ch.weight.data)
            nb.bias.data.copy_(ch.bias.data)
            setattr(m, name, nb)
        else:
            swap_bn(ch)
    return m


ARCH = "resnet18.a1_in1k"


def build_model():
    m = timm.create_model(ARCH, pretrained=True, in_chans=5, num_classes=NUM_CLASSES)
    return swap_bn(m)


def to_gpu_norm(x_np, mu, sd, dev):
    """uint8 (B,H,W,5) -> normalised float (B,5,H,W) on GPU; mu/sd (B,5)."""
    x = torch.from_numpy(x_np).to(dev, non_blocking=True).permute(0, 3, 1, 2).float()
    mu = torch.from_numpy(mu).to(dev).view(-1, 5, 1, 1)
    sd = torch.from_numpy(sd).to(dev).view(-1, 5, 1, 1)
    return (x - mu) / (sd + 1.0)


def augment(x, crop, group=None, scale=None, chan_drop=0.0, blur=0.0):
    """group: plate-group size; scale (lo, hi), chan_drop and blur are drawn once per plate group
    (treated + negcons of one plate share the 'microscope'), as a site/plate-level shift would be."""
    b, c, h, w = x.shape
    if scale is None:
        i = np.random.randint(0, h - crop + 1)
        j = np.random.randint(0, w - crop + 1)
        x = x[:, :, i:i + crop, j:j + crop]
    else:  # per group: crop a (crop/s)^2 window and resize to crop^2  ==  magnification s
        outs = []
        for g0 in range(0, b, group):
            s = float(np.exp(np.random.uniform(np.log(scale[0]), np.log(scale[1]))))
            cs = min(h, w, int(round(crop / s)))
            i = np.random.randint(0, h - cs + 1); j = np.random.randint(0, w - cs + 1)
            xg = x[g0:g0 + group, :, i:i + cs, j:j + cs]
            if cs != crop:
                xg = F.interpolate(xg, size=(crop, crop), mode="bilinear", align_corners=False,
                                   antialias=cs > crop)
            outs.append(xg)
        x = torch.cat(outs, 0)
    if group and (chan_drop > 0 or blur > 0):
        for g0 in range(0, b, group):
            if np.random.rand() < chan_drop:  # normalised scale: 0 == channel without signal
                x[g0:g0 + group, np.random.randint(c)] = 0
            if np.random.rand() < blur:
                sig = np.random.uniform(0.5, 1.5)
                k = torch.arange(-3, 4, device=x.device, dtype=x.dtype)
                k = torch.exp(-k ** 2 / (2 * sig ** 2)); k = k / k.sum()
                xg = x[g0:g0 + group]
                xg = F.conv2d(F.pad(xg, (3, 3, 0, 0), mode="reflect"), k.view(1, 1, 1, 7).repeat(c, 1, 1, 1), groups=c)
                xg = F.conv2d(F.pad(xg, (0, 0, 3, 3), mode="reflect"), k.view(1, 1, 7, 1).repeat(c, 1, 1, 1), groups=c)
                x[g0:g0 + group] = xg
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(2), x)
    if np.random.rand() < 0.5:
        x = x.transpose(2, 3)
    # per-sample, per-channel intensity jitter on the normalised scale
    x = x * (1 + 0.1 * torch.randn(b, c, 1, 1, device=x.device)) + 0.1 * torch.randn(b, c, 1, 1, device=x.device)
    return x.contiguous(memory_format=torch.channels_last)


class GroupSampler:
    def __init__(self, df, neg, train_idx, stats, n_groups, n_treat, n_neg, seed):
        self.rng = np.random.default_rng(seed)
        sub = df.iloc[train_idx]
        self.plates = {pk: train_idx[ix] for pk, ix in sub.groupby("plate_key").indices.items()}
        tgt = set(sub.loc[sub.group == "target", "plate_key"])
        self.tgt = [p for p in self.plates if p in tgt]
        self.oth = [p for p in self.plates if p not in tgt]
        self.neg_by_plate = neg.groupby("plate_key").indices
        self.neg_by_src = neg.groupby("source_id").indices
        self.stats = stats
        self.n_groups, self.n_treat, self.n_neg = n_groups, n_treat, n_neg

    def sample(self):
        idx, nidx, mus, sds = [], [], [], []
        for _ in range(self.n_groups):
            pool = self.tgt if (self.tgt and self.rng.random() < 0.5) else self.oth
            pk = pool[self.rng.integers(len(pool))]
            ix = self.plates[pk]
            idx.append(self.rng.choice(ix, self.n_treat, replace=len(ix) < self.n_treat))
            nix = self.neg_by_plate.get(pk)
            if nix is None:
                nix = self.neg_by_src[pk.split("/")[0]]
            nidx.append(self.rng.choice(nix, self.n_neg, replace=len(nix) < self.n_neg))
            mus.append(self.stats[pk][0]); sds.append(self.stats[pk][1])
        return np.stack(idx), np.stack(nidx), np.stack(mus), np.stack(sds)


def prefetch(fn, n, depth=4, workers=1):
    """n items of fn() from `workers` threads (order is irrelevant: every item is an iid sample)."""
    q = queue.Queue(depth)
    left = [n]
    lock = threading.Lock()

    def work():
        while True:
            with lock:
                if left[0] <= 0:
                    break
                left[0] -= 1
            q.put(fn())
        q.put(None)
    for _ in range(workers):
        threading.Thread(target=work, daemon=True).start()
    done = 0
    while done < workers:
        item = q.get()
        if item is None:
            done += 1
            continue
        yield item


@torch.no_grad()
def _forward_plate(model, x, mu, sd, dev, ctx_n=None, chunk=64, seed=0):
    """Features+logits of one plate group x (treated images first, then negcons).
    ctx_n None: one forward with per-group BN statistics over all of x.
    ctx_n int : BN statistics recorded on a random context subset of ctx_n images of x, then x in chunks."""
    def prep(a):
        t = to_gpu_norm(a, np.repeat(mu[None], len(a), 0), np.repeat(sd[None], len(a), 0), dev)
        return t.contiguous(memory_format=torch.channels_last)

    def fwd(t):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model.forward_head(model.forward_features(t), pre_logits=True)
            return f.float(), model.get_classifier()(f).float()
    if ctx_n is None or len(x) <= ctx_n:
        PlateBN.group_size = len(x)
        return fwd(prep(x))
    rng = np.random.default_rng(seed)
    ctx = np.sort(rng.permutation(len(x))[:ctx_n])
    PlateBN.mode = "record"
    fwd(prep(x[ctx]))
    PlateBN.mode = "frozen"
    fs, ls = [], []
    for s in range(0, len(x), chunk):
        f, lo = fwd(prep(x[s:s + chunk]))
        fs.append(f); ls.append(lo)
    PlateBN.mode = "group"
    return torch.cat(fs), torch.cat(ls)


@torch.no_grad()
def evaluate(model, df, neg, idx_eval, images, neg_images, stats, dev, max_neg=64, ctx_n=None):
    model.eval()
    sub = df.iloc[idx_eval]
    logits = np.zeros((len(idx_eval), NUM_CLASSES), np.float16)
    emb = np.zeros((len(idx_eval), 512), np.float16)
    pos = {v: i for i, v in enumerate(idx_eval)}
    neg_by_plate = neg.groupby("plate_key").indices
    rng = np.random.default_rng(0)
    for pk, local in sub.groupby("plate_key").indices.items():
        gidx = idx_eval[local]
        nix = neg_by_plate.get(pk, np.array([], int))
        nix = np.sort(rng.permutation(nix)[:max_neg])
        x = images[np.sort(gidx)]
        order = np.sort(gidx)
        if len(nix):
            x = np.concatenate([x, neg_images[nix]], 0)
        mu, sd = stats[pk]
        f, lo = _forward_plate(model, x, mu, sd, dev, ctx_n=ctx_n)
        k = len(order)
        rows = [pos[v] for v in order]
        logits[rows] = lo[:k].float().cpu().numpy().astype(np.float16)
        emb[rows] = f[:k].float().cpu().numpy().astype(np.float16)
    PlateBN.group_size = None
    return logits, emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default=",".join(SOURCES))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--groups", type=int, default=6)
    ap.add_argument("--n_treat", type=int, default=40)
    ap.add_argument("--n_neg", type=int, default=16)
    ap.add_argument("--crop", type=int, default=176)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--res", type=int, default=200, help="200 (r01) or 500 (native resolution, memory-mapped)")
    ap.add_argument("--eval_ctx", type=int, default=0, help=">0: chunked evaluation with BN stats from this many plate images")
    ap.add_argument("--workers", type=int, default=1, help="loader threads")
    ap.add_argument("--scale_aug", default="", help="lo,hi magnification range per plate group, e.g. 0.8,1.25")
    ap.add_argument("--chan_drop", type=float, default=0.0, help="prob. per plate group to zero one channel")
    ap.add_argument("--blur", type=float, default=0.0, help="prob. per plate group of Gaussian blur sigma 0.5-1.5")
    ap.add_argument("--all_data", action="store_true", help="train on all sources (final model), no evaluation")
    ap.add_argument("--arch", default="resnet18.a1_in1k", help="timm ImageNet backbone (BatchNorm nets only)")
    a = ap.parse_args()
    global ARCH
    ARCH = a.arch
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    t0 = time.time()
    df, neg = load_meta(a.res)
    images, neg_images = load_images(a.res, in_ram=not a.smoke and a.res == 200)
    if a.res == 500:  # HDD box: compact negcon subset (r05_hires/make_negsub.py)
        nd = paths(500)["neg_images"].parent
        sub = np.load(nd / "negsub20_idx.npy")
        neg = neg.iloc[sub].reset_index(drop=True)
        neg_images = np.load(nd / "negsub20_images.npy", mmap_mode="r")
    print(f"loaded {images.shape} + negcons {neg_images.shape} in {time.time()-t0:.0f}s", flush=True)
    if a.res == 200:
        stats = negcon_stats(neg_images, neg, df.plate_key.unique())
    else:  # 500 px file lives on HDD: fewer negcons per plate, cached
        cache = Path(__file__).resolve().parents[2] / "data" / f"negstats_{a.res}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=True)["stats"].item()
            stats = {k: (np.asarray(v[0]), np.asarray(v[1])) for k, v in z.items()}
        else:
            stats = negcon_stats(neg_images, neg, df.plate_key.unique(), max_per_plate=20, stride=5)
            np.savez(cache, stats=np.array(stats, dtype=object))
    print(f"negcon stats for {len(stats)} plates", flush=True)

    scale = tuple(float(v) for v in a.scale_aug.split(",")) if a.scale_aug else None
    folds = ["all"] if a.all_data else a.folds.split(",")
    for fold in folds:
        if (out / f"{fold}_metrics.json").exists() or (a.all_data and (out / f"{fold}_seed{a.seed}_model.pt").exists()):
            print("skip", fold, flush=True); continue
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        tr = np.where(df.source_id != fold)[0]  # fold "all" (--all_data): every source
        te = np.where(df.source_id == fold)[0]
        if a.smoke:
            te = te[np.isin(df.plate_key.values[te], df.plate_key.values[te][:1]) | (np.arange(len(te)) < 400)]
        model = build_model().to(dev).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        warm = min(300, a.steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps)))
        smp = GroupSampler(df, neg, tr, stats, a.groups, a.n_treat, a.n_neg, a.seed)
        labels = df.label.values
        g = a.n_treat + a.n_neg

        def make():
            idx, nidx, mus, sds = smp.sample()
            x = np.concatenate([np.concatenate([images[np.sort(i)], neg_images[np.sort(n)]], 0)
                                for i, n in zip(idx, nidx)], 0)
            y = np.stack([labels[np.sort(i)] for i in idx])
            mu = np.repeat(mus, g, 0); sd = np.repeat(sds, g, 0)
            return x, y, mu, sd

        model.train()
        PlateBN.group_size = g
        tl, t1 = [], time.time()
        for step, (x, y, mu, sd) in enumerate(prefetch(make, a.steps, workers=a.workers)):
            xt = augment(to_gpu_norm(x, mu, sd, dev), a.crop, g, scale, a.chan_drop, a.blur)
            yt = torch.from_numpy(y).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(xt).view(a.groups, g, -1)[:, :a.n_treat].reshape(-1, NUM_CLASSES)
            loss = F.cross_entropy(lo.float(), yt.view(-1), label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tl.append(loss.item())
            if (step + 1) % 200 == 0 or step == 0:
                print(f"{fold} step {step+1}/{a.steps} loss {np.mean(tl[-200:]):.3f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {(time.time()-t1)/(step+1):.3f}s/step", flush=True)
        PlateBN.group_size = None
        if a.all_data:
            torch.save(model.state_dict(), out / f"{fold}_seed{a.seed}_model.pt")
            print(f"saved final model seed {a.seed} after {time.time()-t1:.0f}s", flush=True)
            continue

        lo, emb = evaluate(model, df, neg, te, images, neg_images, stats, dev, ctx_n=a.eval_ctx or None)
        pred = lo.astype(np.float32).argmax(1)
        m = subset_scores(pred, df.label.values[te], df.group.values[te])
        m.update(fold=fold, steps=a.steps, train_time_s=time.time() - t1, args=vars(a))
        print(fold, json.dumps({k: m[k] for k in m if k != "args"}), flush=True)
        np.save(out / f"{fold}_idx.npy", te)
        np.save(out / f"{fold}_logits.npy", lo)
        np.save(out / f"{fold}_emb.npy", emb)
        torch.save(model.state_dict(), out / f"{fold}_model.pt")
        (out / f"{fold}_metrics.json").write_text(json.dumps(m, indent=1))
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
