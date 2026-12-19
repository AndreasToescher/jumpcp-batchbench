# r01 — LOSO baseline (ResNet18, negcon-normalised input, per-plate BN), 200 px

Script: `train_loso.py`. Outputs (not in git): `data/r01/<fold>_{idx,logits,emb,model}.npy/pt`, metrics json copied here.

Setup: timm `resnet18.a1_in1k` (ImageNet), conv1 → 5 channels, 2000-way head. Input per plate/channel
(x − μ_negcon)/(σ_negcon + 1). All BatchNorms use per-plate-group statistics (train group = 40 images + 16
negcons of one plate, 6 groups/step; test group = whole plate + ≤ 64 negcons). 50 % of groups from target plates.
6,000 steps, AdamW lr 1e-3, wd 0.05, cosine, 300 warm-up, label smoothing 0.1, crop 176, flips/transpose,
per-channel gain/offset jitter (sd 0.1). bf16, 0.155 s/step on the RTX 5080 (16 min/fold).

## Results (held-out source, argmax over 2000 classes)

| fold | POSCON | TARGET | REST | test-mix |
|---|---:|---:|---:|---:|
| source_2 | 0.696 | 0.072 | 0.002 | 0.292 |

Reference on source 2 (from the batchbench-simple README): ARM-BN 0.843 / 0.063 / 0.006 (mix 0.340);
Otsu-LDA 0.815 / 0.195 / 0.000 (mix 0.402).

## Diagnosis on source 2 (2026-11-30)

- TARGET: true class ranked among the 301 allowed classes: top-1 0.073, top-5 0.184, top-20 0.340, median rank 55.
- Collapse exists (a 303-image plate puts 65 images on one class, 61 distinct predictions), but plate bias is small:
  sd across plates of the per-plate class-mean log-prob 0.10, against 1.8 within a plate.
- POSCON errors are fixed class confusions (classes 1 ↔ 5 ↔ 7 on every plate), not plate bias.
