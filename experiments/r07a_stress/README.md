# r07a — stress test against private-set variance

Question: how much do our LOSO numbers depend on the test plates looking like the training plates
(plate sizes, plate-type mix, imaging)? Which routing / normalisation keeps the score when they do not?

All numbers: fold-mean test-mix = 0.362·POSCON + 0.549·TARGET + 0.089·REST, worst fold in brackets.
Blend = log p_LDA(r06 features) + 2·log p_CNN(r05, 500 px), CNN renormalised on the routed classes.
Protocol note: these stress tests use the r07a recipe (feature + one r05 CNN blend; the 4-fold GPU stage uses
CNN weight 2 and a soft router with log plate size) and predate the DINOv2 member. They do not directly measure
the final 5-seed DINOv2 ensemble.

## Perturbations (applied to the held-out source only)

| name | what |
|---|---|
| sub50 | target plates: keep 50 % of the images |
| tgt_drop30 | target plates: drop 30 % |
| tgt_merge2 | merge target plates pairwise |
| cmp_merge2 / cmp_merge8 | merge 2 / 8 compound plates of one batch into one plate |
| cmp_pos50 | compound plates: drop 50 % of the POSCON images |
| rescale0.8 / rescale1.2 | resize the 500 px field to 400 / 600 px (other magnification); also the negcons |
| blank_rna | channel 1 (RNA) = 0 (source 15 has this in the data) |
| gain0.6 | all channels × 0.6 |

Image perturbations re-extract the features (`extract_perturbed.py`) and re-run the CNN with per-plate BN
statistics recomputed on the perturbed images (`gpu_stage.py`). Plate perturbations in the GPU stage also
recompute the CNN BN statistics on the new plate groups (stage 1 kept the original CNN outputs).

## Normalisation and routing

- plate: per-plate robust z-score (median/MAD) of the features.
- shrunk: per-plate statistics shrunk towards the batch, w = n/(n+16).
- hybrid: negcon location, plate scale (no gain, dropped).
- size: target model if the plate has ≥ 250 images (the rule of the #1 entry and our r06).
- content / soft: route by the predicted POSCON share — miscalibrated (feature share ≤ 0.08 everywhere), dropped.
- learned: logistic regression on plate descriptors (feature and CNN POSCON share, nearest-neighbour
  similarity, log n), trained on augmented training-source plates (subsampled / merged), OOF over sources.
  learned_nosize = the same without log n.

## Results

Stage 1b, 9 folds, blend, shrunk:

| route | none | sub50 | tgt_drop30 | cmp_merge2 | cmp_merge8 | cmp_pos50 |
|---|---|---|---|---|---|---|
| size | **0.368** [0.294] | 0.283 [0.229] | 0.283 [0.230] | 0.364 | 0.346 [0.278] | 0.366 |
| learned_hard | 0.365 [0.294] | 0.364 [0.281] | 0.363 [0.300] | 0.362 | 0.357 [0.293] | 0.362 |
| learned_nosize | 0.365 [0.294] | 0.363 [0.281] | 0.363 [0.300] | 0.364 | **0.363** [0.293] | 0.362 |

Features alone (9 folds, shrunk): size 0.323 → 0.250 (sub50) → 0.194 (cmp_merge8); learned_nosize 0.312–0.317 throughout.

GPU stage, folds 2/3/5/7, shrunk, learned_soft:

| model | none | rescale0.8 | rescale1.2 | blank_rna | gain0.6 | sub50 | tgt_drop30 | cmp_merge8 | cmp_pos50 |
|---|---|---|---|---|---|---|---|---|---|
| feat | 0.347 | 0.340 | 0.339 | 0.328 | 0.343 | 0.342 | 0.344 | 0.316 | 0.332 |
| cnn | 0.364 | 0.356 | 0.354 [0.293] | 0.351 | 0.364 | 0.359 | 0.363 | 0.360 | 0.357 |
| blend | **0.381** [0.352] | 0.376 | 0.372 [0.321] | 0.369 | 0.378 | 0.377 | 0.376 | 0.366 | 0.370 |
| blend, size route | 0.386 | 0.380 | 0.380 | 0.374 | 0.384 | 0.297 | 0.298 | 0.357 | 0.382 |

CNN argmax per fold: largest single drop = source_3 rescale1.2 (0.334 → 0.301, TARGET 0.083 → 0.042);
blank_rna on source_3 0.316 (TARGET 0.056). gain0.6 has no effect (negcon normalisation removes it).

## Conclusions

1. The plate-size rule is the main fragility: −0.085 if target plates are smaller than in training.
   The learned router costs about 0.004 (0.365 vs 0.368, unrounded 0.0037) when nothing changes and keeps the score under every plate perturbation.
   Choice for the submission: **learned_nosize** (flat even under cmp_merge8, where plate size misleads).
2. shrunk normalisation ≥ plate in every cell (+0.001…0.005) → keep.
3. In the four-fold GPU stress (CNN weight 2, soft router with log plate size, no DINOv2), imaging perturbations cost the blend 0.003–0.012 (0.6× gain 0.003, 0.8× scale 0.005, 1.2× scale 0.009, missing RNA 0.012); the blend is more robust than either model
   (blank_rna: feat −0.019, cnn −0.013, blend −0.012). The tail risk is magnification (source_3 rescale1.2
   worst fold 0.321) → scale augmentation (0.8–1.25) and channel dropout in the final CNN training (r07).
4. The chosen learned-router blend stays at 0.362–0.365 in the nine-fold plate stress and 0.366–0.381 in
   the four-fold GPU stress; feature-only configurations drop much lower (0.250 / 0.194), so the robustness
   statement applies to the blend, not to every model variant. The worst single fold of the chosen config
   is 0.281 (sub50, source_11-type fold).

Files: stress.py (stage 1), stage1b.py (learned router), perturb_images.py, extract_perturbed.py,
gpu_stage.py, score_gpu.py; result files stage1.json, stage1b.json, gpu_stage.json and the main logs
are included in this directory.
