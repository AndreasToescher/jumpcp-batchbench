# JUMP-CP BatchBench: a three-member ensemble with per-plate adaptation

**Andreas Töscher** · Submission to the [BatchBench JUMP-CP leaderboard](https://huggingface.co/spaces/ai-lab-jku/jumpcp-challenge)

![Method overview](docs/pipeline.svg)

> **In one sentence.** We classify a 500 × 500 five-channel Cell Painting field of view into one of 2,000 compounds with a three-member ensemble — hand-crafted image profiles, a plate-normalised ResNet18, and frozen DINOv2 ViT embeddings — that adapts to each unseen test plate without labels and uses a learned router to choose between a target-plate head and a compound-plate head.

## At a glance

| | |
|---|---|
| **Task** | Top-1 classification into 2,000 compounds from one Cell Painting image (`uint8`, 500 × 500 × 5 channels). Private test: 46,150 images from four unseen sources (4, 6, 9, 13). |
| **Metric** | Overall accuracy; sub-scores on POSCON, TARGET and REST. The private-test mix is 36.2 % POSCON, 54.9 % TARGET, 8.9 % REST. |
| **Validation** | Leave-one-source-out (LOSO) component screen over the nine public sources, **one r05 CNN per fold**: 0.396 test-mix accuracy (POSCON 0.798, TARGET 0.195, worst source 0.332). The final package uses a five-seed CNN ensemble; its independent CV was not measured. |
| **Held-out simulation** | This `Submission` code run end to end on source_3 with LDA/PCA components and two CNNs fit without it (router caveat below): **0.372** test-mix accuracy, 885 s for 13,916 images on one RTX 3080 Ti. |
| **Test-time inputs** | Images, `(source, batch, plate)` metadata and the test plates' negative controls (DMSO). No labels. |
| **Test-time adaptation** | Per-plate feature and embedding statistics, per-plate BatchNorm, per-source whitening and a learned plate-type router, all inside `predict()`. `adapt()` is a no-op. |
| **Container** | Python 3.11.18, PyTorch 2.13.0+cu126, 7.3 GB image; build needs network, inference is offline. Fresh-clone CPU smoke passed; the cu126 fallback passed on an unsupported GPU; a one-off cu129 build exercised the CUDA path. |
| **Weights** | 7 files, 342 MB (326 MiB), ordinary git files (no Git LFS), sha256 in [`assets.sha256`](assets.sha256). |

## Method

Each member normalises a test image or feature against statistics of *its own test plate*; the CNN also
normalises its inputs and BatchNorm layers with the plate's negative controls. The members make different
errors, so their per-head log-probability blend is stronger than any member alone. A small learned router
chooses between two class heads per plate: a 301-class target-plate head (293 TARGET compounds + 8 POSCONs)
and an 8-class compound-plate head.

For a test image *i* on plate *p* (batch *b*, source *s*):

1. **Hand-crafted profile** (`features.py`; own CellProfiler-style feature set). Each 500 px image is cut
   into 4 tiles of 250 px. Each tile gets 253 features covering segmentation-based cell and nucleus counts,
   morphology, intensity, texture and granularity; these are signed-log transformed.
2. **Per-plate robust z-score.** The median and MAD are taken over the plate's images and tiles. Both are
   shrunk towards the batch statistics with *w = n_p / (n_p + 16)*, so small plates borrow strength from
   their batch. Values are clipped to ±20 and averaged over the tiles, giving *z_i ∈ R^253*.
3. **Whitening per source.** The covariance of the source's *z*, shrunk 20 % towards the scaled identity,
   gives the whitened profile *w_i*.
4. **Two LDA heads** (shrinkage LDA, fit on the public sources):
   - head T: 301 classes, fit on target-plate images (TARGET + POSCON);
   - head C: 8 POSCON classes, fit on compound-plate POSCON images.
5. **CNN member.** A ResNet18 with 5-channel input at the native 500 px, initialised from timm
   `resnet18.a1_in1k` and trained on 256 px crops.
   - Every BatchNorm layer uses statistics of the test plate itself, recorded on a context of at most 96
     images sampled from the plate's treated images plus at most 20 of its negative controls.
   - Inputs are standardised per plate with the mean and standard deviation of every fifth pixel of up to 20
     control images of that plate (fallbacks: source controls, then the plate's treated images); the
     denominator is `sd + 1.0`.
   - Five seeds: 3 trained with plate-group augmentation (scale 0.8–1.25, channel dropout, blur) and 2
     without. Their log-softmax outputs are averaged.
6. **DINOv2 member.**
   - The frozen DINOv2 ViT-S/14 (self-supervised on natural images, LVD-142M; timm
     `vit_small_patch14_dinov2.lvd142m`) embeds each channel as a grey image at 448 px. The embedding is
     `[CLS, mean patch token]`, giving 5 × 768 values per image.
   - These embeddings pass through the same per-plate shrunk robust z-score as step 2, then PCA 512 (fit on
     every fourth training row after centring on the training mean), per-source whitening, and two LDA heads
     T and C as in step 4.
7. **Blend per head**, renormalised on the head's classes:

   ```text
   s_i(k) = log p_profile(k | w_i) + 1 · log p_DINOv2(k | d_i) + 3 · log p_CNN(k | x_i)
   ```

8. **Router per plate.** A logistic regression on 3 plate descriptors:
   - the share of the plate's images that head T predicts as POSCON;
   - the same share for the CNN;
   - the mean nearest-neighbour cosine similarity of the plate's profiles.

   Training plate types were assigned from the public plate-size distribution using a threshold of 250
   images (target plate if `size >= 250`); the router was trained on augmented training plates (subsampled
   and merged plates). At inference the router has no explicit plate-size input or threshold; the
   nearest-neighbour similarity descriptor can still correlate with plate size. If *p_T > 0.5* the plate
   goes to head T, otherwise to head C.
9. **Output.** Probabilities over the 2,000 classes, float32, rows summing to 1. Classes outside the routed
   head get `1e-30` before renormalisation. Only the 301 classes of the two heads can ever be the top
   prediction (293 TARGET + 8 POSCON; the 8 compound-head classes are a subset); the other 1,699 class IDs
   can never win. This is a deliberate trade-off for the overall accuracy metric; it explains the near-zero
   REST accuracy. (227 REST label IDs also occur in the TARGET subset of the public metadata, which allows
   small nonzero REST scores.)

`adapt()` does nothing: all test-time adaptation happens inside `predict()`, through the per-plate
statistics, per-source whitening and per-plate BN. Only the CNN uses negative-control pixels; the hand-crafted
profile and DINOv2 branches use treated-image plate statistics.

## Validation

![Leave-one-source-out validation](docs/validation.svg)

All numbers are **fold-mean** over the 9 leave-one-source-out folds: each subset accuracy is averaged over
the folds where it is defined (TARGET over the 7 folds that have target plates), then combined with the
private test-mix weights. Per-fold test-mix scores renormalise the weights over the subsets available in
that fold (source_1 and source_15 have no TARGET images); therefore the fold-mean aggregate is not the same
as the mean of the per-fold test-mix scores. *Worst source* is the minimum per-fold test-mix accuracy.

| system | test-mix | POSCON | TARGET | REST | worst source |
|---|---:|---:|---:|---:|---:|
| hand-crafted profile + LDA (reference recipe, plate-size routing) | 0.323 | 0.691 | 0.133 | 0.000 | 0.246 |
| + plate-BN CNN (one r05 CNN per fold), learned router, λ = 3 | 0.368 | 0.779 | 0.157 | 0.000 | 0.301 |
| **+ DINOv2 member — selected recipe, component screen (one CNN per fold)** | **0.396** | **0.798** | **0.195** | **0.001** | **0.332** |
| DINOv2 LDA with shared ensemble router (routing from profile + CNN) | 0.350 | 0.727 | 0.158 | 0.001 | 0.290 |

**Configuration of the validation numbers.**

- The 9-fold screen loads a single r05 CNN per fold (`data/r05/{fold}_logits.npy`). The final package uses
  five CNN seeds (3 augmented + 2 plain). Thus 0.396 is a **proxy validation of the selected recipe**, not a
  measurement of the five-seed ensemble; the independent CV of the final five-seed ensemble was not measured.
- The source_3 end-to-end simulation uses **two** CNNs trained without source_3 (r05 plain + r07 augmented);
  its LDA heads, DINOv2 PCA and DINOv2 LDA heads are fitted without source_3, while its router inherits the
  nesting caveat below (training-source CNN descriptors from the global OOF matrix).
- **Router nesting caveat.** The router's feature descriptor (`ispf`) is computed out-of-fold inside each
  outer training set, but its CNN descriptor (`ispc`) comes from a single global matrix of r05 OOF logits.
  For an outer fold *f*, a training plate from source *s* uses logits from the CNN trained without *s*,
  which includes *f* in its training data. The CNN scored on fold *f* itself and all LDA / DINOv2 / PCA
  components are fitted without *f*. The router validation is therefore not fully nested across public
  sources. No private source is involved.
- The DINOv2 member improves all 9 folds (+0.015 to +0.035 per-fold test-mix; +0.028 on the fold-mean,
  +0.031 on the worst source). Scores are relatively insensitive over member weight μ = 0.5–2
  (0.390 / 0.396 / 0.392). "DINOv2 LDA with shared ensemble router" means DINOv2 supplies the class scores
  while the same profile/CNN router decides the head; it is not a standalone baseline.
- **Stress tests** (`experiments/r07a_stress`) were run on the earlier r07a recipe (profile + one r05 CNN,
  no DINOv2) and do not directly measure the final five-seed DINOv2 ensemble. In the 9-fold plate-routing
  stress (shrunk normalisation, learned router without plate size), halved/merged plates change the blend by
  at most 0.003 (0.362–0.365 vs 0.365 unperturbed; size routing 0.368 unperturbed). In the 4-fold GPU stress
  (CNN weight 2, soft router with log plate size), imaging perturbations change the blend by 0.003–0.012
  (0.6× gain −0.003, 0.8× scale −0.005, 1.2× scale −0.009, missing RNA −0.012) and merging eight compound
  plates costs 0.015.
- **End-to-end GPU simulation** (`experiments/r07_final/simulate.py`, `experiments/r08_screens`): run on
  source_3 with LDA/PCA components and two CNNs trained without source_3 (router caveat above), shuffled
  image order and at most 20 negative controls per plate: **0.372** test-mix (POSCON 0.830, TARGET 0.131),
  885 s for 13,916 images on one RTX 3080 Ti.
- **Container tests** (`experiments/r08_screens/docker_test/`): from a fresh clone of this repository the
  image builds from the repository root; an offline run (`--network none`) on a 449-image source_3 smoke set
  reproduced the reference predictions (argmax agreement 444/449 = 0.989, valid probabilities, same number of
  target-routed plates). On an RTX 5080 the shipped cu126 image has no compatible kernels and falls back to
  CPU with a warning (same 444/449 agreement). A one-off cu129 build (not shipped) exercised the CUDA path
  in the container: 26.2 s for 449 images, valid probabilities, 439/449 (0.9777) argmax agreement vs the CPU
  reference — below the smoke script's 0.98 CPU-parity threshold, which made that test exit 1. The remaining
  difference likely comes from the torch version (cu129 vs cu126) and the GPU bf16 autocast path (CPU DINOv2
  also uses bf16 autocast); the logs do not isolate their contributions. There is no recorded native-GPU
  container run of the shipped cu126 image.
- **Resource expectations.** Full-scale runtime of the final five-seed ensemble on all 46,150 test images was
  not measured. Extrapolating the 13,916-image two-CNN simulation and the 449-image five-seed runs gives
  roughly 1–1.5 h on a modern GPU and about 10 h on CPU fallback (0.81 s/image at 16 threads). Peak host RAM
  is a few GB of dense arrays plus the memory-mapped test images; the 58 GB test memmap is read 7 times
  (features, five CNN checkpoints, DINOv2).

## Rules and transparency

- **Training data:** only the nine public challenge sources (1, 2, 3, 5, 7, 8, 10, 11, 15) of
  JUMP-CP-2k-500 and their public negative controls. No data, labels or metadata from the held-out test
  sources 4, 6, 9, 13 was used for training, pre-training or model selection; `src/jcp_common.py` enforces
  the source allowlist whenever metadata is loaded.
- **Pretrained weights:** ImageNet-1k ResNet18 (`resnet18.a1_in1k`) and DINOv2 ViT-S/14 self-supervised on
  natural images (LVD-142M). No model pretrained on JUMP or any Cell Painting data is used.
- **Test-time adaptation** uses only unlabelled test images, their `(source, batch, plate)` metadata and
  test negative controls, which the challenge explicitly permits through `adapt()`/`predict()`. No test
  labels are available or used; `adapt()` is a no-op and the per-plate adaptation runs inside `predict()`.
- **Published aggregate composition.** The validation objective uses the private-test mix
  (36.2 % POSCON / 54.9 % TARGET / 8.9 % REST) published by the challenge; no image-level private test
  information was accessed.
- **Plate structure.** Training plate types were inferred from the public plate-size distribution using a
  250-image threshold. At inference the router uses three content descriptors (two predicted POSCON shares
  and a within-plate profile similarity) with no explicit plate-size input or size threshold; the
  nearest-neighbour similarity can correlate with plate size. The CNN uses negative controls for input
  standardisation and BatchNorm context; both LDA branches use treated-image statistics. The robust
  normalisation at inference depends on the number of images on the plate through *w = n_p/(n_p + 16)*.
- **Class coverage.** As noted in step 9, predictions are restricted to the union of the two heads
  (301 classes); the remaining 1,699 classes are never the top prediction.

## Repository layout

| path | content |
|---|---|
| `submission.py` | the server interface: `Submission` class with `adapt()` and `predict()` |
| `jcp_pipeline.py` | all inference steps (features, plate statistics, CNN, DINOv2, blend, router) |
| `features.py` | the hand-crafted image features |
| `assets/` | 5 CNN checkpoints, `heads.npz` (LDA heads, PCA, router), `dino.pth` (DINOv2 ViT-S/14) |
| `assets.sha256` | sha256 checksums of the seven assets |
| `Dockerfile`, `requirements.txt` | the submission container (inference dependencies) |
| `requirements-train.txt` | extra training dependencies (`pandas`, `scikit-learn`) |
| `docs/pipeline.svg`, `docs/validation.svg` | the two figures in this README |
| `docs/credits.md`, `LICENSES.md`, `LICENSE`, `licenses/` | sources, credits, license summary, Apache-2.0 text and model notices |
| `src/` | shared helper (`jcp_common.py`, including the source allowlist) and data download script |
| `experiments/` | training, cross-validation, stress-test and container-test code with result files (r01–r08); reproduction recipe in `experiments/README.md` |

The public repository has the Dockerfile and inference code at its root; the training and validation code is
in `experiments/` (`r01_baseline`, `r05_hires` for the CNN, `r06_features` for the hand-crafted features,
`r07_final` for heads/router/simulation, `r07a_stress` for robustness, `r08_screens` for the DINOv2 member and
container tests). `experiments/README.md` gives the exact data, feature, OOF-CNN, DINOv2 and head-fitting
sequence used to generate the seven assets.

## Building and running

```bash
docker build -t jumpcp-submission .
sha256sum -c assets.sha256   # from the repository root; also present in /submission in the image
```

The build needs network access (base image and the two package indexes); the recorded tested environment is
Python 3.11.18 (`python:3.11.18-slim`), torch 2.13.0+cu126, torchvision 0.28.0+cu126, timm 1.0.31,
numpy 2.2.6, scipy 1.15.3, scikit-image 0.25.2, joblib 1.6.0. `requirements.txt` pins these direct
dependencies; transitive packages are resolved at build time and are not separately pinned. The image
contains all code and the model
weights under `/submission` and needs no network at run time. The pinned PyTorch build is the same as the
official `batchbench-baselines` template; if the evaluation GPU is not supported by that build (or by the
CUDA driver), `predict()` detects the missing compatible kernels and falls back to CPU automatically; later
runtime failures such as out-of-memory or unsupported mixed-precision operations are not caught.

The evaluation server calls:

```python
sub = Submission()
sub.adapt(test_images, test_metadata, negcon_images, negcon_metadata)   # no-op
pred = sub.predict(test_images, test_metadata, negcon_images, negcon_metadata)  # (N, 2000) float32
```

## Credits and licenses

- The challenge, data, official baseline template and prior work are credited in
  [`docs/credits.md`](docs/credits.md).
- A complete license summary is in [`LICENSES.md`](LICENSES.md): our code, fitted heads and figures are MIT
  licensed ([`LICENSE`](LICENSE)); the CNN checkpoints derive from Apache-2.0 timm ImageNet weights and
  `dino.pth` from the Apache-2.0 timm DINOv2 weights. [`licenses/NOTICE.md`](licenses/NOTICE.md) documents
  the provenance and modifications, and [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt) contains the
  Apache-2.0 license text. These files are copied into the image. No dataset is redistributed here.
- We thank the BatchBench organizers (JKU Linz) for the benchmark and the public baselines, and the authors
  of the JUMP-CP Cell Painting datasets.
