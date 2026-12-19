# r08: what else can raise the blend? (TTA, frozen DINOv2, bigger CNN)

Baseline: the r07 submission recipe, which blends
- the hand-crafted feature LDA,
- the plate-BN ResNet18 (λ = 3),
- and the learned router.

All numbers are LOSO test-mix = 0.362·POSCON + 0.549·TARGET + 0.089·REST, fold-mean, with the worst fold in brackets.

## r08a: dihedral TTA (8 flips and transposes) for the CNN

Folds source_3 and source_7. BN statistics are invariant to a spatial permutation of an activation map, so the context is recorded once on untransformed images; this is an approximation for the flipped/transposed activations.

| model | fold | CNN tta 1 → 8 | blend tta 1 → 8 |
|---|---|---|---|
| r05 (plain) | source_3 | 0.336 → 0.339 | 0.352 → 0.355 |
| r05 (plain) | source_7 | 0.375 → 0.384 | 0.397 → 0.402 |
| r07 aug | source_3 | 0.330 → 0.332 | 0.344 → 0.345 |
| r07 aug | source_7 | 0.377 → 0.382 | 0.394 → 0.397 |

TTA gives +0.001 to +0.005 on the blend and +0.002 to +0.009 on the CNN alone. Its cost is 4× CNN inference time: about 250 s instead of 60 s per 14k images on the 3080 Ti. The gain is small; the shipped CNN uses `tta=1` (no dihedral TTA).

## r08b: frozen DINOv2 ViT-S/14 as a third member

Model: timm `vit_small_patch14_dinov2.lvd142m`, self-supervised on LVD-142M natural images, Apache 2.0.

Pipeline:
1. Embed each channel as a grey RGB image at 448 px.
2. Take e = [CLS, mean patch], giving 5 × 768 values per image.
3. Apply the per-plate shrunk robust z (same as the features).
4. Reduce with PCA 512, fit on the training sources of the fold.
5. Whiten per source.
6. Fit LDA heads T and C.
7. Blend: s = log p_feat + μ·log p_dino + 3·log p_cnn, routed by the feature router. CNN = r05 OOF (one CNN per fold).

9-fold component screen (`dino_eval.json`), **one r05 CNN per fold** (not the final five-seed ensemble):

| member set | mix | POSCON | TARGET | worst |
|---|---|---|---|---|
| feat + CNN (μ = 0) | 0.368 | 0.779 | 0.157 | 0.301 |
| + DINOv2 μ = 0.5 | 0.390 | 0.794 | 0.187 | 0.325 |
| **+ DINOv2 μ = 1** | **0.396** | 0.798 | 0.195 | **0.332** |
| + DINOv2 μ = 2 | 0.392 | 0.794 | 0.191 | 0.331 |
| DINOv2 LDA with shared router | 0.350 | 0.727 | 0.158 | 0.290 |

- With μ = 1 the blend improves on all 9 folds, by +0.015 to +0.035 per-fold test-mix (+0.028 on the fold-mean, +0.031 on the worst fold).
- The score is relatively insensitive over μ = 0.5–2 (0.390 / 0.396 / 0.392), so μ = 1 is not a fragile choice. The screen uses one r05 CNN per fold; the final package uses five CNN seeds (3 augmented + 2 plain), whose independent CV was not measured.
- DINOv2 LDA with the shared ensemble router (0.350) exceeds our hand-crafted features alone (0.323).
- Embedding cost: about 67 img/s on the 3080 Ti (95k images in 24 min).

Follow-ups (9 folds, blend μ = 1):

| variant | mix | TARGET | worst |
|---|---|---|---|
| ViT-S, PCA 512 (chosen) | 0.396 | 0.195 | 0.332 |
| ViT-S, PCA 256 | 0.392 | 0.190 | 0.327 |
| ViT-S, PCA 1024 | 0.396 | 0.194 | 0.332 |
| ViT-B/14, PCA 512 | 0.396 | 0.196 | 0.332 |

- ViT-B scores the same as ViT-S at 2× the embedding cost; its DINOv2 LDA with the shared router scores 0.351 vs 0.350, so we keep ViT-S.
- The shipped code path reproduces the screen:
  - `fit_heads.py --cv --lams 3 --dino dino --mus 0,0.5,1 --cv_out data/r08/cv_heads_dino.json`, through `jcp_pipeline.combine`, gives 0.368 / 0.390 / 0.396 for μ = 0 / 0.5 / 1 (`../r07_final/cv_heads_dino.json`).
  - `dino_parity.py`: the shipped `jcp_pipeline.dino_embed` matches the screened embeddings on 256 training images within the tolerance check (cosine > 0.999; the script prints the max difference).
- Router nesting caveat: the feature-head descriptor `ispf` is inner out-of-fold, but the CNN descriptor `ispc` comes from one global matrix of r05 OOF logits. For outer fold `f`, the descriptor of training source `s != f` comes from the CNN trained without `s`, which includes `f`. The CNN scored on fold `f` itself and all LDA/DINOv2 heads exclude `f`; the router validation is therefore not fully nested (public sources only).

## r08c: ResNet50 plate-BN

The smoke test with 4 plate groups per step (4 × 44 images at 256 px) ran out of memory on 12 GB. With 2 groups per step (j_0257) it also ran out of memory: 11.7 GB used. The cause is the fp32 copies in the per-group BN at 256 px and 88 images. Making it fit would need gradient checkpointing or a smaller crop. Given the DINOv2 gain it has been dropped for this submission.

Files:
- Scripts: `tta_screen.py`, `dino_embed.py`, `dino_eval.py`, `dino_parity.py`.
- Results: `tta_screen.json`, `dino_eval*.json`.
- All runs are NodeWrangler jobs on node `amd`: j_0238 to j_0261.

## End-to-end GPU server simulation (j_0267)

`simulate.py --fold source_3` runs `Submission` on the held-out source with a shuffled image order and the negsub20 negcons (at most 20 per plate). Its inputs:
- heads fitted without source_3, with DINOv2;
- the 2 CNNs trained without source_3 (r05 plain and r07 aug).

Result: **test-mix 0.372** (POSCON 0.830, TARGET 0.131). The r07 simulation without DINOv2 gave 0.345; the nine-fold one-CNN component screen without DINOv2 gives 0.368. 13 of 190 plates were routed to the target head. The simulation uses two CNNs and heads fitted without source_3; the router's training CNN descriptors inherit the same single-OOF-matrix caveat described above.

Runtime on the 3080 Ti with 12 CPU threads, 13.9k images, 885 s in total:

| step | time |
|---|---|
| features (20 img/s) | 664 s |
| 2 CNNs | 100 s |
| DINOv2 (120 img/s) | 120 s |

Final assets are in `assets/` at the repository root (342 MB / 326 MiB, sha256 in `assets.sha256`):
- 3 augmented and 2 plain all-data CNNs;
- `heads.npz` with the DINOv2 heads (`d_name` = vit_small_patch14_dinov2.lvd142m);
- `dino.pth`.

## Container test (NodeWrangler j_1522 bundle on `amd`, j_1569 build + run on `dell-bond-edge`)

The test set comes from source_3: 1 target plate and 4 compound plates (449 images in shuffled order) plus 100 negative controls. It is in-sample for the final assets, so it only checks that the container reproduces the venv, not the score.

- The image builds from the repository-root `Dockerfile`: python 3.11.18, torch 2.13.0+cu126, timm 1.0.31, numpy 2.2.6, scipy 1.15.3, skimage 0.25.2. It is 7.3 GB.
- It runs with `--network none` on CPU (16 threads) in 270 s: features 13 s, 5 CNNs 124 s, DINOv2 133 s.
- Output checks:
  - shape (449, 2000), float32, all values finite;
  - argmax agreement with the venv reference (torch 2.6, CPU) of 0.989; accuracy 0.661 in the container vs 0.659 in the venv;
  - mean absolute log-probability difference on live classes of 0.09 (max 0.95). The difference comes from different torch, numpy and scipy versions;
  - the same number of plates is routed to the target head (1 of 5; identity of plates was not compared).
- Run 1 (j_1542) failed on a path bug in the test script, not in the submission: the `--input-ro` bundle lives in `$NW_WORKDIR`, not in the snapshot directory.
- Results are in `docker_test/results/`.
- At the time of runs 1–3 no cluster node had a GPU supported by the cu126 wheel; see the later sections for the cu126 CPU-fallback test and the one-off cu129 GPU test.

### Fable review and run 3 (j_1570)

The Fable review found the following; all fixes are in the submission code at the repository root:

| finding | fix |
|---|---|
| **B1** Metadata rows given as mappings were mis-parsed | `_rows` accepts tuples, mappings with `Metadata_*` keys and DataFrames. Wrong-length rows raise an error, and so do more than 5,000 images on a single plate. |
| **S1** Worker count ignored affinity and cgroup limits | `n_cpus()` uses affinity and the cgroup cpu.max quota, capped at 32. |
| **S2** Output was log-probabilities | Output is now probabilities, like the baselines and the #1 entry (`JCP_RETURN_LOG=1` restores log-probabilities). |
| **S3** Autocast was always bf16 | bf16 only where the GPU supports it, else fp16. |
| — (smaller changes) | Start-up log line (N, sources, plates, CPUs, device); `r_sd > 0` check. |

- **Run 3** used dict test metadata and tuple negcon metadata:
  - `prob_ok` (values in [0, 1], rows sum to 1);
  - argmax agreement 0.989 with the venv reference;
  - 261 s; same routing.
- **B2** (assets in the public repo, plain git files, no LFS; each under 100 MB) is resolved in the public repository layout (not pushed yet).
- **S4** (the test memmap is read 7 times) is not changed, to keep the validated code path.

## Release-repository fresh-clone test (2026-12-19)

The public submission repository layout was assembled: `Dockerfile`, `submission.py`, `jcp_pipeline.py`,
`features.py`, `requirements.txt`, `assets/` (7 files, 342 MB / 326 MiB, plain git, no LFS), `assets.sha256` (root-relative
paths), `README.md`, `docs/credits.md`, `src/`, and `experiments/` at the repository root. The release layout was assembled and tested from fresh clones in several internal drafts; a fresh clone
passes `sha256sum -c assets.sha256` and has no Git LFS attributes/files.

- **j_1745 (grawe, container job, CPU, `--network none`, 12 threads): PASS.** The image was built from the
  repository root (`docker build -t jcp-sub:repo-test .`, image size 7.30 GB), assets verified by
  `sha256sum -c` inside the job, offline run on the 449-image bundle took 656 s (features 28 s, 5 CNNs 309 s,
  DINOv2 319 s with 12 threads). Output valid probabilities, argmax agreement 0.989 with the venv reference,
  same routing (1 of 5 plates). Results in `docker_test/results_repo_cpu/`.
- **j_1746 (grawe, RTX 5080, GPU in container, early release draft): FAILED** with `torch.AcceleratorError: CUDA
  error: no kernel image is available for execution on the device`. The cu126 wheel supports sm_50–sm_90 and the
  RTX 5080 is sm_120; `torch.cuda.is_available()` returned True, so the model was moved to CUDA and crashed.

## GPU in container and CPU fallback (2026-12-19, early release drafts)

- **First fix:** `submission.py` `_cuda_usable()` checked the device capability against
  `torch.cuda.get_arch_list()` and ran a small CUDA probe before choosing CUDA; if unsupported it logs a
  warning and falls back to CPU. This exact-match check was later refined (see below) because it rejects
  Ada GPUs (sm_89) that can run sm_86 cubins. The Dockerfile stays on `torch==2.13.0+cu126` (same as the
  official `batchbench-baselines` template).
- **j_1752 (grawe RTX 5080, cu126 image, GPU visible): PASS via CPU fallback.** Log:
  `warning: CUDA not usable (device sm_120 not in torch arch list (sm_50, sm_60, sm_70, sm_75, sm_80, sm_86, sm_90)); falling back to CPU`,
  then `device cpu (no usable CUDA: slow)`. 362 s on 16 threads for 449 images; valid probabilities, argmax
  agreement 0.989 vs the venv reference, routing identical (1 of 5 plates). Results in
  `docker_test/results_repo_fallback_gpu/`. This used the exact-match version of `_cuda_usable()`.
- **j_1753 (one-off cu129 image, NOT shipped, RTX 5080 GPU): GPU code path works in the
  container.** Image built with `torch==2.13.0+cu129` and `torchvision==0.28.0+cu129` (8.24 GB): `device cuda
  (NVIDIA GeForce RTX 5080)`, 26 s for 449 images (features 16 s, 5 CNNs 7 s, DINOv2 3 s), valid probabilities.
  Against the CPU venv reference: argmax agreement 0.9777 (439/449), accuracy 0.657 vs 0.659; the smoke test's
  0.98 assertion (set for CPU-vs-CPU parity) made the job exit 1, while the output checks passed. The CPU
  reference itself uses bfloat16 autocast for the DINOv2 member (`amp_dtype(cpu)`) and fp32 for the CNN;
  differences also come from torch cu129 vs cu126. Results in `docker_test/results_cu129_gpu_test/`.

## Final review-fix verification (2026-12-19, final clean release tree)

Docker build inputs (Dockerfile, code, assets, license files) are unchanged in the final commit that also
contains these test results and documentation updates.

- **j_1763 import check:** `--help` import/argument parsing of 11 training/validation scripts from a fresh-clone
  root layout using the box venv: all OK. Result: `docker_test/results_script_check/`.
- **j_1755 parity unit test:** the rewritten normalisation/whitening functions (`jcp_pipeline.shrunk_plate_z`,
  `whiten_by`; `r04b/plate_lda.py` uses the same formulas) give max abs diff **0.0** against the old formulas
  on random arrays (4 seeds); collision-free plate keys verified. Result: `docker_test/results_parity/`.
- **j_1760 (grawe, fresh clone, CPU container build + offline smoke, 16 threads): PASS.** Image built from the
  pinned `python:3.11.18-slim` Dockerfile including `/submission/LICENSE`, `LICENSES.md`, `licenses/`,
  `docs/credits.md`, `assets.sha256`: image size 7,303,372,062 bytes (id `faaa57ba…`), offline run 382 s,
  valid probabilities, argmax agreement 444/449 (0.989), same number of target-routed plates (1 of 5).
  Results in `docker_test/results_release_cpu/`.
- **j_1761 (grawe RTX 5080, same cu126 image, GPU visible): PASS via CPU fallback.** New compatibility check:
  `warning: CUDA not usable (device sm_120 has no compatible kernels in torch build (sm_50, sm_60, sm_70,
  sm_75, sm_80, sm_86, sm_90)); falling back to CPU`; 370 s; probabilities valid; 444/449 argmax agreement.
  Results in `docker_test/results_release_fallback_gpu/`.
- **j_1762 (one-off cu129 image, RTX 5080 GPU, not shipped): GPU path works.** `device cuda (NVIDIA GeForce
  RTX 5080)`, 26.2 s for 449 images, valid probabilities, 439/449 (0.9777) argmax agreement vs the CPU
  reference (accuracy 0.657 vs 0.659). The job exits 1 on the smoke script's 0.98 CPU-parity assertion; this is
  expected for the bf16 GPU path and is not a crash. Results in `docker_test/results_release_cu129_gpu/`.
- No node exposes a GPU that the shipped cu126 wheel supports inside a container, so there is no native-GPU
  container run of the cu126 image; its CPU and fallback paths are verified above and the CUDA code path is
  verified with the one-off cu129 build (the GPU code itself was also validated in the earlier source_3
  simulation, j_0267, and final-asset smoke, j_0269, in the venv on a 3080 Ti).
