# Credits and references — JUMP-CP BatchBench

Sources, ideas and references used for this submission (Andreas Töscher). License details are summarised in
[`LICENSES.md`](../LICENSES.md) and [`licenses/NOTICE.md`](../licenses/NOTICE.md).

## Task, data and rules

| what | reference | used for |
|---|---|---|
| BatchBench challenge and leaderboard | Topf, Sanchez-Fernandez, Klambauer (JKU Linz), "BatchBench: Benchmarking AI Robustness to Batch Effects and Domain Shift in Biomedical Images — A JUMP Cell Painting Leaderboard", [arXiv:2610.30104](https://arxiv.org/abs/2610.30104) (2026); https://huggingface.co/spaces/ai-lab-jku/jumpcp-challenge | task definition, splits, rules, leaderboard and baseline numbers, private-test composition weights |
| JUMP-CP-2k challenge datasets | https://huggingface.co/datasets/ai-lab-jku/jumpcp-challenge-datasets (2k/500x500 images, labels, metadata; negcons/500x500) | training and leave-one-source-out validation (public sources 1, 2, 3, 5, 7, 8, 10, 11, 15) |
| JUMP Cell Painting dataset (cpg0016) and Cell Painting Gallery | Chandrasekaran et al., Nature Methods 21 (2024), "Three million images and morphological profiles of cells treated with matched chemical and genetic perturbations", https://doi.org/10.1038/s41592-024-02241-6; Weisbart et al., Nature Methods 21 (2024), "Cell Painting Gallery: an open resource for image-based profiling", https://doi.org/10.1038/s41592-024-02399-z; data CC0 1.0 (https://registry.opendata.aws/cellpainting-gallery/, https://github.com/broadinstitute/cellpainting-gallery) | original microscopy data behind the challenge; cite as requested by the Gallery |

## Baseline and prior submissions

| what | reference | license | used for |
|---|---|---|---|
| Official BatchBench baselines and submission template (ResNet18, AdaBN, TENT, ARM-BN, CS-ARM-BN, CORAL, DANN, MAE-TTT) | https://github.com/ml-jku/batchbench-baselines (snapshot 2026-12-19) | no license file | submission interface (`Submission.adapt()`/`predict()`), Dockerfile base image and PyTorch setup (official template), baseline reference |
| "batchbench-simple" by daenuprobst (team Probstlab), leaderboard #1 on 2026-11-30 | https://github.com/daenuprobst/batchbench-simple (commit `f5dd85a`) | no license file | published observations on plate types (target vs compound plates), plate-type routing, per-plate robust scaling of image features, tile averaging, per-group shrunk whitening, routed LDA. The final code is an independent implementation of this protocol; no code from that repository is included (see [`LICENSES.md`](../LICENSES.md)) |
| CS-ARM-BN | Sanchez-Fernandez, Pinetz, Zellinger, Klambauer, "Stabilizing In-Context Multi-Source Domain Adaptation for Biomedical Images Through Controls", ICML 2026 ([PMLR v306](https://proceedings.mlr.press/v306/sanchez-fernandez26a.html); [arXiv:2604.20824](https://arxiv.org/abs/2604.20824)) | paper; code repo ml-jku/cs-arm-bn is GPL-3.0 (not used) | idea of using negative-control images as stable context for per-plate BatchNorm statistics and input normalisation |
| CS-ARM-BN ensemble + flip TTA by Mohamednajdawi | https://github.com/Mohamednajdawi/batchbench-baselines | no license file | published reference for checkpoint ensembling; no code copied |
| CellProfiler-style image-based profiling | Caicedo et al., Nature Methods 14 (2017), 849–863, "Data-analysis strategies for image-based cell profiling", https://doi.org/10.1038/nmeth.4397; Stirling et al., BMC Bioinformatics 22 (2021), "CellProfiler 4: improvements in speed, utility and usability", https://doi.org/10.1186/s12859-021-04344-9 | papers; no CellProfiler code used | design inspiration for our own hand-crafted feature set in `features.py` (segmentation-based cell/nucleus counts, morphology, intensity, texture, granularity) |
| Official supervised ViT-Small baseline | `submissions/submission_vit_small.py` in https://github.com/ml-jku/batchbench-baselines | no license file | reference context only; no code or weights used |

## Pretrained models and libraries

| what | reference | license | used for |
|---|---|---|---|
| ResNet18 in timm (`resnet18.a1_in1k`) | He et al., "Deep Residual Learning for Image Recognition", [arXiv:1512.03385](https://arxiv.org/abs/1512.03385); Wightman et al., "ResNet strikes back: An improved training procedure in timm", [arXiv:2110.00476](https://arxiv.org/abs/2110.00476); https://huggingface.co/timm/resnet18.a1_in1k | Apache-2.0 (model card, timm) | ImageNet-1k initialisation of the 5 CNN checkpoints (ImageNet data: Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database", CVPR 2009); then fine-tuned on the challenge's public data |
| DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) | Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", [arXiv:2304.07193](https://arxiv.org/abs/2304.07193); https://github.com/facebookresearch/dinov2; https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m | Apache-2.0 (repository, model card, timm) | frozen feature extractor for the third ensemble member; weights optionally exported at 448 px as `assets/dino.pth` (see `licenses/NOTICE.md`) |
| timm (PyTorch Image Models, R. Wightman) | https://github.com/huggingface/pytorch-image-models | Apache-2.0 | model architectures and pretrained-weight loading (`resnet18.a1_in1k`, `vit_small_patch14_dinov2.lvd142m`) |

Nothing from the repositories listed above is copied into our code; `experiments/r04b_plate_lda`, `r06_features`, `r07a_stress`, `r07_final` and `r08_screens` are own implementations of the credited ideas. If code were reused it would be listed here with its source file and commit.
