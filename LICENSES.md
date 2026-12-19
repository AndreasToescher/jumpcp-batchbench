# Licenses, attribution and compliance

This repository is the submission of Andreas Töscher to the [BatchBench JUMP-CP leaderboard](https://huggingface.co/spaces/ai-lab-jku/jumpcp-challenge). It contains our own code and trained weights; third-party components are listed here. All entries were verified on 2026-12-19.

## Contents of this repository

| item | what it is | license / terms |
|---|---|---|
| code in this repository (`submission.py`, `jcp_pipeline.py`, `features.py`, `src/`, `experiments/`) | our submission code, hand-crafted features, training, validation and test code | MIT License, see [`LICENSE`](LICENSE) |
| `assets/heads.npz` | our fitted LDA heads, PCA matrix and router coefficients | MIT License |
| `assets/cnn_*.pt` | 5 fine-tuned ResNet18 checkpoints (5-channel input; 3 seeds with plate-group augmentation, 2 plain), derived from timm `resnet18.a1_in1k` | MIT for our code and modifications; the upstream timm weights are Apache-2.0 and the Apache terms continue to apply to these derived checkpoints. See [`licenses/NOTICE.md`](licenses/NOTICE.md) and [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt) |
| `assets/dino.pth` | frozen DINOv2 ViT-S/14 backbone weights exported from timm `vit_small_patch14_dinov2.lvd142m` with `img_size=448` | Apache-2.0; see [`licenses/NOTICE.md`](licenses/NOTICE.md) and [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt) |
| `docs/pipeline.svg`, `docs/validation.svg`, `README.md`, `docs/credits.md` | our text and figures | MIT License |

`assets.sha256` lists the sha256 of the seven asset files. The weights are committed as ordinary Git files (no Git LFS). The license files and `assets.sha256` are also copied into the inference image (`/submission`).

## Direct runtime dependencies installed in the container

These primary licenses are a summary for the direct runtime dependencies of the inference image (`requirements.txt` plus the torch/torchvision pins in the `Dockerfile`). They are installed from PyPI / the PyTorch wheel index at build time; they are not vendored in this repository. The full license files of each package, its transitive dependencies and the CUDA runtime libraries bundled in the PyTorch wheel are part of the installed distribution metadata in the image. The base image (`python:3.11.18-slim`, pinned to the tested Python patch version) also contains operating-system software with its own licenses.

| package | tested version | primary license |
|---|---|---|
| Python | 3.11.18 | PSF-2.0 (the slim image also contains other OS components) |
| torch | 2.13.0+cu126 | BSD-3-Clause (PyPI metadata declares a broader expression covering bundled components; see its license files) |
| torchvision | 0.28.0+cu126 | BSD-3-Clause |
| timm | 1.0.31 | Apache-2.0 |
| numpy | 2.2.6 | BSD-3-Clause |
| scipy | 1.15.3 | BSD-3-Clause |
| scikit-image | 0.25.2 | BSD-3-Clause (with component-specific terms) |
| joblib | 1.6.0 | BSD-3-Clause |

## Training and validation dependencies

The scripts in `experiments/` need the runtime dependencies above plus PyTorch/torchvision and the packages in [`requirements-train.txt`](requirements-train.txt): `pandas==2.3.3` (BSD-3-Clause) and `scikit-learn==1.7.2` (BSD-3-Clause). They are not installed in the inference image.

## Data

No dataset is redistributed in this repository.

- **Training and validation data:** the challenge dataset [ai-lab-jku/jumpcp-challenge-datasets](https://huggingface.co/datasets/ai-lab-jku/jumpcp-challenge-datasets) on Hugging Face (JUMP-CP-2k at 500 px and the negative-control subset). The Hugging Face dataset page shows no separate license card; its use is governed by the BatchBench challenge rules.
- **Source of the images:** the JUMP Cell Painting dataset (cpg0016), Cell Painting Gallery, Broad Institute, released under [CC0 1.0 Universal](https://registry.opendata.aws/cellpainting-gallery/) (data) / MIT (repository artifacts). Please cite Chandrasekaran et al. (2024) and Weisbart et al. (2024) (see [`docs/credits.md`](docs/credits.md)).
- **Private test data** (sources 4, 6, 9, 13) was never used, downloaded or inspected; no model pre-trained on JUMP or any Cell Painting data is used. Only the nine public sources (1, 2, 3, 5, 7, 8, 10, 11, 15) are used for training and leave-one-source-out validation; `src/jcp_common.py` checks the loaded metadata against this allowlist.

## External code and ideas

The repository was written from scratch. The following public repositories were read for ideas and are credited in [`docs/credits.md`](docs/credits.md):

- [ml-jku/batchbench-baselines](https://github.com/ml-jku/batchbench-baselines) — challenge baseline/template. The repository has no license file. We use the challenge's prescribed `Submission.adapt()/predict()` interface and follow the official Dockerfile base/torch setup as intended by the challenge; no other code was copied.
- [daenuprobst/batchbench-simple](https://github.com/daenuprobst/batchbench-simple) — repository has no license file. Its published protocol (per-plate median/MAD scaling, per-group shrunk whitening, plate-type-routed LDA, tile averaging) inspired our feature profiling. Earlier internal drafts of the normalization/whitening helpers were very close to its `evaluate.py`; because that repository has no license, those helpers were rewritten independently from the mathematical specification for this release (both in `experiments/r04b_plate_lda/plate_lda.py` and in `jcp_pipeline.py`) and checked for numerical parity. No code from that repository is included in this release.
- [Mohamednajdawi/batchbench-baselines](https://github.com/Mohamednajdawi/batchbench-baselines) — repository has no license file. Used only as a published reference for checkpoint ensembling; no code was copied.
- [ml-jku/cs-arm-bn](https://github.com/ml-jku/cs-arm-bn) — GPL-3.0. Used only as the published idea of negative-control-stabilised BatchNorm; no code was copied.
- CellProfiler and Caicedo et al. (2017) — the design of our own hand-crafted feature set in `features.py` follows the published profiling concept; no CellProfiler code is used.

If any code were reused it would be listed here with its source file and commit; none is.
