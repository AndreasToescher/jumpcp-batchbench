# Reproducing the submission assets

The public repository has the Dockerfile, inference code and the seven model assets at its root; the
training and validation code lives here in `experiments/`. All commands below run from the repository root.

## Dependencies and data layout

Inference dependencies are in `requirements.txt` (plus torch/torchvision pinned in the Dockerfile). The
training and validation scripts additionally need the packages in `requirements-train.txt` (`pandas`,
`scikit-learn`) and PyTorch with CUDA for GPU steps. Set `PYTHON` to your interpreter when using the shell
launchers.

Data is not committed. The expected layout (see `src/jcp_common.py`) is:

```text
data/raw/
  2k/500x500/train_data_images.npy      (95,215, 500, 500, 5) uint8, 119,018,750,128 bytes
  2k/500x500/train_data_labels.npy      int labels, 761,848 bytes
  2k/500x500/train_data_metadata.npz    image_id, source_id, batch_id, plate_id, group, 2,564,951 bytes
  negcons/500x500/negcons_train_data_images.npy   (70,463, 500, 500, 5) uint8, 88,078,750,128 bytes
  negcons/500x500/negcons_train_data_metadata.npz metadata, 1,873,849 bytes
```

Download the five public files from the challenge dataset with the resumable downloader:

```bash
src/download.sh data/raw \
  2k/500x500/train_data_images.npy \
  2k/500x500/train_data_labels.npy \
  2k/500x500/train_data_metadata.npz \
  negcons/500x500/negcons_train_data_images.npy \
  negcons/500x500/negcons_train_data_metadata.npz
```

`src/jcp_common.py` checks every loaded metadata file against the nine public sources
(1, 2, 3, 5, 7, 8, 10, 11, 15) and raises an error for any other source; sources 4, 6, 9 and 13 are never
used.

## Steps used for the submitted assets

Create the working directories first (the scripts write under `data/`):

```bash
mkdir -p data/r05 data/r06 data/r07_final data/r07_final_noaug data/r08 data/r08/sim3
```

1. **Compact negative-control subset** (20 per plate, seeded):
   ```bash
   python -I experiments/r05_hires/make_negsub.py --k 20
   # -> data/raw/negcons/500x500/negsub20_images.npy and negsub20_idx.npy
   ```
2. **Hand-crafted features** (CPU, about 42 min on 40 cores; shape `(95215, 4, 253)`):
   ```bash
   python -I experiments/r06_features/features.py \
     data/raw/2k/500x500/train_data_images.npy data/r06/train_feats.npy --n_jobs 40
   ```
3. **Nine leave-one-source-out CNN models and logits** (r05 recipe: ResNet18 from
   `resnet18.a1_in1k`, 500 px inputs with 256 px random crops, plate-group BatchNorm, 6000 steps):
   ```bash
   python -I experiments/r01_baseline/train_loso.py --out data/r05 \
     --folds source_1,source_2,source_3,source_5,source_7,source_8,source_10,source_11,source_15 \
     --res 500 --crop 256 --groups 4 --n_treat 32 --n_neg 12 --eval_ctx 96 --workers 4 --steps 6000
   # -> data/r05/{fold}_model.pt, {fold}_logits.npy, {fold}_idx.npy, {fold}_metrics.json
   ```
   `experiments/r05_hires/chain.sh` is the cluster launcher used for this step (two batches of folds).
4. **Final all-data CNNs** (same recipe, all nine sources, `--all_data`):
   ```bash
   # three plate-group-augmented seeds -> data/r07_final/all_seed{0,1,2}_model.pt
   for seed in 0 1 2; do
     python -I experiments/r01_baseline/train_loso.py --out data/r07_final --all_data --seed $seed \
       --res 500 --crop 256 --groups 4 --n_treat 32 --n_neg 12 --eval_ctx 96 --workers 4 --steps 6000 \
       --scale_aug 0.8,1.25 --chan_drop 0.15 --blur 0.3
   done
   # two plain seeds -> data/r07_final_noaug/all_seed{10,11}_model.pt
   for seed in 10 11; do
     python -I experiments/r01_baseline/train_loso.py --out data/r07_final_noaug --all_data --seed $seed \
       --res 500 --crop 256 --groups 4 --n_treat 32 --n_neg 12 --eval_ctx 96 --workers 4 --steps 6000
   done
   ```
   Both recipes use the same training setup (ResNet18 initialised from timm `resnet18.a1_in1k`,
   256 px crops of the 500 px images, 6000 steps, 5-channel stem); "plain" means without the additional
   plate-group augmentation (random scale 0.8–1.25, channel dropout, blur). `experiments/r07_final/chain.sh`
   and `chain_noaug.sh` are the cluster launchers for these runs.
5. **DINOv2 embeddings and frozen checkpoint** (GPU):
   ```bash
   python -I experiments/r08_screens/dino_embed.py --set train --tag dino
   # -> data/r08/dino_train.npy (95215, 5, 768) float16
   python -I experiments/r08_screens/dino_parity.py --tag dino --save data/r08/dino_vits.pth
   # saves the 448-px timm state dict (= assets/dino.pth) and checks embedding parity (cosine > 0.999)
   ```
6. **Heads and router** (all nine public sources):
   ```bash
   python -I experiments/r07_final/fit_heads.py --dino dino --pca 512 --out data/r08/heads_dino.npz
   # -> data/r08/heads_dino.npz (= assets/heads.npz)
   ```
7. **Assemble the asset directory**:
   ```bash
   cp data/r07_final/all_seed0_model.pt   assets/cnn_aug_seed0.pt
   cp data/r07_final/all_seed1_model.pt   assets/cnn_aug_seed1.pt
   cp data/r07_final/all_seed2_model.pt   assets/cnn_aug_seed2.pt
   cp data/r07_final_noaug/all_seed10_model.pt assets/cnn_plain_seed10.pt
   cp data/r07_final_noaug/all_seed11_model.pt assets/cnn_plain_seed11.pt
   cp data/r08/heads_dino.npz assets/heads.npz
   cp data/r08/dino_vits.pth  assets/dino.pth
   (cd "$PWD" && sha256sum assets/* > assets.sha256)   # paths are relative to the repository root
   ```
   Verify with `sha256sum -c assets.sha256`.

## Validation commands

```bash
# 9-fold component screen with one r05 CNN per fold (dino_eval.json):
python -I experiments/r08_screens/dino_eval.py --mus 0,0.5,1,2

# same screen through the shipped inference code jcp_pipeline.combine (cv_heads_dino.json):
python -I experiments/r07_final/fit_heads.py --cv --lams 3 --dino dino --mus 0,0.5,1 \
  --cv_out data/r08/cv_heads_dino.json

# end-to-end simulation on source_3 (r08_screens/README.md), using models fit without source_3:
#   r05 holdout model from step 3 (data/r05/source_3_model.pt) and the r07 augmented holdout model:
python -I experiments/r01_baseline/train_loso.py --out data/r07_aug --folds source_3 \
  --res 500 --crop 256 --groups 4 --n_treat 32 --n_neg 12 --eval_ctx 96 --workers 4 --steps 6000 \
  --scale_aug 0.8,1.25 --chan_drop 0.15 --blur 0.3
python -I experiments/r07_final/fit_heads.py --holdout source_3 --dino dino --pca 512 \
  --out data/r08/sim3/heads.npz
cp data/r05/source_3_model.pt data/r08/sim3/cnn_r05_source_3.pt
cp data/r07_aug/source_3_model.pt data/r08/sim3/cnn_r07aug_source_3.pt
cp data/r08/dino_vits.pth data/r08/sim3/dino.pth
python -I experiments/r07_final/simulate.py --fold source_3 --assets data/r08/sim3 \
  --out data/r08/sim3/simulate.json

# container smoke bundle (test/, assets/, ref_lp.npy, ref.json in log-probability format):
python -I experiments/r08_screens/make_docker_test.py --out data/r08/bundle
# The runner experiments/r08_screens/docker_test/build_and_test_repo.sh [cpu|gpu] expects the bundle
# at $NW_WORKDIR/bundle. For a local run from the repository root (with Docker available):
NW_WORKDIR="$PWD/data/r08" bash experiments/r08_screens/docker_test/build_and_test_repo.sh cpu
# In NodeWrangler, submit data/r08/bundle as --input-ro <dir>=bundle (it appears at $NW_WORKDIR/bundle).
# The runner builds the repo-root Dockerfile and runs docker_smoke.py offline. build_and_test.sh is the
# historical ctx/ layout runner.
```

## Interpretation notes and limitations

- The 9-fold screen loads a single r05 CNN per fold (`data/r05/{fold}_logits.npy`). The final package uses
  a 5-seed CNN ensemble, so the 0.396 screen is a proxy for the selected recipe, not a measurement of the
  final 5-seed ensemble. The source_3 simulation uses two CNNs (r05 plain + r07 augmented) plus DINOv2.
- The router is not fully nested: the CNN descriptor for a training plate of source *s* uses the r05 OOF
  logits for *s* (a model trained on the other eight sources, which includes the outer held-out fold).
  The CNN scored on the outer fold itself and all LDA/DINOv2 heads are fitted without that fold.
- The historical launchers (`*/chain*.sh`) assume a plain shell with `PYTHON` set; they were originally
  run with NodeWrangler job status files and are kept for reference. Prefer the individual commands above.
- `experiments/r08_screens/docker_test/build_and_test.sh` is the historical `ctx/` layout runner;
  `build_and_test_repo.sh` is the repository-root layout runner used for the release tests.
