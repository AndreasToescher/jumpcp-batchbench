# Third-party model notices

This repository redistributes model weights derived from the upstream works below. Both upstream model cards
and repositories list the weights under the Apache License 2.0; the license text is in
[`Apache-2.0.txt`](Apache-2.0.txt).

## ResNet18 checkpoints: `assets/cnn_aug_seed{0,1,2}.pt`, `assets/cnn_plain_seed{10,11}.pt`

- **Upstream:** timm `resnet18.a1_in1k` (ImageNet-1k weights),
  https://huggingface.co/timm/resnet18.a1_in1k (Hugging Face revision
  `491b427b45c94c7fb0e78b5474cc919aff584bbf`; model card and timm 1.0.31: Apache-2.0). Architecture: He
  et al., "Deep Residual Learning for Image Recognition" (2015); training recipe: Wightman et al., "ResNet
  strikes back" (2021); ImageNet: Deng et al. (2009); timm by Ross Wightman (Apache-2.0).
- **Changes by Andreas Töscher (2026):** the input convolution was adapted from 3 to 5 channels; the classifier
  was replaced by a 2,000-class linear head; the networks were fine-tuned on the public JUMP-CP BatchBench
  challenge data (sources 1, 2, 3, 5, 7, 8, 10, 11, 15 and their negative controls only). Five seeds were
  trained: three with plate-group augmentation (random scaling 0.8–1.25, channel dropout, blur) and two
  without. Training implementation: `experiments/r01_baseline/train_loso.py`; launchers:
  `experiments/r05_hires/chain.sh` and `experiments/r07_final/chain*.sh`.
- **License of the distributed files:** our code and the fine-tuning modifications are offered under the MIT
  License (`LICENSE`); the upstream timm weights and the Apache-2.0 terms continue to apply to the derived
  checkpoints, and this notice and `Apache-2.0.txt` are shipped with them.

## Frozen DINOv2 ViT-S/14 backbone: `assets/dino.pth`

- **Upstream:** timm `vit_small_patch14_dinov2.lvd142m`,
  https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m (Hugging Face revision
  `4610ca143709d58a633b6397a74412c2c3842454`; model card and timm 1.0.31: Apache-2.0); original DINOv2 by
  Meta AI (Oquab et al., 2023; code and models Apache-2.0). Pretrained on LVD-142M natural images; no Cell
  Painting data.
- **Changes by Andreas Töscher (2026):** exported as a timm state dict from a model created with
  `img_size=448` and `num_classes=0`. The resolution change from the timm default (518 px) to 448 px
  interpolates the positional embeddings to a 32 × 32 patch grid (1,025 tokens including the class token).
  The architecture is otherwise unchanged, and the backbone was frozen (not trained) during challenge
  training. Export code: `experiments/r08_screens/dino_parity.py --save` and
  `jcp_pipeline.build_dino`.
- **License of the distributed file:** Apache-2.0, with this notice and `Apache-2.0.txt` shipped along with
  the file.

## Other assets

`assets/heads.npz` (LDA heads, PCA matrix and router coefficients fitted on the public challenge data) and
the figures `docs/pipeline.svg` and `docs/validation.svg` are original work by Andreas Töscher and are
released under the MIT License (`LICENSE`).
