# r04a — profiling-style LDA head on r01 CNN embeddings

Script `embed_lda.py` (fold model from r01 → 512-d pooled embeddings of all images and negcons, per-plate BN
groups → optional plate centring on negcons + per-source ZCA whitening on negcons → L2 → LDA lsqr, shrinkage 0.1).
Runs on the 3080 Ti box via `box_chain.sh` after r01 (55 s embedding per fold).

## source_2 (2026-12-01)

| head | POSCON | TARGET | REST | test-mix |
|---|---:|---:|---:|---:|
| r01 CNN softmax head (reference) | 0.696 | 0.072 | 0.002 | **0.292** |
| LDA, raw embeddings | 0.617 | 0.078 | 0.005 | 0.266 |
| LDA, plate-centred | 0.601 | 0.076 | 0.005 | 0.260 |
| LDA, centred + per-dim scale | 0.599 | 0.065 | 0.006 | 0.253 |
| LDA, centred + ZCA (eps 0.1 / 1 / 10 × mean eig) | 0.592 / 0.597 / 0.602 | 0.068 / 0.067 / 0.073 | 0.006 | 0.252 / 0.253 / 0.258 |

Bug found and fixed: the first version whitened with `x @ V Λ^{-1/2}` per source (PCA whitening), which maps every
source into its own eigenbasis (arbitrary order/sign/rotation) → coordinates not comparable across sources →
test-mix 0.027. ZCA (`x @ V Λ^{-1/2} Vᵀ`) fixes it.

**Reading:** on embeddings of a CNN that already normalises per plate inside the network, an LDA head is no better
than the softmax head (TARGET +0.006 at best, POSCON −0.08). The #1 entry's advantage (TARGET 0.195 on source 2)
comes from its features, not from LDA. Next lever = the representation itself (resolution, training, features).
