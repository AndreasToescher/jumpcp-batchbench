# r04b: plate-type-routed LDA on r01 CNN embeddings

Protocol idea from batchbench-simple (#1 entry, studied only, own code): per-plate robust z-score
(median/MAD of the plate's treated images), whitening per (source, plate type) with shrinkage 0.2,
plate type by size (>= 250 images), separate LDA per plate type (target plates: 301 classes;
compound plates: 8 POSCON classes). Blend: score = log p_LDA + lam * log p_CNN on the same classes.

9-fold LOSO, fold-mean subset accuracies, mix with test weights (results.json):

| head | POSCON | TARGET | mix |
|---|---:|---:|---:|
| CNN head, routed (lam = cnn) | 0.632 | 0.053 | 0.258 |
| routed LDA (lam 0) | 0.599 | 0.062 | 0.251 |
| LDA + 1 x CNN | 0.616 | 0.064 | 0.258 |
| LDA + 2 x CNN | 0.622 | 0.063 | 0.260 |

Plain r01 argmax (no routing) = 0.256. Routing + LDA gives TARGET +0.01 at most; the CNN embedding does
not carry the TARGET signal the #1 entry's hand-crafted features carry (their source_2 TARGET 0.195 vs ours 0.077).
Caveat: training-source embeddings come from the model trained on them (optimistic fit for LDA).
