# r02 — per-plate assignment (L1) on r01 out-of-fold logits

Script: `assign.py <oof_dir>`. Plate type from plate size (≥ 250 → target plate); POSCON count = images whose
masked argmax is a POSCON; Hungarian with capacity ceil(expected copies) (+1 slack for POSCON); Sinkhorn τ = 1.

## source_2 (r01 logits)

| method | POSCON | TARGET | test-mix |
|---|---:|---:|---:|
| argmax | 0.696 | 0.072 | 0.292 |
| mask (allowed classes per plate type) | 0.697 | 0.072 | 0.292 |
| Hungarian | 0.695 | 0.064 | 0.286 |
| Sinkhorn | 0.708 | 0.034 | 0.275 |

Oracle check, compound-plate POSCON rows only: argmax 0.700 → Hungarian with the TRUE counts 0.714 (cap+1: 0.711).

**Reading:** with in-domain-normalised features the classifier has little plate-level bias left, so L1 is worth
≤ +0.005 overall here. The toy model's assumption (strong shared plate bias) does not hold on source 2. It may
still matter on the far more shifted private sources; the other LOSO folds will show whether some sources have
bias. The bottleneck is the representation (TARGET median rank 55 / 301).

r03 (cross-plate prototypes, β = 1, T = 0.1): it0 0.286 → it1 0.289 → it3 0.286, flat.
