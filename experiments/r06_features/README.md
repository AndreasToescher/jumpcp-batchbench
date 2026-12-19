# r06 (round B): own hand-crafted features at native 500 px

`features.py` — own implementation (idea credit: CellProfiler-style profiling; BatchBench #1 entry
batchbench-simple, studied only, no code reused). Per 250x250 tile (4 per image), 253 features:
nuclei (Otsu on DNA + distance-transform watershed), cells (watershed of the non-DNA stains from the nuclei
seeds), per-object morphology (median + IQR), per-channel intensity quantiles, nucleus / cytoplasm ratios,
per-cell compartment intensities, radial profile around nuclei, granularity spectrum (grey openings),
LoG spot density, gradient energy, GLCM texture, cross-channel correlations. 95,215 images in 42 min on
40 cores of the box.

`evaluate_feats.py` — r04b protocol on these features: robust z-score per plate and tile, tile mean,
whitening per (source, plate type), plate-type-routed LDA (target plates: 301 classes; compound plates:
8 POSCONs), optional HGB on compound plates, blend with r01 CNN log-probs (lam).

## Results (9-fold LOSO, fold-mean subset accuracies, test-mix weights)

| model | POSCON | TARGET | mix | source_2 mix |
|---|---:|---:|---:|---:|
| r01 CNN (routed) | 0.632 | 0.053 | 0.258 | 0.292 |
| r06 LDA | 0.684 | 0.131 | 0.320 | 0.395 |
| r06 LDA + 1.0 x CNN | 0.722 | 0.135 | 0.335 | 0.400 |
| r06 LDA/HGB | 0.695 | 0.131 | 0.324 | |
| r06 LDA/HGB + 0.5 x CNN | 0.725 | 0.136 | **0.337** | 0.402 |

Per-plate assignment (r02) on r06 log-probs: Hungarian 0.318 / Sinkhorn 0.322 vs argmax 0.320 — no gain again.

## Screens (variants.py, variants2.py; feature-only, no CNN)

| variant | mix | note |
|---|---:|---|
| base (above) | 0.320 | |
| whitening shrink 0.1 / 0.4 | 0.319 / 0.320 | flat |
| no whitening | 0.304 | whitening is worth +0.016 |
| whitening per source only | 0.320 | |
| signed-log features | 0.322 | |
| tiles as LDA samples, mean tile log-prob | 0.323 | |
| LDA shrinkage 0.05 / 0.3 | 0.322 / 0.320 | |
| **signed-log + tiles** | **0.326** | new feature-only best |
| same features on 200 px images | 0.197 | resolution matters a lot |
| 500 + 200 px concatenated | 0.319 | 200 px hurts |
| plate reference = negcons (20/plate) instead of treated median | 0.316 | worse by 0.010 |

## r05 (A) early: 500 px CNN source_2 = 0.402 (POSCON 0.851, TARGET 0.171); r06 + r05 blend (lam 2) source_2 = 0.424.
