# Results (full run: 55,000 training images, official 10,000-image test set)

### 7.1 Ablation (official test set)

| Model | Accuracy (%) | Error (%) | Macro-F1 | Fit (s) | Predict (ms/img) |
|---|---|---|---|---|---|
| A0 Baseline: PCA(90) + SVM (original) | 98.20 | 1.80 | 0.9819 | 50 | 1.35 |
| A1 + Deskew (M1) | 98.70 | 1.30 | 0.9869 | 32 | 0.99 |
| A2 + Deskew + Topology | 99.04 | 0.96 | 0.9903 | 28 | 0.64 |
| A3 + Deskew + HOG | 99.13 | 0.87 | 0.9913 | 30 | 0.88 |
| A4 TOPO-SVM (Deskew + HOG + Topology) | 99.30 | 0.70 | 0.9929 | 30 | 1.14 |

### 7.2 Targeted confusion pairs

| Confusion (true -> predicted) | Baseline errors | TOPO-SVM errors | Reduction |
|---|---|---|---|
| 4 -> 9 | 13 | 4 | 69% |
| 9 -> 4 | 13 | 7 | 46% |
| 7 -> 2 | 9 | 2 | 78% |
| 2 -> 7 | 7 | 0 | 100% |
| 7 -> 9 | 7 | 2 | 71% |
| 7 -> 1 | 6 | 2 | 67% |

### 7.3 Conformal prediction (T = 0.227)

| alpha | Target | Coverage (%) | Avg set size | Singletons (%) | Abstain (%) | Singleton acc (%) |
|---|---|---|---|---|---|---|
| 0.01 | 99% | 98.76 | 0.992 | 99.22 | 0.78 | 99.54 |
| 0.02 | 98% | 97.80 | 0.981 | 98.13 | 1.87 | 99.66 |
| 0.05 | 95% | 94.76 | 0.950 | 94.96 | 5.04 | 99.79 |
| 0.1 | 90% | 89.51 | 0.897 | 89.69 | 10.31 | 99.80 |
Min per-class coverage at alpha=0.05: 89.01% (class 7)

### 7.4 OOD rejection (alpha = 0.05)

| Input set | Flagged |
|---|---|
| MNIST test (false alarm) | 5.04% |
| Fashion-MNIST (detection) | 33.80% |
| AUROC (max-probability score) | 0.5378 |

### 7.5 Wild-MNIST (2,000 digits)

| Preprocessing | Baseline acc (%) | TOPO-SVM acc (%) |
|---|---|---|
| Naive (original load_custom_image) | 10.05 | 11.10 |
| MNIST-faithful (M4, proposed) | 96.80 | 98.80 |

### 7.6 Robustness (2,000 test digits)

| Perturbation | Baseline (%) | TOPO-SVM (%) | Gain (pp) |
|---|---|---|---|
| Clean | 98.10 | 99.20 | +1.10 |
| Rotate +15 | 95.35 | 98.20 | +2.85 |
| Rotate -15 | 94.15 | 97.80 | +3.65 |
| Rotate +30 | 78.15 | 92.10 | +13.95 |
| Shift 3 px | 19.95 | 99.20 | +79.25 |
| Noise 0.2 | 87.85 | 71.25 | -16.60 |
| Noise 0.4 | 44.45 | 10.65 | -33.80 |
| Thicker strokes | 96.70 | 98.85 | +2.15 |
| Thinner strokes | 84.85 | 92.70 | +7.85 |

### 7.7 Spectral clustering (5,000 samples)

| Representation | ACC (%) | NMI | ARI | Completeness | Homogeneity |
|---|---|---|---|---|---|
| Baseline: kPCA-RBF(90) on raw pixels | 63.30 | 0.676 | 0.543 | 0.693 | 0.661 |
| Proposed: deskew + HOG + topology fusion | 97.62 | 0.942 | 0.949 | 0.942 | 0.942 |
