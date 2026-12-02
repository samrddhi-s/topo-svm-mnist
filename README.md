# TOPO-SVM: Topology-Aware, Deskewed and Conformal Handwritten Digit Recognition

A CPU-only, interpretable digit recogniser for MNIST that extends a classical PCA + RBF-SVM pipeline with shape (topology) features, calibrated uncertainty, and preprocessing that works on real-world images.

## Why

A single clean-test accuracy hides three weaknesses of classical MNIST pipelines:

- **They ignore shape.** PCA treats an image as a list of pixels, yet whether a 9's loop is closed is what separates it from a 4.
- **They never signal uncertainty.** An SVM always returns exactly one label, even for a smudge.
- **They break on real inputs.** A phone photo of a digit is not white-on-black, size-normalised and centred like MNIST.

## What TOPO-SVM adds

| Module | What it does |
|---|---|
| **M1 Deskewing** | Moment-based shear correction that also re-centres the digit |
| **M2 Topology + HOG fusion** | 28 human-readable shape features (holes, skeleton endpoints and junctions, geometry, ink profiles) fused with HOG and PCA pixels through a block-balanced RBF kernel |
| **M3 Conformal prediction** | Temperature-calibrated split-conformal layer that returns a set of labels, or abstains, at a chosen confidence level |
| **M4 MNIST-faithful preprocessing** | Auto-inversion, Otsu crop, 20-pixel fit and centre-of-mass centring for any input image, tested on a simulated "Wild-MNIST" benchmark |
| **M5 Robustness benchmark** | Rotation, shift, noise and stroke-thickness corruptions |

The same features are also used without labels for spectral clustering.

## Results

Full run: 55,000 training images, official 10,000-image test set. All tables are in [`results.md`](results.md).

| | Baseline (PCA-90 + SVM) | TOPO-SVM |
|---|---|---|
| Test error | 1.80% | **0.70%** (61% relative reduction) |
| Six most frequent confusions (e.g. 4↔9, 7↔2) | 55 errors | **17 errors** |
| Accuracy after a 3-pixel shift | 19.95% | **99.20%** |
| Wild-MNIST accuracy (with faithful preprocessing) | 96.80% | **98.80%** |
| Spectral-clustering accuracy (no labels) | 63.30% | **97.62%** |

- **Conformal layer (α = 0.05):** abstains on 5.04% of test digits and is 99.79% accurate on the rest.
- **Ablation:** each module helps. Deskewing alone cuts the error from 1.80% to 1.30%; adding topology and HOG brings it to 0.70%.

**Negative results, reported honestly:**
- TOPO-SVM is *less* robust than the baseline to heavy Gaussian noise, because noise breaks the binary masks the topology features rely on.
- Confidence-based rejection detects out-of-distribution images (Fashion-MNIST) only weakly (AUROC 0.54).

## Run it

```bash
pip install -r requirements.txt
python topo_svm_mnist.py --n_train 10000 --ood      # quick run, ~10 min on CPU
python topo_svm_mnist.py --ood                      # full study, 55k training images
python topo_svm_mnist.py --predict my_digit.png     # classify your own images
```

MNIST and Fashion-MNIST are downloaded automatically from OpenML. Outputs go to `results.md`, `results.json` and `figures/`.

## Built with

Python · NumPy · SciPy · scikit-learn · scikit-image · Pillow · Matplotlib

## Author

Samrddhi Srinivasan
