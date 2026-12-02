"""
topo_svm_mnist.py
TOPO-SVM: topology-aware, deskewed, conformal SVM for handwritten digit recognition.
Extension of the PCA / kPCA / SVM / spectral-clustering MNIST project.
Author: Samrddhi Srinivasan

Usage
  python topo_svm_mnist.py --ood                  # full study (55k train), ~45-90 min CPU
  python topo_svm_mnist.py --n_train 10000        # quick run, ~10 min
  python topo_svm_mnist.py --predict a.png b.png  # also classify your own images

Outputs: results.md (every report table), results.json, figures/*.png
Requires: numpy scipy scikit-learn>=1.2 scikit-image pillow matplotlib
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.special import log_softmax, softmax
from skimage.feature import hog
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize
from sklearn import metrics
from sklearn.cluster import SpectralClustering
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import SpectralEmbedding
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
RNG = np.random.default_rng(SEED)
N8 = np.ones((3, 3), dtype=int)
FIG = "figures"
REPORT, RESULTS = [], {}


def pct(v):
    return f"{100 * v:.2f}"


def md_table(key, title, header, rows):
    lines = [f"\n### {title}\n", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    text = "\n".join(lines)
    print(text)
    REPORT.append(text)
    RESULTS[key] = {"header": header, "rows": [[str(v) for v in r] for r in rows]}


# ----------------------------------------------------------------- data
def load_mnist():
    X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True, parser="auto")
    X = X.astype(np.float32) / 255.0
    y = y.astype(np.int64)
    return X[:60000], y[:60000], X[60000:], y[60000:]          # official split


# ----------------------------------------------------------------- M1: deskew
def deskew(img):
    """Moment-based shear correction; also moves the centre of mass to (14, 14)."""
    tot = img.sum()
    if tot < 1e-6:
        return img
    r, c = np.mgrid[:28, :28]
    mr, mc = (r * img).sum() / tot, (c * img).sum() / tot
    var_r = (((r - mr) ** 2) * img).sum() / tot
    cov = (((r - mr) * (c - mc)) * img).sum() / tot
    alpha = cov / max(var_r, 1e-6)
    A = np.array([[1.0, 0.0], [alpha, 1.0]])
    offset = np.array([mr, mc]) - A @ np.array([14.0, 14.0])
    out = ndimage.affine_transform(img, A, offset=offset, order=1, mode="constant")
    return np.clip(out, 0, 1)


# ----------------------------------------------------------------- M2: topology + HOG
def topo_features(img):
    """28 interpretable structural descriptors of a 28x28 digit (ink = 1)."""
    b = img > 0.35
    f = np.zeros(28, dtype=np.float32)
    ink = b.sum()
    if ink == 0:
        return f
    # holes = 4-connected background regions not touching the border
    bg, nbg = ndimage.label(~b)
    border = np.unique(np.r_[bg[0], bg[-1], bg[:, 0], bg[:, -1]])
    sizes = np.bincount(bg.ravel(), minlength=nbg + 1)
    holes = [l for l in range(1, nbg + 1) if l not in border and sizes[l] >= 2]
    f[0] = min(len(holes), 2)
    if holes:
        f[1] = np.isin(bg, holes).sum() / ink
        big = max(holes, key=lambda l: sizes[l])
        cy, cx = ndimage.center_of_mass(bg == big)
        f[2], f[3] = cy / 27.0, cx / 27.0
    else:
        f[2] = f[3] = -1.0
    _, f[4] = ndimage.label(b, structure=N8)                    # ink components
    sk = skeletonize(b)
    nb = ndimage.convolve(sk.astype(int), N8, mode="constant") - sk
    ends, junc = sk & (nb == 1), sk & (nb >= 3)
    er, ec = np.nonzero(ends)
    f[5], f[6] = len(er), junc.sum()
    rows, cols = np.nonzero(b)
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    rmid, cmid = (r0 + r1) / 2, (c0 + c1) / 2
    f[7], f[8] = (er < rmid).sum(), (er >= rmid).sum()
    f[9], f[10] = (ec < cmid).sum(), (ec >= cmid).sum()
    f[11] = (c1 - c0 + 1) / (r1 - r0 + 1)
    f[12] = ink / ((r1 - r0 + 1) * (c1 - c0 + 1))
    f[13] = sk.sum() / ink
    s = img.sum()
    f[14:21] = img.sum(1).reshape(7, 4).sum(1) / s              # row profile
    f[21:28] = img.sum(0).reshape(7, 4).sum(1) / s              # column profile
    return f


def hog_features(img):
    return hog(img, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True)        # 324 dims


def extract(X):
    """Deskew each image, then compute HOG and topology. Returns (D, H, T)."""
    n = len(X)
    D = np.empty((n, 784), np.float32)
    H = np.empty((n, 324), np.float32)
    T = np.empty((n, 28), np.float32)
    for i in range(n):
        d = deskew(X[i].reshape(28, 28))
        D[i], H[i], T[i] = d.ravel(), hog_features(d), topo_features(d)
    return D, H, T


class Fusion:
    """Block-balanced fusion: each block scaled to unit total variance, then weighted."""

    def __init__(self, n_pix=60, n_hog=60, use_hog=True, use_topo=True, w_hog=1.0, w_topo=0.5):
        self.n_pix, self.n_hog = n_pix, n_hog
        self.use_hog, self.use_topo = use_hog, use_topo
        self.w_hog, self.w_topo = w_hog, w_topo

    def fit(self, D, H, T):
        self.pca_pix = PCA(self.n_pix, svd_solver="randomized", random_state=SEED).fit(D)
        self.s_pix = np.sqrt(self.pca_pix.explained_variance_.sum())
        if self.use_hog:
            self.pca_hog = PCA(self.n_hog, svd_solver="randomized", random_state=SEED).fit(H)
            self.s_hog = np.sqrt(self.pca_hog.explained_variance_.sum())
        if self.use_topo:
            self.sc_topo = StandardScaler().fit(T)
        return self

    def transform(self, D, H, T):
        blocks = [self.pca_pix.transform(D) / self.s_pix]
        if self.use_hog:
            blocks.append(self.w_hog * self.pca_hog.transform(H) / self.s_hog)
        if self.use_topo:
            blocks.append(self.w_topo * self.sc_topo.transform(T) / np.sqrt(T.shape[1]))
        return np.hstack(blocks).astype(np.float32)


class TopoSVM:
    """RBF SVM on fused features; gamma = g0 / total variance (g0=0.5 mirrors baseline)."""

    def __init__(self, g0=0.5, C=5.0, **fusion_kw):
        self.fusion, self.g0, self.C = Fusion(**fusion_kw), g0, C

    def fit(self, feats, y):
        F = self.fusion.fit(*feats).transform(*feats)
        self.svm = SVC(kernel="rbf", gamma=self.g0 / F.var(axis=0).sum(), C=self.C).fit(F, y)
        return self

    def decision(self, feats):
        return self.svm.decision_function(self.fusion.transform(*feats))

    def predict(self, feats):
        return self.svm.predict(self.fusion.transform(*feats))


class BaselineSVM:
    """The original model: PCA(90) on raw pixels + RBF SVM (gamma=0.01, C=3)."""

    def fit(self, X, y):
        self.pca = PCA(90, svd_solver="randomized", random_state=SEED).fit(X)
        self.svm = SVC(kernel="rbf", gamma=0.01, C=3).fit(self.pca.transform(X), y)
        return self

    def predict(self, X):
        return self.svm.predict(self.pca.transform(X))


# ----------------------------------------------------------------- M3: conformal
def fit_temperature(Z, y):
    nll = lambda t: -log_softmax(Z / t, axis=1)[np.arange(len(y)), y].mean()
    return minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x


def conformal_quantile(P, y, alpha):
    s = 1.0 - P[np.arange(len(y)), y]
    n = len(s)
    return np.quantile(s, min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0), method="higher")


# ----------------------------------------------------------------- M4: wild inputs
def to_wild(x, rng):
    """Simulate a photographed digit: dark ink on white, rescaled, off-centre, noisy."""
    img = (255 * (1 - x.reshape(28, 28))).astype(np.uint8)
    size = int(28 * rng.uniform(1.5, 4.0))
    im = Image.fromarray(img).resize((size, size), Image.BILINEAR)
    W = 160
    canvas = Image.new("L", (W, W), 255)
    ox, oy = rng.integers(0, W - size + 1, size=2)
    canvas.paste(im, (int(ox), int(oy)))
    a = np.asarray(canvas, np.float32) / 255.0
    return np.clip(a + rng.normal(0, 0.03, a.shape), 0, 1)


def naive_preprocess(a):
    """Equivalent of the original load_custom_image (resize only, no inversion)."""
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((28, 28), Image.LANCZOS)
    return np.asarray(im, np.float32).ravel() / 255.0


def mnist_faithful(a):
    """Reproduce MNIST's own normalisation for an arbitrary grayscale image in [0, 1]."""
    a = np.asarray(a, np.float32)
    border = np.r_[a[0], a[-1], a[:, 0], a[:, -1]]
    if np.median(border) > 0.5:
        a = 1.0 - a                                              # ink bright, bg dark
    a = ndimage.median_filter(a, size=3)
    if a.max() - a.min() < 1e-3:
        return np.zeros(784, np.float32)
    t = threshold_otsu(a)
    mask = a > t
    lab, n = ndimage.label(mask, structure=N8)
    if n == 0:
        return np.zeros(784, np.float32)
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.nonzero(sizes >= 0.05 * sizes.max())[0])
    bgl = np.median(a[~mask]) if (~mask).any() else 0.0
    a = np.clip((a - bgl) / (a[mask].max() - bgl + 1e-6), 0, 1)
    a = a * ndimage.binary_dilation(keep, iterations=2)
    rows, cols = np.nonzero(keep)
    crop = a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = crop.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = np.asarray(Image.fromarray((crop * 255).astype(np.uint8))
                       .resize((nw, nh), Image.LANCZOS), np.float32) / 255.0
    out = np.zeros((28, 28), np.float32)
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    cy, cx = ndimage.center_of_mass(out)
    out = ndimage.shift(out, (14 - cy, 14 - cx), order=1, mode="constant")
    return np.clip(out, 0, 1).ravel()


# ----------------------------------------------------------------- M5: robustness
def perturb(X, kind, p):
    out = np.empty_like(X)
    for i, x in enumerate(X):
        im = x.reshape(28, 28)
        if kind == "rotate":
            im = ndimage.rotate(im, p, reshape=False, order=1)
        elif kind == "shift":
            im = ndimage.shift(im, (p, p), order=0)
        elif kind == "noise":
            im = im + RNG.normal(0, p, im.shape)
        elif kind == "thick":
            im = ndimage.grey_dilation(im, size=(p, p))
        elif kind == "thin":
            im = ndimage.grey_erosion(im, size=(p, p))
        out[i] = np.clip(im, 0, 1).ravel()
    return out


# ----------------------------------------------------------------- clustering
def cluster_acc(y, c):
    M = metrics.confusion_matrix(y, c)
    r, k = linear_sum_assignment(-M)
    return M[r, k].sum() / M.sum()


def run_clustering(X, y):
    feats = extract(X)
    spaces = {
        "Baseline: kPCA-RBF(90) on raw pixels":
            KernelPCA(n_components=90, kernel="rbf", random_state=SEED).fit_transform(X),
        "Proposed: deskew + HOG + topology fusion": Fusion().fit(*feats).transform(*feats),
    }
    rows, embeds = [], {}
    for name, Z in spaces.items():
        c = SpectralClustering(n_clusters=10, affinity="nearest_neighbors", n_neighbors=10,
                               assign_labels="cluster_qr", random_state=SEED).fit_predict(Z)
        rows.append([name, pct(cluster_acc(y, c)),
                     f"{metrics.normalized_mutual_info_score(y, c):.3f}",
                     f"{metrics.adjusted_rand_score(y, c):.3f}",
                     f"{metrics.completeness_score(y, c):.3f}",
                     f"{metrics.homogeneity_score(y, c):.3f}"])
        E = SpectralEmbedding(n_components=2, affinity="nearest_neighbors", n_neighbors=10,
                              random_state=SEED).fit_transform(Z)
        embeds[name] = (E, c)
    return rows, embeds


# ----------------------------------------------------------------- figures
def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)


def fig_topology(D, y):
    fig, axes = plt.subplots(1, 5, figsize=(13, 3))
    for ax, d in zip(axes, [0, 4, 6, 8, 9]):
        img = D[np.nonzero(y == d)[0][0]].reshape(28, 28)
        b = img > 0.35
        sk = skeletonize(b)
        nb = ndimage.convolve(sk.astype(int), N8, mode="constant") - sk
        bg, _ = ndimage.label(~b)
        holes = ~np.isin(bg, np.unique(np.r_[bg[0], bg[-1], bg[:, 0], bg[:, -1]])) & ~b
        ax.imshow(img, cmap="gray_r")
        ax.imshow(np.ma.masked_where(~holes, holes.astype(float)), cmap="summer", alpha=0.6)
        for m, col in [(sk & (nb == 1), "red"), (sk & (nb >= 3), "blue")]:
            r, c = np.nonzero(m)
            ax.scatter(c, r, s=18, c=col)
        f = topo_features(img)
        ax.set_title(f"{d}: holes={int(f[0])}, ends={int(f[5])}, junc={int(f[6])}", fontsize=9)
        ax.axis("off")
    save(fig, "topology_features.png")


def fig_clusters(embeds):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (name, (E, c)) in zip(axes, embeds.items()):
        ax.scatter(E[:, 0], E[:, 1], c=c, cmap="tab10", s=4, alpha=0.6)
        ax.set_title(name, fontsize=10)
    save(fig, "clusters.png")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=55000)
    ap.add_argument("--ood", action="store_true", help="Fashion-MNIST OOD test")
    ap.add_argument("--predict", nargs="*", default=[], help="your own digit images")
    args = ap.parse_args()
    assert args.n_train <= 55000, "the last 5,000 training images are reserved for calibration"
    os.makedirs(FIG, exist_ok=True)

    print("Loading MNIST ...")
    Xall, yall, Xte, yte = load_mnist()
    perm = RNG.permutation(60000)
    tr, cal = perm[:args.n_train], perm[55000:]
    Xtr, ytr, Xcal, ycal = Xall[tr], yall[tr], Xall[cal], yall[cal]

    t = time.time()
    Ftr, Fcal, Fte = extract(Xtr), extract(Xcal), extract(Xte)
    print(f"M1+M2 feature extraction: {time.time() - t:.0f}s")
    fig_topology(Fte[0], yte)

    # ---- Exp 1: ablation
    variants = [
        ("A0 Baseline: PCA(90) + SVM (original)", None),
        ("A1 + Deskew (M1)", dict(n_pix=90, use_hog=False, use_topo=False)),
        ("A2 + Deskew + Topology", dict(use_hog=False)),
        ("A3 + Deskew + HOG", dict(use_topo=False)),
        ("A4 TOPO-SVM (Deskew + HOG + Topology)", dict()),
    ]
    rows, preds = [], {}
    for name, kw in variants:
        print("Training", name)
        t = time.time()
        if kw is None:
            base = BaselineSVM().fit(Xtr, ytr)
            fit_s = time.time() - t
            t = time.time()
            p = base.predict(Xte)
        else:
            model = TopoSVM(**kw).fit(Ftr, ytr)
            fit_s = time.time() - t
            t = time.time()
            p = model.predict(Fte)
        ms = 1000 * (time.time() - t) / len(Xte)
        preds[name] = p
        acc = metrics.accuracy_score(yte, p)
        rows.append([name, pct(acc), pct(1 - acc),
                     f"{metrics.f1_score(yte, p, average='macro'):.4f}", f"{fit_s:.0f}", f"{ms:.2f}"])
    md_table("ablation", "7.1 Ablation (official test set)",
             ["Model", "Accuracy (%)", "Error (%)", "Macro-F1", "Fit (s)", "Predict (ms/img)"], rows)
    p_base, p_topo = preds[variants[0][0]], preds[variants[-1][0]]   # model = A4 TOPO-SVM

    # ---- Exp 2: confusion pairs
    Mb = metrics.confusion_matrix(yte, p_base)
    Mt = metrics.confusion_matrix(yte, p_topo)
    np.fill_diagonal(Mb, 0)
    np.fill_diagonal(Mt, 0)
    top = np.argsort(-Mb.ravel())[:6]
    rows = []
    for i, j in zip(*np.unravel_index(top, Mb.shape)):
        red = 100 * (Mb[i, j] - Mt[i, j]) / max(Mb[i, j], 1)
        rows.append([f"{i} -> {j}", Mb[i, j], Mt[i, j], f"{red:.0f}%"])
    md_table("pairs", "7.2 Targeted confusion pairs",
             ["Confusion (true -> predicted)", "Baseline errors", "TOPO-SVM errors", "Reduction"], rows)
    fig, ax = plt.subplots(figsize=(6, 5))
    metrics.ConfusionMatrixDisplay.from_predictions(yte, p_topo, ax=ax, colorbar=False)
    ax.set_title("TOPO-SVM confusion matrix")
    save(fig, "confusion_topo_svm.png")

    # ---- Exp 3: conformal prediction
    Zcal, Zte = model.decision(Fcal), model.decision(Fte)
    T = fit_temperature(Zcal[:2000], ycal[:2000])
    Pq, yq = softmax(Zcal[2000:] / T, axis=1), ycal[2000:]
    Pte = softmax(Zte / T, axis=1)
    alphas, covs, sizes, rows = [0.01, 0.02, 0.05, 0.10], [], [], []
    for a in alphas:
        S = Pte >= 1 - conformal_quantile(Pq, yq, a)
        k = S.sum(1)
        cov = S[np.arange(len(yte)), yte].mean()
        single = k == 1
        sacc = (Pte[single].argmax(1) == yte[single]).mean() if single.any() else float("nan")
        covs.append(cov)
        sizes.append(k.mean())
        rows.append([a, f"{100 * (1 - a):.0f}%", pct(cov), f"{k.mean():.3f}",
                     pct(single.mean()), pct((k == 0).mean()), pct(sacc)])
    md_table("conformal", f"7.3 Conformal prediction (T = {T:.3f})",
             ["alpha", "Target", "Coverage (%)", "Avg set size", "Singletons (%)",
              "Abstain (%)", "Singleton acc (%)"], rows)
    q05 = conformal_quantile(Pq, yq, 0.05)
    S05 = Pte >= 1 - q05
    pc = [S05[yte == c, c].mean() for c in range(10)]
    msg = f"Min per-class coverage at alpha=0.05: {pct(min(pc))}% (class {int(np.argmin(pc))})"
    print(msg)
    REPORT.append("\n" + msg)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot([1 - a for a in alphas], covs, "o-", label="empirical")
    ax[0].plot([0.88, 1], [0.88, 1], "k--", label="target")
    ax[0].set_xlabel("target coverage")
    ax[0].set_ylabel("empirical coverage")
    ax[0].legend()
    ax[1].plot(alphas, sizes, "s-")
    ax[1].set_xlabel("alpha")
    ax[1].set_ylabel("average set size")
    save(fig, "conformal.png")

    # ---- Exp 4: OOD (Fashion-MNIST)
    if args.ood:
        Xf, _ = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True, parser="auto")
        Xf = Xf[:2000].astype(np.float32) / 255.0
        Pf = softmax(model.decision(extract(Xf)) / T, axis=1)
        flag_in = ((Pte >= 1 - q05).sum(1) != 1).mean()
        flag_out = ((Pf >= 1 - q05).sum(1) != 1).mean()
        auroc = metrics.roc_auc_score(np.r_[np.zeros(len(Pte)), np.ones(len(Pf))],
                                      np.r_[1 - Pte.max(1), 1 - Pf.max(1)])
        md_table("ood", "7.4 OOD rejection (alpha = 0.05)", ["Input set", "Flagged"],
                 [["MNIST test (false alarm)", pct(flag_in) + "%"],
                  ["Fashion-MNIST (detection)", pct(flag_out) + "%"],
                  ["AUROC (max-probability score)", f"{auroc:.4f}"]])

    # ---- Exp 5: Wild-MNIST
    idx = RNG.choice(len(Xte), 2000, replace=False)
    wild = [to_wild(x, RNG) for x in Xte[idx]]
    Xn = np.array([naive_preprocess(a) for a in wild])
    Xm = np.array([mnist_faithful(a) for a in wild])
    rows = []
    for name, Xp in [("Naive (original load_custom_image)", Xn), ("MNIST-faithful (M4, proposed)", Xm)]:
        rows.append([name, pct((base.predict(Xp) == yte[idx]).mean()),
                     pct((model.predict(extract(Xp)) == yte[idx]).mean())])
    md_table("wild", "7.5 Wild-MNIST (2,000 digits)",
             ["Preprocessing", "Baseline acc (%)", "TOPO-SVM acc (%)"], rows)
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for j in range(4):
        for i, (im, ttl) in enumerate([(wild[j], "wild"), (Xn[j].reshape(28, 28), "naive"),
                                       (Xm[j].reshape(28, 28), "faithful")]):
            axes[i, j].imshow(im, cmap="gray")
            axes[i, j].set_title(ttl, fontsize=8)
            axes[i, j].axis("off")
    save(fig, "wild_mnist.png")

    # ---- Exp 6: robustness
    ridx = RNG.choice(len(Xte), 2000, replace=False)
    Xr, yr = Xte[ridx], yte[ridx]
    tests = [("Clean", "none", 0), ("Rotate +15", "rotate", 15), ("Rotate -15", "rotate", -15),
             ("Rotate +30", "rotate", 30), ("Shift 3 px", "shift", 3), ("Noise 0.2", "noise", 0.2),
             ("Noise 0.4", "noise", 0.4), ("Thicker strokes", "thick", 2), ("Thinner strokes", "thin", 2)]
    rows, bl, tl = [], [], []
    for name, kind, p in tests:
        Xp = perturb(Xr, kind, p)
        ab = (base.predict(Xp) == yr).mean()
        at = (model.predict(extract(Xp)) == yr).mean()
        bl.append(100 * ab)
        tl.append(100 * at)
        rows.append([name, pct(ab), pct(at), f"{100 * (at - ab):+.2f}"])
    md_table("robust", "7.6 Robustness (2,000 test digits)",
             ["Perturbation", "Baseline (%)", "TOPO-SVM (%)", "Gain (pp)"], rows)
    fig, ax = plt.subplots(figsize=(10, 4))
    xs = np.arange(len(tests))
    ax.bar(xs - 0.2, bl, 0.4, label="Baseline")
    ax.bar(xs + 0.2, tl, 0.4, label="TOPO-SVM")
    ax.set_xticks(xs)
    ax.set_xticklabels([t[0] for t in tests], rotation=30, ha="right")
    ax.set_ylabel("accuracy (%)")
    ax.legend()
    save(fig, "robustness.png")

    # ---- Exp 7: clustering (5,000 samples, as in the README)
    cidx = RNG.choice(len(Xtr), 5000, replace=False)
    rows, embeds = run_clustering(Xtr[cidx], ytr[cidx])
    md_table("cluster", "7.7 Spectral clustering (5,000 samples)",
             ["Representation", "ACC (%)", "NMI", "ARI", "Completeness", "Homogeneity"], rows)
    fig_clusters(embeds)

    # ---- your own images
    for path in args.predict:
        a = np.asarray(Image.open(path).convert("L"), np.float32) / 255.0
        x = mnist_faithful(a)[None]
        P = softmax(model.decision(extract(x)) / T, axis=1)[0]
        S = np.nonzero(P >= 1 - q05)[0]
        verdict = (f"digit {S[0]}" if len(S) == 1 else
                   "abstain: not a recognisable digit" if len(S) == 0 else
                   f"ambiguous: one of {S.tolist()}")
        print(f"{path}: {verdict} (p_max = {P.max():.3f})")
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(x.reshape(28, 28), cmap="gray_r")
        ax.set_title(verdict, fontsize=9)
        ax.axis("off")
        save(fig, f"custom_{os.path.splitext(os.path.basename(path))[0]}.png")

    with open("results.md", "w") as fh:
        fh.write("\n".join(REPORT))
    with open("results.json", "w") as fh:
        json.dump(RESULTS, fh, indent=2)
    print("\nDone. Tables -> results.md, figures -> figures/")


if __name__ == "__main__":
    main()
