"""PCA: unsupervised, linear, keeps the directions of maximum variance."""
import numpy as np
from sklearn.decomposition import PCA

from src.utils.data import wine_scaled
from src.utils.plotting import plt, save, scatter_2d


def pca_from_scratch(X, k=2):
    """Centre -> covariance -> eigen-decomposition -> sort -> project."""
    Xc = X - X.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(Xc, rowvar=False))
    order = np.argsort(values)[::-1]
    return Xc @ vectors[:, order[:k]], values[order] / values.sum()


def run():
    print("\n[PCA]")
    X, y, _ = wine_scaled()
    Z, ratio = pca_from_scratch(X)
    Z_sk = PCA(n_components=2).fit_transform(X)
    print(f"  variance kept by 2 components: {ratio[:2].sum():.1%}")
    print("  from-scratch matches scikit-learn:", np.allclose(np.abs(Z), np.abs(Z_sk)))
    scatter_2d(Z, y, "PCA on Wine", "pca.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(ratio) + 1), np.cumsum(ratio), marker="o")
    ax.axhline(0.95, ls="--", color="grey")
    ax.set(title="Cumulative explained variance", xlabel="Components", ylabel="Variance kept")
    save(fig, "pca_explained_variance.png")


if __name__ == "__main__":
    run()
