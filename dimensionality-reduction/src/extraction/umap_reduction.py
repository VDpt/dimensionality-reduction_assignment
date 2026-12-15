"""UMAP: non-linear, preserves local and some global structure."""
import warnings

import umap

from src.utils.data import digits
from src.utils.plotting import scatter_2d

warnings.filterwarnings("ignore", category=FutureWarning, module="umap")


def reduce_umap(X, k=2, n_neighbors=15, min_dist=0.1, seed=42):
    model = umap.UMAP(n_components=k, n_neighbors=n_neighbors, min_dist=min_dist,
                      random_state=seed, n_jobs=1)
    return model.fit_transform(X)


def run():
    print("\n[UMAP]")
    X, y = digits()
    Z = reduce_umap(X)
    print(f"  {X.shape[1]} -> {Z.shape[1]} dimensions")
    scatter_2d(Z, y, "UMAP on Digits", "umap.png")


if __name__ == "__main__":
    run()
