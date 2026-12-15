"""t-SNE: unsupervised, non-linear, preserves local neighbours (visualisation)."""
from sklearn.manifold import TSNE

from src.utils.data import digits
from src.utils.plotting import scatter_2d


def reduce_tsne(X, k=2, perplexity=30, seed=42):
    model = TSNE(n_components=k, perplexity=perplexity, init="pca", random_state=seed)
    return model.fit_transform(X), model.kl_divergence_


def run():
    print("\n[t-SNE]")
    X, y = digits()
    Z, kl = reduce_tsne(X)
    print(f"  64 -> 2 dimensions, final KL divergence: {kl:.3f}")
    scatter_2d(Z, y, "t-SNE on Digits", "tsne.png")


if __name__ == "__main__":
    run()
