"""LDA: supervised, linear, maximises separation between classes."""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.utils.data import wine_scaled
from src.utils.plotting import scatter_2d


def reduce_lda(X, y, k=2):
    model = LinearDiscriminantAnalysis(n_components=k)
    return model.fit_transform(X, y), model.explained_variance_ratio_


def run():
    print("\n[LDA]")
    X, y, _ = wine_scaled()
    Z, ratio = reduce_lda(X, y)  # at most (number of classes - 1) = 2 components
    print("  between-class variance per discriminant:", ratio.round(3).tolist())
    scatter_2d(Z, y, "LDA on Wine", "lda.png")


if __name__ == "__main__":
    run()
