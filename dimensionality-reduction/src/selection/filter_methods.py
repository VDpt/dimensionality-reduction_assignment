"""Filter methods: score features with statistics, without training the final model."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import (SelectKBest, VarianceThreshold, chi2,
                                       f_classif, mutual_info_classif)
from sklearn.preprocessing import MinMaxScaler

from src.utils.data import wine


def variance_threshold(X, threshold=0.0):
    """Indices of features whose variance is above the threshold."""
    return VarianceThreshold(threshold).fit(X).get_support(indices=True)


def drop_correlated(X, limit=0.8):
    """Keep a feature only if |correlation| with every kept feature is <= limit."""
    corr = np.abs(np.corrcoef(X, rowvar=False))
    keep = []
    for j in range(X.shape[1]):
        if all(corr[j, k] <= limit for k in keep):
            keep.append(j)
    return keep


def top_k(X, y, score_func, k=5):
    return SelectKBest(score_func, k=k).fit(X, y).get_support(indices=True)


def run():
    print("\n[Filter methods]")
    toy = np.array([[1, 10, 20], [1, 20, 41], [1, 30, 59], [1, 40, 80]])
    print("  Toy data, variance threshold keeps columns:", variance_threshold(toy).tolist())
    print("  Toy data, correlation filter keeps columns:",
          drop_correlated(toy[:, 1:]), "(of the two remaining)")

    X, y, names = wine()
    scorers = {
        "ANOVA F-test": (f_classif, X),
        "Chi-square": (chi2, MinMaxScaler().fit_transform(X)),
        "Mutual information": (lambda a, b: mutual_info_classif(a, b, random_state=0), X),
    }
    table = {m: [names[i] for i in top_k(data, y, f)] for m, (f, data) in scorers.items()}
    print(pd.DataFrame(table).to_string(index=False))


if __name__ == "__main__":
    run()
