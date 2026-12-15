"""Wrapper methods: train a model repeatedly on different feature subsets."""
from sklearn.feature_selection import RFE, SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression

from src.utils.data import wine_scaled


def sequential(X, y, direction, k=5):
    """direction='forward' adds features one by one; 'backward' removes them."""
    model = LogisticRegression(max_iter=5000)
    sfs = SequentialFeatureSelector(model, n_features_to_select=k, direction=direction, cv=5)
    return sfs.fit(X, y).get_support(indices=True)


def recursive_elimination(X, y, k=5):
    return RFE(LogisticRegression(max_iter=5000), n_features_to_select=k).fit(X, y).get_support(indices=True)


def run():
    print("\n[Wrapper methods]")
    X, y, names = wine_scaled()
    results = {
        "Forward selection": sequential(X, y, "forward"),
        "Backward elimination": sequential(X, y, "backward"),
        "RFE": recursive_elimination(X, y),
    }
    for method, idx in results.items():
        print(f"  {method}: {[names[i] for i in idx]}")


if __name__ == "__main__":
    run()
