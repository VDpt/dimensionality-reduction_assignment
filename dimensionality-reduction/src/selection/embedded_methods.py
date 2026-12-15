"""Embedded methods: selection happens while the model is being trained."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from src.utils.data import wine_scaled
from src.utils.plotting import plt, save


def l1_selection(X, y, C=0.1):
    """L1 (Lasso) penalty pushes weak coefficients to exactly zero."""
    model = LinearSVC(penalty="l1", dual=False, C=C, max_iter=10000)
    model.fit(X, y)
    return np.where(np.any(model.coef_ != 0, axis=0))[0]


def forest_importance(X, y):
    return RandomForestClassifier(n_estimators=200, random_state=0).fit(X, y).feature_importances_


def run():
    print("\n[Embedded methods]")
    X, y, names = wine_scaled()
    kept = l1_selection(X, y)
    print(f"  L1 keeps {len(kept)}/{len(names)}: {[names[i] for i in kept]}")

    imp = forest_importance(X, y)
    order = np.argsort(imp)
    print("  Random forest top 5:", [names[i] for i in order[::-1][:5]])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([names[i] for i in order], imp[order])
    ax.set(title="Random forest feature importance (Wine)", xlabel="Importance")
    save(fig, "feature_importance.png")


if __name__ == "__main__":
    run()
