"""Compare classifier accuracy before and after reduction on Wine."""
import pandas as pd
import umap
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif

from src.extraction import umap_reduction  # noqa: F401  (silences UMAP warnings)
from src.utils.data import wine
from src.utils.evaluate import cv_accuracy
from src.utils.plotting import RESULTS


def run():
    print("\n[Comparison: 5-fold accuracy, 5-NN, Wine]")
    X, y, _ = wine()
    methods = {
        "All 13 features": None,
        "Selection: ANOVA top 2": SelectKBest(f_classif, k=2),
        "PCA (2)": PCA(2),
        "LDA (2)": LinearDiscriminantAnalysis(n_components=2),
        "ICA (2)": FastICA(2, whiten="unit-variance", random_state=0, max_iter=2000),
        "UMAP (2)": umap.UMAP(n_components=2, random_state=42, n_jobs=1),
    }
    table = pd.DataFrame(
        [(name, round(cv_accuracy(X, y, r), 3)) for name, r in methods.items()],
        columns=["method", "accuracy"],
    )
    print(table.to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "comparison.csv", index=False)


if __name__ == "__main__":
    run()
