"""Fair comparison: every reducer is fitted on training folds only (no data leakage)."""
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cv_accuracy(X, y, reducer=None):
    """Mean 5-fold accuracy of 5-NN after scaling and optional reduction."""
    steps = [StandardScaler()] + ([reducer] if reducer is not None else []) + [KNeighborsClassifier(5)]
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    return cross_val_score(make_pipeline(*steps), X, y, cv=cv).mean()
