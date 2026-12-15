"""Dataset loaders. All datasets ship with scikit-learn or are generated (no downloads)."""
import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.preprocessing import StandardScaler


def wine():
    """178 wines, 13 chemical features, 3 classes."""
    d = load_wine()
    return d.data, d.target, list(d.feature_names)


def wine_scaled():
    X, y, names = wine()
    return StandardScaler().fit_transform(X), y, names


def digits():
    """1797 handwritten digits, 8x8 pixels = 64 features, scaled to 0..1."""
    d = load_digits()
    return d.data / 16.0, d.target


def mixed_signals(n=2000, seed=0):
    """Three independent source signals and three mixtures of them (for ICA)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 8, n)
    S = np.c_[np.sin(2 * t), np.sign(np.sin(3 * t)), 2 * ((t % 1.3) / 1.3) - 1]
    S = S + 0.05 * rng.standard_normal(S.shape)
    A = np.array([[1.0, 1.0, 1.0], [0.5, 2.0, 1.0], [1.5, 1.0, 2.0]])  # mixing matrix
    return S, S @ A.T
