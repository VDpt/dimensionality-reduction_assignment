import numpy as np

from src.extraction.autoencoder import Autoencoder
from src.extraction.ica import match_quality, separate
from src.extraction.lda import reduce_lda
from src.extraction.pca import pca_from_scratch
from src.selection.filter_methods import drop_correlated, variance_threshold
from src.utils.data import digits, mixed_signals, wine_scaled


def test_filters():
    X = np.array([[1, 1, 2], [1, 2, 4], [1, 3, 6]])
    assert variance_threshold(X).tolist() == [1, 2]
    assert drop_correlated(X[:, 1:]) == [0]


def test_pca_and_lda_shapes():
    X, y, _ = wine_scaled()
    assert pca_from_scratch(X)[0].shape == (178, 2)
    assert reduce_lda(X, y)[0].shape == (178, 2)


def test_ica_recovers_sources():
    S, X = mixed_signals()
    assert match_quality(S, separate(X)).min() > 0.9


def test_autoencoder_learns():
    X, _ = digits()
    losses = Autoencoder(64).fit(X, epochs=10)
    assert losses[-1] < losses[0]
