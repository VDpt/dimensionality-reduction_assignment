"""ICA: separates mixed signals into statistically independent sources."""
import numpy as np
from sklearn.decomposition import FastICA

from src.utils.data import mixed_signals
from src.utils.plotting import plt, save


def separate(X, k=3, seed=0):
    return FastICA(n_components=k, whiten="unit-variance", random_state=seed).fit_transform(X)


def match_quality(S, S_hat):
    """Best |correlation| of each true source (ICA ignores order, sign and scale)."""
    k = S.shape[1]
    return np.abs(np.corrcoef(S.T, S_hat.T))[:k, k:].max(axis=1)


def run():
    print("\n[ICA]")
    S, X = mixed_signals()
    S_hat = separate(X)
    print("  correlation with true sources:", match_quality(S, S_hat).round(3).tolist())
    print("  2 components from 3 signals gives shape:", separate(X, k=2).shape)

    fig, axes = plt.subplots(3, 1, figsize=(8, 6))
    for ax, data, title in zip(axes, (S, X, S_hat), ("True sources", "Mixed (observed)", "Recovered by ICA")):
        ax.plot(data[:600], lw=0.8)
        ax.set_title(title)
    save(fig, "ica.png")


if __name__ == "__main__":
    run()
