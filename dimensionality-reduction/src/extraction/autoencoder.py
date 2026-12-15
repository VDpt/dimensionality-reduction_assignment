"""Autoencoder written in NumPy: input -> encoder -> small code -> decoder -> input."""
import numpy as np

from src.utils.data import digits
from src.utils.plotting import plt, save


class Autoencoder:
    """64 -> hidden(tanh) -> code(linear) -> hidden(tanh) -> 64, trained with Adam."""

    def __init__(self, n_in, hidden=32, code=8, seed=0):
        self.rng = np.random.default_rng(seed)
        sizes = [n_in, hidden, code, hidden, n_in]
        self.W = [self.rng.standard_normal((a, b)) * np.sqrt(1 / a) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def _forward(self, X):
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(np.tanh(z) if i in (0, 2) else z)
        return acts

    def fit(self, X, epochs=150, batch=64, lr=0.005):
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step, losses = 0, []
        for _ in range(epochs):
            order = self.rng.permutation(len(X))
            for start in range(0, len(X), batch):
                xb = X[order[start:start + batch]]
                acts = self._forward(xb)
                delta = 2 * (acts[-1] - xb) / xb.size  # gradient of mean squared error
                gW, gb = [None] * 4, [None] * 4
                for i in range(3, -1, -1):  # back-propagation
                    gW[i], gb[i] = acts[i].T @ delta, delta.sum(axis=0)
                    if i:
                        delta = delta @ self.W[i].T
                        if i - 1 in (0, 2):
                            delta = delta * (1 - acts[i] ** 2)
                step += 1
                for p, g, mi, vi in zip(params, gW + gb, m, v):
                    mi[:] = 0.9 * mi + 0.1 * g
                    vi[:] = 0.999 * vi + 0.001 * g ** 2
                    p -= lr * (mi / (1 - 0.9 ** step)) / (np.sqrt(vi / (1 - 0.999 ** step)) + 1e-8)
            losses.append(np.mean((self.reconstruct(X) - X) ** 2))
        return losses

    def encode(self, X):
        return self._forward(X)[2]

    def reconstruct(self, X):
        return self._forward(X)[-1]


def run():
    print("\n[Autoencoder]")
    X, _ = digits()
    model = Autoencoder(X.shape[1])
    losses = model.fit(X)
    print(f"  64 -> {model.encode(X).shape[1]} features, reconstruction MSE "
          f"{losses[0]:.4f} -> {losses[-1]:.4f}")

    fig, axes = plt.subplots(2, 8, figsize=(10, 3))
    for row, images in zip(axes, (X[:8], model.reconstruct(X[:8]))):
        for ax, img in zip(row, images):
            ax.imshow(img.reshape(8, 8), cmap="gray")
            ax.axis("off")
    fig.suptitle("Top: original (64 values). Bottom: rebuilt from 8 values")
    save(fig, "autoencoder.png")


if __name__ == "__main__":
    run()
