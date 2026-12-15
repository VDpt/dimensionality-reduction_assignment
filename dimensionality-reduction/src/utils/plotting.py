"""Plot helpers. Figures are saved into the results/ folder."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[2] / "results"


def save(fig, name):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  saved results/{name}")


def scatter_2d(Z, y, title, name):
    fig, ax = plt.subplots(figsize=(6, 5))
    points = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=14)
    ax.set(title=title, xlabel="Component 1", ylabel="Component 2")
    ax.legend(*points.legend_elements(), title="Class", fontsize=8)
    save(fig, name)
