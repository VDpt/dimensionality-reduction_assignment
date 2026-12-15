"""Run every demo, or chosen ones:  python main.py  |  python main.py pca lda"""
import sys
from importlib import import_module

DEMOS = {
    "filter": "src.selection.filter_methods",
    "wrapper": "src.selection.wrapper_methods",
    "embedded": "src.selection.embedded_methods",
    "pca": "src.extraction.pca",
    "lda": "src.extraction.lda",
    "tsne": "src.extraction.tsne",
    "umap": "src.extraction.umap_reduction",
    "autoencoder": "src.extraction.autoencoder",
    "ica": "src.extraction.ica",
    "compare": "src.compare",
}


def main(names):
    unknown = [n for n in names if n not in DEMOS]
    if unknown:
        sys.exit(f"Unknown demo {unknown}. Choose from: {', '.join(DEMOS)}")
    for name in names or DEMOS:
        import_module(DEMOS[name]).run()


if __name__ == "__main__":
    main(sys.argv[1:])
