# Dimensionality Reduction

Individual assignment: Fundamentals of Machine Learning, Chapter 4 (Unsupervised Learning)
Wollo University, Kombolcha Institute of Technology, Software Engineering Department

**Name:** _your name_  **ID:** _your ID_

## Assignment answers
| Question | Answer |
|---|---|
| 1. What is dimensionality reduction? | [Introduction](docs/01_introduction.md) |
| 2. How does it work? | [Introduction, section 2](docs/01_introduction.md#2-how-does-it-work) |
| 3. Feature selection techniques with examples | [Feature selection](docs/02_feature_selection.md) |
| 4. Feature extraction: PCA, LDA, t-SNE, UMAP, Autoencoder, ICA | [Feature extraction](docs/03_feature_extraction.md) |

## Project structure
```
├── main.py              # runs the demos
├── docs/                # written answers
├── src/
│   ├── selection/       # filter, wrapper, embedded
│   ├── extraction/      # pca, lda, tsne, umap, autoencoder, ica
│   ├── utils/           # data, plotting, evaluation
│   └── compare.py       # accuracy comparison
├── results/             # generated figures and table
└── tests/
```

## Run it (Python 3.10+)
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                 # all demos
python main.py pca lda         # selected demos
python -m pytest               # tests
```
Demos: `filter wrapper embedded pca lda tsne umap autoencoder ica compare`

## Results (Wine dataset, 5-fold cross-validation, 5-nearest neighbours)
| Method | Features | Accuracy |
|---|---|---|
| All features | 13 | 0.972 |
| ANOVA selection | 2 | 0.831 |
| PCA | 2 | 0.967 |
| LDA | 2 | 0.989 |
| ICA | 2 | 0.972 |
| UMAP | 2 | 0.966 |

LDA scores highest here, helped by its use of class labels. The dataset is small, so small differences are not conclusive. Reducers are fitted on training folds only. t-SNE is left out because it cannot transform unseen data. Exact numbers may vary slightly between library versions.
