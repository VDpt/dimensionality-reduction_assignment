# 4. Feature Extraction Algorithms

Feature extraction creates **new** features from the original ones. Run any demo with `python main.py <name>`.

## A. PCA (Principal Component Analysis)
**What:** unsupervised, linear method that preserves maximum variance.

**How:**
1. Standardise the data.
2. Compute the covariance matrix C = XᵀX / (n − 1) of the centred data.
3. Find eigenvectors and eigenvalues: C v = λv.
4. Sort by eigenvalue and keep the top k eigenvectors (W).
5. Project: Z = X W.

**Limits:** linear only, sensitive to scale, and high variance is not always useful for classification.
**Code:** [`pca.py`](../src/extraction/pca.py)

![PCA](../results/pca.png)
![Explained variance](../results/pca_explained_variance.png)

## B. LDA (Linear Discriminant Analysis)
**What:** supervised, linear method that maximises class separation.

**How:**
1. Compute the mean of each class and of all data.
2. Build the within-class scatter S_W and between-class scatter S_B.
3. Solve the eigen-problem of S_W⁻¹ S_B.
4. Project onto the top eigenvectors.

**Limits:** needs labels, gives at most (classes − 1) components, assumes roughly Gaussian classes with similar covariance.
**Code:** [`lda.py`](../src/extraction/lda.py)

![LDA](../results/lda.png)

## C. t-SNE
**What:** non-linear method that preserves local similarities, mainly for visualisation.

**How:**
1. Turn distances in high dimensions into neighbour probabilities P (Gaussian; `perplexity` sets the neighbourhood size).
2. Place points randomly or by PCA in 2D and compute similarities Q with a Student-t distribution.
3. Move the points by gradient descent to minimise KL(P‖Q).

**Limits:** slow on large data; cluster sizes and gaps between clusters can mislead; scikit-learn's version cannot transform new samples.
**Code:** [`tsne.py`](../src/extraction/tsne.py)

![t-SNE](../results/tsne.png)

## D. UMAP (Uniform Manifold Approximation and Projection)
**What:** non-linear method that preserves local structure and some global structure.

**How:**
1. Build a weighted k-nearest-neighbour graph (`n_neighbors`).
2. Lay out a low-dimensional graph (`min_dist` controls how tightly points pack).
3. Optimise it to minimise the cross-entropy between the two graphs.

**Compared with t-SNE:** usually faster and can transform new data. Results still depend on parameters.
**Code:** [`umap_reduction.py`](../src/extraction/umap_reduction.py)

![UMAP](../results/umap.png)

## E. Autoencoder
**What:** a neural network that learns a compressed representation by reproducing its input.

**How:**
1. The **encoder** maps the input x to a small code z (the bottleneck).
2. The **decoder** rebuilds x̂ from z.
3. Back-propagation minimises the reconstruction error ‖x − x̂‖².
4. After training, z is the reduced feature vector.

Here: 64 → 32 → **8** → 32 → 64, written in NumPy so every step is visible.

**Limits:** needs tuning and enough data; the code is hard to interpret. The demo reports training error, not error on unseen data.
**Code:** [`autoencoder.py`](../src/extraction/autoencoder.py)

![Autoencoder](../results/autoencoder.png)

## F. ICA (Independent Component Analysis)
**What:** separates observed signals into statistically independent components, e.g. separating voices recorded together.

**How:**
1. Model the data as a mixture: X = A S.
2. Centre and **whiten** the data (keeping fewer components here reduces dimensions).
3. Find an un-mixing matrix W that makes the outputs as non-Gaussian as possible (FastICA).
4. Recover S = W X.

**Limits:** order, sign and scale of components are arbitrary; at most one source may be Gaussian.
**Code:** [`ica.py`](../src/extraction/ica.py)

![ICA](../results/ica.png)

## Summary
| Method | Supervised | Linear | Preserves | Typical use |
|---|---|---|---|---|
| PCA | No | Yes | Variance | Compression, preprocessing |
| LDA | Yes | Yes | Class separation | Classification |
| t-SNE | No | No | Local neighbours | Visualisation |
| UMAP | No (optional) | No | Local + some global | Visualisation, preprocessing |
| Autoencoder | No (self-supervised) | No | Reconstruction | Images, complex data |
| ICA | No | Yes | Independence | Signal separation |
