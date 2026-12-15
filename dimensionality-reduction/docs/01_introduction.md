# 1. What is Dimensionality Reduction?

Dimensionality reduction is a supervised or unsupervised technique that reduces the number of features (variables) in a dataset while preserving as much important information as possible.

Example: a student record with 50 columns (quiz marks, attendance, study hours, ...) can often be summarised by a few, because many columns say nearly the same thing.

## Why it is needed
- **Curse of dimensionality:** as features increase, data becomes sparse and distances lose meaning.
- **Overfitting:** irrelevant features let a model learn noise.
- **Cost:** fewer features mean less memory and faster training.
- **Redundancy:** correlated features repeat information.
- **Visualisation:** people can only see 2 or 3 dimensions.

## Two families
| Family | What it does | Features still readable? |
|---|---|---|
| Feature **selection** | Keeps a subset of the original features | Yes |
| Feature **extraction** | Builds new features from the originals | Usually not |

## Limitations
Some information is lost, new components can be hard to interpret, non-linear methods can be slow, and results may depend on parameters.

# 2. How does it work?

Formally: given data X with n samples and d features, find Z with k features (k < d) that keeps what matters.

1. **Clean** the data (missing values, duplicates).
2. **Split** into training and test sets, so the reducer never learns from test data.
3. **Scale** features, so large units do not dominate.
4. **Choose a goal:** maximum variance, class separation, neighbourhood preservation, reconstruction or independence.
5. **Fit** the method on the training data and choose k (explained variance, cross-validation).
6. **Transform** the data from d to k features.
7. **Evaluate:** model accuracy, reconstruction error or visual inspection.

## Tiny example
Points (1,1), (2,2), (3,3) have two features but lie on one line. A single new feature along that line, z = (x1 + x2) / √2, gives 1.41, 2.83, 4.24 and loses nothing.
