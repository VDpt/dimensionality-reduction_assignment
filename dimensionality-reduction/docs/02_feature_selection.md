# 3. Feature Selection Techniques

Feature selection keeps the most useful **original** features.

## A. Filter methods
Score each feature with a statistic, independently of the final model. Fast, but may miss features that only help together.

| Method | Idea |
|---|---|
| Variance threshold | Drop features that barely change |
| Correlation filter | Drop one of two highly correlated features |
| Chi-square | Dependence between non-negative (count/category) features and the class |
| ANOVA F-test | Do class means differ for this feature? |
| Mutual information | How much knowing the feature reduces uncertainty about the class (also non-linear) |

**Worked example**

| Student | School code | Study hours | Study minutes |
|---|---|---|---|
| 1 | 1 | 2 | 120 |
| 2 | 1 | 4 | 240 |
| 3 | 1 | 6 | 360 |

School code has variance 0, so remove it. Hours and minutes have correlation 1.0, so keep only one. Three features become one with no information lost.

Code: [`filter_methods.py`](../src/selection/filter_methods.py)

## B. Wrapper methods
Train a model on different subsets and keep the best. Usually more accurate for that model, but expensive and able to overfit.

- **Forward selection:** start with none; repeatedly add the feature that improves the score most.
- **Backward elimination:** start with all; repeatedly remove the least useful one.
- **Recursive Feature Elimination (RFE):** fit, rank by coefficient or importance, drop the weakest, repeat.

**Example** (illustrative scores) with features {hours, attendance, shoe size}: forward selection picks hours (70%), then adds attendance (82%). Adding shoe size gives 81%, so it is left out.

Code: [`wrapper_methods.py`](../src/selection/wrapper_methods.py)

## C. Embedded methods
Selection happens during training.

- **Lasso / L1 regularisation:** adds λ·Σ|w| to the loss, which makes weak weights exactly zero.
- **Tree importance:** features that reduce impurity more in a random forest score higher.

**Example:** for price = 50·area + 8·rooms + 0·(house ID), L1 sets the ID weight to zero, so it is removed.

Code: [`embedded_methods.py`](../src/selection/embedded_methods.py)

## Comparison
| | Filter | Wrapper | Embedded |
|---|---|---|---|
| Uses a model | No | Yes, repeatedly | Yes, once per fit |
| Speed | Fast | Slow | Medium |
| Sees feature interactions | Mostly no | Yes | Partly |
