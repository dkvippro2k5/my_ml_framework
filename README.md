# my_ml_framework

A **Machine Learning / Deep Learning framework built entirely from scratch**, using
only `numpy` and Python's built-in libraries — no `scikit-learn`, `PyTorch`,
`TensorFlow`, or `Keras`.

This project was built as an **Đồ án 1** at Hanoi University of Science and
Technology (Bách Khoa Hà Nội) with the goal of mastering the Python language
through the lens of implementing real ML/DL algorithms end-to-end: math →
vectorized numpy code → tested, documented, OOP-structured library.

## Design principles

- **Pure numpy.** Every algorithm — gradient descent, k-means, decision
  trees, backpropagation — is implemented from the underlying math, not
  imported from an existing ML library.
- **OOP with inheritance.** Every estimator inherits from `core.base_model.BaseModel`,
  an Abstract Base Class defining the `fit` / `predict` / `evaluate` contract.
  Regularized linear models (`Ridge`, `Lasso`, `ElasticNet`) inherit from
  `LinearRegression`; Deep Learning layers inherit from `deep_learning.layers.Layer`.
- **Vectorized, not looped.** Distance computations, gradients, and layer
  forward/backward passes are written with numpy broadcasting and matrix
  multiplication wherever possible, avoiding Python-level loops over samples.
- **Documented math.** Every non-trivial computation (gradients, losses,
  update rules) has the formula spelled out in a comment directly above the
  code that implements it.

## Project structure

```
my_ml_framework/
├── core/            # BaseModel (ABC) + custom exceptions
├── data/            # preprocessing, splitting, metrics, dataset generators, text extraction
├── models/          # linear, trees, ensemble, neighbors, svm, naive_bayes, anomaly
├── unsupervised/     # clustering (KMeans, DBSCAN, Hierarchical, GMM), dim_reduction (PCA, t-SNE, SVD)
├── deep_learning/    # Layer/Dense/Conv/RNN/LSTM/Attention, losses, optimizers, initializers
├── utils/            # distances.py, math_utils.py
├── examples/         # 7 runnable end-to-end scripts
└── tests/            # unittest suite (40 tests, all passing)
```

## Installation

```bash
pip install -r requirements.txt
# or, to install as an editable package:
pip install -e .
```

Requires Python ≥ 3.9 and `numpy` ≥ 1.24. That's the entire dependency list.

## Quick start

```python
from models.linear import LinearRegression
from data.datasets import make_regression
from data.split import train_test_split

X, y, _ = make_regression(n_samples=200, n_features=3, noise=1.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression(learning_rate=0.05, n_iterations=1000)
model.fit(X_train, y_train)

print(model.evaluate(X_test, y_test))   # {'mse': ..., 'r2': ...}
```

## What's implemented

| Category | Algorithms |
|---|---|
| **Linear models** | Linear Regression (GD), Ridge (L2), Lasso (L1), Elastic Net (L1+L2), Logistic Regression |
| **Trees & Ensembles** | Decision Tree (CART, Gini/variance), Random Forest, AdaBoost (SAMME), Gradient Boosted Trees |
| **Instance-based** | K-Nearest Neighbors (classification & regression) |
| **Probabilistic** | Gaussian Naive Bayes, Multinomial Naive Bayes |
| **Margin-based** | Linear SVM (Pegasos-style sub-gradient descent) |
| **Anomaly detection** | Isolation Forest |
| **Clustering** | K-Means (random / k-means++), DBSCAN, Agglomerative Hierarchical, Gaussian Mixture (EM) |
| **Dimensionality reduction** | PCA, Truncated SVD, simplified t-SNE |
| **Deep Learning** | Dense, Conv2D, MaxPool2D, SimpleRNN, LSTM, Self-Attention, BatchNorm, ReLU/Sigmoid/Tanh/Softmax/LeakyReLU, MSE/BCE/CrossEntropy losses, SGD/Adam/RMSprop optimizers, He/Xavier initializers |

## Running the examples

```bash
python examples/01_linear_ridge_lasso.py       # regularization comparison
python examples/02_kmeans_vs_dbscan.py         # centroid- vs density-based clustering
python examples/03_ensemble_power.py           # single tree vs RF/AdaBoost/GBT
python examples/04_build_custom_nn.py          # Dense+BatchNorm+ReLU MLP with Adam
python examples/05_time_series_lstm.py         # LSTM sequence forecasting
python examples/06_nlp_text_classification.py  # TF-IDF + MultinomialNB
python examples/07_cnn_image_classifier.py     # Conv2D + MaxPool2D CNN
```

## Running the tests

```bash
python -m unittest discover -s tests -v
```

All 40 unit tests pass, covering linear models, trees, ensembles, KNN, SVM,
Naive Bayes, clustering, dimensionality reduction, preprocessing, metrics,
distance/math utilities, and the Deep Learning engine (Dense layer
forward/backward shape checks, plus full training-loss-decreases integration
tests for both a regression MLP and a classification MLP).

## Notes on scope

- `Conv2D`/`MaxPool2D` assume `channels-last` input format `(batch, height, width, channels)`
  and valid-mode (no padding), single-stride convolution.
- `deep_learning/xgboost.py`-equivalent (`models/ensemble/xgboost.py`) is a
  from-scratch, educational re-implementation of the core Gradient Boosting
  algorithm — it does not use or depend on the real `xgboost` package.
- `TSNE` implements the classic (non-Barnes-Hut) O(n²) formulation, suitable
  for small-to-medium datasets used in visualization/demo contexts.

## License

MIT — see [LICENSE](LICENSE).
