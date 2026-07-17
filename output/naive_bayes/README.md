# Naive Bayes Report

## Models tested

GaussianNB on continuous Gaussian-blob features; MultinomialNB on synthetic Poisson count features (`models/naive_bayes/`).

## Metrics

```json
{
  "GaussianNB": {
    "accuracy": 1.0
  },
  "MultinomialNB": {
    "accuracy": 0.64
  }
}
```

## GaussianNB boundary

![gnb](gaussian_nb_boundary.png)

## Accuracy comparison

![acc](accuracy_comparison.png)
