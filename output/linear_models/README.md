# Linear Models Report

## Models tested

LinearRegression, RidgeRegression, LassoRegression, ElasticNetRegression, LogisticRegression (from `models/linear/`), on synthetic data from `data/datasets.py`.

## Metrics

```json
{
  "LinearRegression": {
    "mse": 3.6093725961526815,
    "r2": 0.8488464943090397
  },
  "RidgeRegression": {
    "mse": 3.5243524321972286,
    "r2": 0.8524069734488174
  },
  "LassoRegression": {
    "mse": 3.5537676292292733,
    "r2": 0.8511751221966848
  },
  "ElasticNetRegression": {
    "mse": 3.5043236973630014,
    "r2": 0.8532457379166297
  },
  "LogisticRegression": {
    "accuracy": 0.84,
    "precision": 0.8695652173913043,
    "recall": 0.8,
    "f1": 0.8333333333333333
  }
}
```

## Regression fit & training loss

![fit](regression_fit_and_loss.png)

Left: predicted line vs. test data for each regressor. Right: MSE loss per gradient-descent iteration, confirming convergence.

## Logistic regression boundary

![boundary](logistic_regression_boundary.png)
