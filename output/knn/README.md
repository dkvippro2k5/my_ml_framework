# K-Nearest Neighbors Report

## Model tested

`KNN` (`models/neighbors/knn.py`) for classification and regression, varying k.

## Metrics

```json
{
  "classification": {
    "k=1": {
      "accuracy": 0.62
    },
    "k=5": {
      "accuracy": 0.7
    },
    "k=15": {
      "accuracy": 0.74
    }
  },
  "regression": {
    "k=1": {
      "mse": 5.829271252174326
    },
    "k=5": {
      "mse": 3.758001527768306
    },
    "k=15": {
      "mse": 3.5715679529339783
    }
  }
}
```

## Classification boundaries by k

![boundaries](classification_boundaries.png)

Small k overfits (jagged boundary); large k underfits (smoother, more bias).

## Regression fit by k

![regression](regression_fit_by_k.png)
