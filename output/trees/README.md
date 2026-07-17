# Decision Tree Report

## Model tested

`DecisionTree` (`models/trees/decision_tree.py`) for both classification and regression.

## Metrics

```json
{
  "classification": {
    "max_depth=1": {
      "accuracy": 0.74
    },
    "max_depth=3": {
      "accuracy": 0.66
    },
    "max_depth=6": {
      "accuracy": 0.6
    }
  },
  "regression": {
    "max_depth=1": {
      "mse": 15.485763487526247
    },
    "max_depth=3": {
      "mse": 8.502935969824954
    },
    "max_depth=6": {
      "mse": 10.23418312507041
    }
  }
}
```

## Classification boundaries by depth

![boundaries](classification_boundaries.png)

Shows overfitting risk growing with `max_depth`.

## Regression fit by depth

![regression](regression_fit_by_depth.png)
