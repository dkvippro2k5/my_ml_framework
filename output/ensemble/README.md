# Ensemble Models Report

## Models tested

DecisionTree, RandomForest, AdaBoost, GradientBoostedTrees (`models/ensemble/`), same setup as `examples/03_ensemble_power.py`.

## Metrics

```json
{
  "DecisionTree (depth=3)": {
    "accuracy": 0.85
  },
  "RandomForest (10 trees)": {
    "accuracy": 0.83
  },
  "AdaBoost (30 stumps)": {
    "accuracy": 0.9
  },
  "GradientBoostedTrees (30 rounds)": {
    "accuracy": 0.87
  }
}
```

## Accuracy comparison

![accuracy](accuracy_comparison.png)

Illustrates the accuracy gain of ensembling over a single weak learner.

## Gradient boosting convergence

![loss](gbt_loss_curve.png)
