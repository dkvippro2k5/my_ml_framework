# Neural Network Report

## Model tested

`NeuralNetwork` (`deep_learning/`) — a Dense/ReLU MLP trained with SGD for regression, and a Dense/ReLU/Sigmoid MLP trained with Adam for classification.

## Metrics

```json
{
  "regression": {
    "final_loss": 2.6455469853063187,
    "initial_loss": 34.259808126440774
  },
  "classification": {
    "final_loss": 0.24355577433554323,
    "initial_loss": 0.42846694398181423,
    "accuracy": 0.905
  }
}
```

## Learning curves

![loss](loss_curves.png)

Both curves should trend downward, confirming successful gradient-based training.
