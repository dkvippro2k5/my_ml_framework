# SVM (SVC) Report

## Model tested

`SVC` (`models/svm/svc.py`), linear SVM trained with sub-gradient descent.

## Metrics

```json
{
  "accuracy": 0.72
}
```

## Boundary & training loss

![svc](svc_boundary_and_loss.png)

Left: learned decision boundary on test data. Right: hinge loss decreasing over training, matching `tests/test_svm.py::test_loss_decreases`.
