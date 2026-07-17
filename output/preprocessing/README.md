# Preprocessing Report

## Utilities tested

StandardScaler, MinMaxScaler, handle_missing_values, LabelEncoder (`data/preprocessing.py`).

## Metrics

```json
{
  "original": {
    "mean": [
      5.066131930582784,
      -2.032417086880837
    ],
    "std": [
      2.95874063195777,
      0.9139040236873234
    ]
  },
  "standard_scaled": {
    "mean": [
      1.0269562977782698e-16,
      -6.217248937900876e-16
    ],
    "std": [
      1.0,
      1.0
    ]
  },
  "minmax_scaled": {
    "min": [
      0.0,
      0.0
    ],
    "max": [
      1.0,
      1.0
    ]
  },
  "missing_values": {
    "n_missing": 70,
    "mean_before_fill": [
      4.958553728718804,
      -2.028655130842425
    ],
    "mean_after_fill": [
      4.958553728718804,
      -2.028655130842424
    ]
  },
  "label_encoder": {
    "classes": [
      "bird",
      "cat",
      "dog"
    ],
    "encoded": [
      1,
      2,
      0,
      2,
      1,
      0
    ]
  }
}
```

## Scaling effect

![scaling](scaling_effect.png)

Same 2D Gaussian data before/after each scaler; StandardScaler centers to zero mean/unit variance, MinMaxScaler rescales to [0, 1].
