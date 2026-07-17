# Dimensionality Reduction Report

## Models tested

PCA and TruncatedSVD (`unsupervised/dim_reduction/`) reducing a 5D 3-blob synthetic dataset to 2D.

## Metrics

```json
{
  "PCA": {
    "explained_variance_ratio_sum": 0.974405620812758
  },
  "TruncatedSVD": {
    "explained_variance_ratio_sum": 0.8039579233752521
  },
  "PCA_explained_variance_ratio": [
    0.622566570465189,
    0.35183905034756907
  ]
}
```

## Explained variance & projections

![projections](projections.png)

Left: variance ratio captured per PCA component. Middle/right: 2D projections colored by true blob label, showing cluster separation is preserved.
