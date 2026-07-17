# Clustering Report

## Algorithms tested

KMeans, DBSCAN, GaussianMixture, HierarchicalClustering (`unsupervised/clustering/`) on a 3-blob synthetic dataset.

## Metrics

```json
{
  "KMeans": {
    "inertia": 1049.0955137862306
  },
  "DBSCAN": {
    "n_clusters": 3,
    "noise_ratio": 0.06
  },
  "GaussianMixture": {
    "log_likelihood": -950.4777047816175
  },
  "HierarchicalClustering": {
    "n_clusters": 3
  }
}
```

## Cluster assignments

![clusters](cluster_assignments.png)

## GMM convergence

![gmm](gmm_convergence.png)

Log-likelihood should increase monotonically across EM iterations.
