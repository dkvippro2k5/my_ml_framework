"""Dimensionality reduction: PCA, t-SNE, and truncated SVD."""

from .pca import PCA
from .t_sne import TSNE
from .svd import TruncatedSVD

__all__ = ["PCA", "TSNE", "TruncatedSVD"]
