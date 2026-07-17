"""
Minimal, dependency-free text-to-numeric feature extraction utilities
(Bag-of-Words / CountVectorizer and TF-IDF), implemented with pure Python
string handling + numpy for the numeric matrix construction.
"""

import re
import numpy as np
from collections import Counter


def _tokenize(document: str) -> list:
    return re.findall(r"[a-zA-Z0-9]+", document.lower())


class CountVectorizer:
    """Convert a collection of raw text documents into a matrix of token counts."""

    def __init__(self, max_features: int = None) -> None:
        self.max_features = max_features
        self.vocabulary_: dict = None
        self.is_fitted = False

    def fit(self, documents: list) -> "CountVectorizer":
        counter = Counter()
        for doc in documents:
            counter.update(set(_tokenize(doc)))  # document frequency count

        most_common = counter.most_common(self.max_features)
        self.vocabulary_ = {token: idx for idx, (token, _) in enumerate(most_common)}
        self.is_fitted = True
        return self

    def transform(self, documents: list) -> np.ndarray:
        n_docs = len(documents)
        vocab_size = len(self.vocabulary_)
        X = np.zeros((n_docs, vocab_size), dtype=float)

        for i, doc in enumerate(documents):
            tokens = _tokenize(doc)
            counts = Counter(tokens)
            for token, count in counts.items():
                j = self.vocabulary_.get(token)
                if j is not None:
                    X[i, j] = count
        return X

    def fit_transform(self, documents: list) -> np.ndarray:
        return self.fit(documents).transform(documents)

    def get_feature_names(self) -> list:
        return sorted(self.vocabulary_, key=self.vocabulary_.get)


class TfidfTransformer:
    """
    tf(t, d)  = count(t, d)
    idf(t)    = ln( (1 + n_docs) / (1 + df(t)) ) + 1          (smoothed IDF)
    tfidf(t,d) = tf(t, d) * idf(t)
    Rows are then L2-normalized.
    """

    def __init__(self) -> None:
        self.idf_: np.ndarray = None
        self.is_fitted = False

    def fit(self, count_matrix: np.ndarray) -> "TfidfTransformer":
        n_docs = count_matrix.shape[0]
        df = np.sum(count_matrix > 0, axis=0)
        self.idf_ = np.log((1 + n_docs) / (1 + df)) + 1
        self.is_fitted = True
        return self

    def transform(self, count_matrix: np.ndarray) -> np.ndarray:
        tfidf = count_matrix * self.idf_
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return tfidf / norms

    def fit_transform(self, count_matrix: np.ndarray) -> np.ndarray:
        return self.fit(count_matrix).transform(count_matrix)
