"""Gaussian-kernel classifier adapted from my IFT3395 competition notebook."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class SoftParzenClassifier(ClassifierMixin, BaseEstimator):
    """Classify by summing Gaussian similarity weights for each observed class.

    bandwidth is the kernel width in the input feature space. Scaling should be
    fitted in a Pipeline, separately inside each cross-validation training fold.
    Prediction stores a query-by-training distance matrix, so this implementation
    is intended for small datasets rather than large-scale nearest-neighbor work.
    """

    def __init__(self, bandwidth=0.4):
        self.bandwidth = bandwidth

    def fit(self, X, y):
        if not np.isfinite(self.bandwidth) or self.bandwidth <= 0:
            raise ValueError("bandwidth must be positive and finite")

        self.X_train_, self.y_train_ = check_X_y(
            X, y, dtype=float, copy=True
        )
        self.y_train_ = self.y_train_.copy()
        self.classes_ = np.unique(self.y_train_)
        self.n_features_in_ = self.X_train_.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, ["X_train_", "y_train_", "classes_"])
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features as training")

        distances = cdist(X, self.X_train_, metric="sqeuclidean")
        log_weights = -distances / (2 * self.bandwidth ** 2)
        # A common row offset cancels during normalization and avoids underflow.
        log_weights = log_weights - log_weights.max(axis=1, keepdims=True)
        weights = np.exp(log_weights)

        probabilities = np.zeros((len(X), len(self.classes_)))
        for index in range(len(self.classes_)):
            label = self.classes_[index]
            probabilities[:, index] = weights[:, self.y_train_ == label].sum(axis=1)

        return probabilities / weights.sum(axis=1, keepdims=True)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        indices = probabilities.argmax(axis=1)
        return self.classes_[indices]
