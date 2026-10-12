"""Model factories used in the comparisons."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline


class DropEmptyColumns(TransformerMixin, BaseEstimator):
    """Drops features with no finite values in the training data (e.g. NChildren on MicroBooNE).

    The model still takes the full feature matrix, so the same column order works on
    every dataset and permutation importance reports every feature.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.keep_ = np.isfinite(X).any(axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]


def make_gbdt():
    """Gradient-boosted decision trees with conservative settings for a small sample.

    Shallow trees, a low learning rate, at least 10 PFOs per leaf and L2 regularisation.
    NaN features are handled natively; features with no values at all are dropped first.
    """
    return make_pipeline(
        DropEmptyColumns(),
        HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=10,
                                       l2_regularization=1.0, early_stopping=False, random_state=0))
