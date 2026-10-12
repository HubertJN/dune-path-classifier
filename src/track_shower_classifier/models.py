"""Model factories used in the comparisons."""
from sklearn.ensemble import HistGradientBoostingClassifier


def make_gbdt():
    """Gradient-boosted decision trees with conservative settings for a small sample.

    Shallow trees, a low learning rate, at least 10 PFOs per leaf and L2 regularisation.
    NaN features are handled natively.
    """
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=10,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)
