"""Likelihood and boosted-decision-tree classifiers, built from scikit-learn components."""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer


def make_likelihood(n_bins=10):
    """Histogram likelihood: L = prod_i p_i(x_i | class), normalised as L1 / (L0 + L1).

    Each variable is binned into quantile bins (a 1D histogram per class), the per-bin
    probabilities are Laplace-smoothed, and the classes get equal priors. predict_proba
    column 1 is the likelihood of class 1.
    """
    return make_pipeline(
        KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile"),
        CategoricalNB(min_categories=n_bins, fit_prior=False))


def make_bdt():
    """Boosted decision trees (sklearn's histogram gradient boosting) with 100 iterations.

    Classes are weighted to balance them, matching the equal priors of the likelihood
    (the MicroBooNE sample has about 4x more electrons than photons).
    """
    return HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=0)
