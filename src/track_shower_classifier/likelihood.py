"""Likelihood classifiers built from one-dimensional per-class feature PDFs.

Each feature x_j gets a PDF for tracks, p_j(x | track), and one for showers,
p_j(x | shower). For a PFO the classifiers return the log-likelihood ratio

    LLR = sum_j [log p_j(x_j | track) - log p_j(x_j | shower)] + log(n_track / n_shower)

where the last term is the class prior from the training set. With equal priors,
1 / (1 + exp(-LLR)) is the likelihood L = prod p(x|track) / (prod p(x|track) + prod p(x|shower)).
Features are treated as independent (naive Bayes), and NaN features contribute 0.

The classifiers differ only in how the PDFs are built:
    HistogramLikelihood - normalised histograms with smoothed empty bins
    KDELikelihood       - Gaussian kernel density estimates
    MLELikelihood       - parametric distributions fitted by maximum likelihood,
                          with the shape for each feature chosen by AIC

All three follow the scikit-learn classifier interface, so they work with
evaluation.repeated_cv and sklearn.inspection.permutation_importance.
"""
import warnings

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin

from .features import FEATURE_NAMES

MIN_FIT_POINTS = 5
LOG_FLOOR = -30.0  # log densities are clipped to [LOG_FLOOR, -LOG_FLOOR] so no feature dominates
POSITIVE_FLOOR = 1e-6  # zeros are moved here for distributions defined on x > 0


class _Density:
    """A 1D density: `logpdf(x)` for finite x."""

    def logpdf(self, x):
        raise NotImplementedError


class LikelihoodClassifier(ClassifierMixin, BaseEstimator):
    """Base class: fits one density per feature and class, and sums log-density ratios.

    Subclasses implement `_fit_density(values, feature_index)`, returning a `_Density`.
    `feature_names` is only used for labelling (`fitted_distributions`, plots).
    """

    def __init__(self, use_prior=True, feature_names=None):
        self.use_prior = use_prior
        self.feature_names = feature_names

    def _fit_density(self, values, j):
        raise NotImplementedError

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        self.feature_names_ = list(self.feature_names or FEATURE_NAMES[:X.shape[1]])
        self._fit_context(X, y)
        # densities_[j] = (shower density, track density), or None if the feature can't be used
        self.densities_ = []
        for j in range(X.shape[1]):
            per_class = []
            for c in (0, 1):
                v = X[y == c, j]
                v = v[np.isfinite(v)]
                per_class.append(self._fit_density(v, j) if len(v) >= MIN_FIT_POINTS else None)
            self.densities_.append(tuple(per_class) if all(d is not None for d in per_class) else None)
        n1, n0 = np.sum(y == 1), np.sum(y == 0)
        self.log_prior_ratio_ = np.log(n1 / n0) if self.use_prior else 0.0
        return self

    def _fit_context(self, X, y):
        """Hook for subclasses that need statistics of the pooled training data."""

    def feature_llr(self, X):
        """Per-feature log-likelihood ratios, shape (n, n_features); 0 for NaN or unusable features."""
        X = np.asarray(X, dtype=float)
        out = np.zeros(X.shape)
        for j, dens in enumerate(self.densities_):
            if dens is None:
                continue
            ok = np.isfinite(X[:, j])
            if ok.any():
                shower, track = dens
                lp1 = np.clip(np.nan_to_num(track.logpdf(X[ok, j]), nan=LOG_FLOOR), LOG_FLOOR, -LOG_FLOOR)
                lp0 = np.clip(np.nan_to_num(shower.logpdf(X[ok, j]), nan=LOG_FLOOR), LOG_FLOOR, -LOG_FLOOR)
                out[ok, j] = lp1 - lp0
        return out

    def decision_function(self, X):
        """Log-likelihood ratio (track over shower) plus the log prior ratio; > 0 means track."""
        return self.feature_llr(X).sum(axis=1) + self.log_prior_ratio_

    def predict_proba(self, X):
        p1 = 1.0 / (1.0 + np.exp(-np.clip(self.decision_function(X), -500, 500)))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


# ---------------------------------------------------------------- histogram

class _HistogramDensity(_Density):
    def __init__(self, values, edges, alpha):
        counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
        widths = np.diff(edges)
        self.edges = edges
        # add-alpha smoothing so empty bins get a small non-zero density
        self.density = (counts + alpha) / ((counts.sum() + alpha * len(counts)) * widths)

    def logpdf(self, x):
        k = np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, len(self.density) - 1)
        return np.log(self.density[k])


class HistogramLikelihood(LikelihoodClassifier):
    """PDFs from normalised histograms (the method used in the Master's report).

    Bin edges are quantiles of the pooled training data for each feature, so every bin
    holds data even for heavy-tailed features. Values outside the training range fall
    in the first or last bin. Empty bins are smoothed with `alpha` pseudo-counts.
    """

    def __init__(self, n_bins=20, alpha=0.5, use_prior=True, feature_names=None):
        super().__init__(use_prior=use_prior, feature_names=feature_names)
        self.n_bins = n_bins
        self.alpha = alpha

    def _fit_context(self, X, y):
        self.edges_ = []
        for j in range(X.shape[1]):
            v = X[:, j][np.isfinite(X[:, j])]
            if len(v) == 0:
                self.edges_.append(None)
                continue
            edges = np.unique(np.quantile(v, np.linspace(0, 1, self.n_bins + 1)))
            if len(edges) < 2:
                edges = np.array([v[0] - 0.5, v[0] + 0.5])
            self.edges_.append(edges)

    def _fit_density(self, values, j):
        return _HistogramDensity(values, self.edges_[j], self.alpha)


# ---------------------------------------------------------------- KDE

def _log_floor(values):
    """Smallest value used before taking logs: half the smallest positive value, or None.

    Returns None (no log transform) unless at least 95% of the values are positive and the
    positive values span more than two decades. A few exact zeros (e.g. LV for perfectly
    straight slices) are then clipped to the floor. The likelihood ratio is unchanged by a
    monotone transform, because the Jacobian is the same for both classes and cancels.
    """
    pos = values[values > 0]
    if len(values) == 0 or len(pos) < 0.95 * len(values) or pos.max() / pos.min() <= 100:
        return None
    return 0.5 * pos.min()


class _KDEDensity(_Density):
    def __init__(self, values, log, grid):
        # `log` is None (linear) or the floor that values are clipped to before taking logs
        t = np.log(np.maximum(values, log)) if log else values
        n = len(t)
        spread = min(np.std(t), (np.quantile(t, 0.75) - np.quantile(t, 0.25)) / 1.34) if n > 1 else 0.0
        if not spread > 0:
            spread = np.std(t)
        # Silverman's rule, with a floor so discrete or constant features still get a smooth PDF
        bandwidth = max(0.9 * spread * n ** -0.2, 0.02 * np.ptp(grid), 1e-6)
        z = (grid[:, None] - t[None, :]) / bandwidth
        dens = np.exp(-0.5 * z ** 2).sum(axis=1) / (n * bandwidth * np.sqrt(2 * np.pi))
        self.log, self.grid = log, grid
        self.log_density = np.log(np.maximum(dens, 1e-300))

    def logpdf(self, x):
        if not self.log:
            return np.interp(x, self.grid, self.log_density)
        t = np.log(np.maximum(x, self.log))
        # convert the density per unit log(x) back to a density per unit x
        return np.interp(t, self.grid, self.log_density) - t


class KDELikelihood(LikelihoodClassifier):
    """PDFs from Gaussian kernel density estimates (Silverman bandwidth).

    Features that are positive and span more than two decades are smoothed in log space.
    Each KDE is evaluated once on a grid and interpolated, so prediction stays fast.
    """

    def __init__(self, n_grid=512, use_prior=True, feature_names=None):
        super().__init__(use_prior=use_prior, feature_names=feature_names)
        self.n_grid = n_grid

    def _fit_context(self, X, y):
        self.log_, self.grid_ = [], []
        for j in range(X.shape[1]):
            v = X[:, j][np.isfinite(X[:, j])]
            log = _log_floor(v)
            t = np.log(np.maximum(v, log)) if log else v
            lo, hi = (t.min(), t.max()) if len(t) else (0.0, 1.0)
            pad = 0.1 * (hi - lo) if hi > lo else 1.0
            self.log_.append(log)
            self.grid_.append(np.linspace(lo - pad, hi + pad, self.n_grid))

    def _fit_density(self, values, j):
        return _KDEDensity(values, self.log_[j], self.grid_[j])


# ---------------------------------------------------------------- MLE

# Candidate distributions per feature: (name, scipy distribution or "poisson"/"geometric", fixed loc/scale)
_FRACTION = [("beta", stats.beta, dict(floc=0.0, fscale=1.0))]
_POSITIVE = [("gamma", stats.gamma, dict(floc=0.0)),
             ("lognorm", stats.lognorm, dict(floc=0.0)),
             ("expon", stats.expon, dict(floc=0.0))]
MLE_CANDIDATES = {
    "ED": _FRACTION,
    "EF": _FRACTION,
    "AD": [("beta", stats.beta, dict(floc=0.0, fscale=np.pi))],
    "LI": _POSITIVE,
    "NPD": _POSITIVE,
    "RED": _POSITIVE,
    "NHits": _POSITIVE,
    "LV": [("lognorm", stats.lognorm, dict(floc=0.0)), ("gamma", stats.gamma, dict(floc=0.0))],
    "NChildren": [("poisson", "poisson", {}), ("geometric", "geometric", {})],
}
# Hard bounds where a feature can pile up exactly (e.g. EF = 1, AD capped at pi)
FEATURE_BOUNDS = {"ED": (0.0, 1.0), "EF": (0.0, 1.0), "AD": (0.0, np.pi)}


class _MLEDensity(_Density):
    """A fitted distribution, optionally mixed with point masses at the feature's bounds.

    For values exactly at a bound the density is replaced by the point-mass
    probability; the ratio of two such probabilities is still a valid likelihood ratio.
    """

    def __init__(self, values, candidates, bounds, spike_bounds):
        n = len(values)
        self.spikes = {}
        interior = np.ones(n, dtype=bool)
        for b in spike_bounds:
            at = np.isclose(values, b, rtol=0, atol=1e-9)
            self.spikes[b] = int(at.sum())
            interior &= ~at
        # point-mass probabilities with a half-count prior, shared form for both classes
        self.spike_logp = {b: np.log((k + 0.5) / (n + 1.0)) for b, k in self.spikes.items()}
        self.interior_logp = np.log((interior.sum() + 0.5) / (n + 1.0))
        v = values[interior]
        if bounds:
            lo, hi = bounds
            v = np.clip(v, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        self.bounds = bounds
        self.fits = []  # (name, params, aic) for every candidate that converged
        for name, dist, fixed in candidates:
            fit = self._fit(name, dist, fixed, v)
            if fit is not None:
                self.fits.append(fit)
        if not self.fits:
            raise ValueError("no candidate distribution could be fitted")
        self.name, self.params, self.aic, self._logpdf = min(self.fits, key=lambda f: f[2])

    @staticmethod
    def _fit(name, dist, fixed, v):
        if name == "poisson":
            lam = max(v.mean(), 1e-6)
            return name, {"mu": lam}, 2 - 2 * stats.poisson.logpmf(np.round(v), lam).sum(), \
                lambda x, lam=lam: stats.poisson.logpmf(np.round(x), lam)
        if name == "geometric":
            p = 1.0 / (1.0 + max(v.mean(), 1e-6))  # number of failures before the first success
            return name, {"p": p}, 2 - 2 * stats.geom.logpmf(np.round(v) + 1, p).sum(), \
                lambda x, p=p: stats.geom.logpmf(np.round(x) + 1, p)
        floor = POSITIVE_FLOOR if fixed.get("floc") == 0.0 and name in ("gamma", "lognorm", "expon") else -np.inf
        v = np.maximum(v, floor)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                params = dist.fit(v, **fixed)
                ll = dist.logpdf(v, *params).sum()
        except Exception:
            return None
        if not np.isfinite(ll):
            return None
        k = len(params) - len(fixed)
        names = (dist.shapes.split(", ") if dist.shapes else []) + ["loc", "scale"]
        return name, dict(zip(names, params)), 2 * k - 2 * ll, \
            lambda x, d=dist, p=params, f=floor: d.logpdf(np.maximum(x, f), *p)

    def logpdf(self, x):
        x = np.asarray(x, dtype=float)
        out = np.empty(len(x))
        at_bound = np.zeros(len(x), dtype=bool)
        for b, logp in self.spike_logp.items():
            at = np.isclose(x, b, rtol=0, atol=1e-9)
            out[at] = logp
            at_bound |= at
        inner = ~at_bound
        if inner.any():
            xi = x[inner]
            if self.bounds:
                lo, hi = self.bounds
                xi = np.clip(xi, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
            out[inner] = self._logpdf(xi) + (self.interior_logp if self.spikes else 0.0)
        return out


class MLELikelihood(LikelihoodClassifier):
    """PDFs from parametric distributions fitted by maximum likelihood (scipy.stats).

    Each feature has a few physically sensible candidates (MLE_CANDIDATES): beta for
    fractions, beta scaled to [0, pi] for AD, gamma / lognormal / exponential for positive
    skewed features, and Poisson / geometric for NChildren. Every candidate is fitted per
    class and the one with the lowest AIC is kept. Values exactly at a hard bound
    (FEATURE_BOUNDS, e.g. EF = 1 or AD = pi) are modelled as a point mass mixed with the
    continuous fit.
    """

    def _fit_context(self, X, y):
        # point masses are decided on the pooled data so both classes model the same bounds
        self.spike_bounds_ = []
        for j, name in enumerate(self.feature_names_):
            v = X[:, j][np.isfinite(X[:, j])]
            self.spike_bounds_.append([b for b in FEATURE_BOUNDS.get(name, ())
                                       if np.any(np.isclose(v, b, rtol=0, atol=1e-9))])

    def _fit_density(self, values, j):
        name = self.feature_names_[j]
        try:
            return _MLEDensity(values, MLE_CANDIDATES.get(name, _POSITIVE), FEATURE_BOUNDS.get(name, ()),
                               self.spike_bounds_[j])
        except ValueError:
            return None

    def fitted_distributions(self):
        """One row per feature and class: chosen distribution, parameters, AIC and point masses."""
        rows = []
        for name, dens in zip(self.feature_names_, self.densities_):
            if dens is None:
                rows.append({"feature": name, "class": "-", "distribution": "not used", "params": {},
                             "aic": np.nan, "point_masses": {}, "candidates": {}})
                continue
            for label, d in zip(("shower", "track"), dens):
                rows.append({"feature": name, "class": label, "distribution": d.name, "params": d.params,
                             "aic": d.aic, "point_masses": {b: k for b, k in d.spikes.items()},
                             "candidates": {f[0]: f[2] for f in d.fits}})
        return rows


def format_distribution_table(rows):
    """Plain-text table of `MLELikelihood.fitted_distributions()`."""
    lines = [f"{'Feature':10s}{'Class':8s}{'Chosen':10s}{'AIC':>9s}  {'Parameters':34s}{'Point masses':16s}Other candidates (AIC)"]
    for r in rows:
        params = ", ".join(f"{k}={v:.3g}" for k, v in r["params"].items() if k not in ("loc",) or v != 0)
        spikes = ", ".join(f"{'pi' if np.isclose(b, np.pi) else f'{b:g}'}: {k}" for b, k in r["point_masses"].items())
        others = ", ".join(f"{n} {a:.0f}" for n, a in r["candidates"].items() if n != r["distribution"])
        aic = "" if np.isnan(r["aic"]) else f"{r['aic']:.0f}"
        lines.append(f"{r['feature']:10s}{r['class']:8s}{r['distribution']:10s}{aic:>9s}  {params:34s}{spikes:16s}{others}")
    return "\n".join(lines)
