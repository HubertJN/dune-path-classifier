"""Plotting functions for event displays, feature histograms and classifier performance.

Uses a common style: a Times-style serif font, roughly 4 x 3.5 in figures at 160 dpi,
tiny scatter markers for hits, normalised step histograms, and a small black dot
for the neutrino vertex.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

BLUE = "#78b3eb"
SALMON = "#ed9688"
AQUA = "#9befdf"
GREEN = "#98ed88"

TRACK_COLOUR = SALMON
SHOWER_COLOUR = BLUE

PARTICLE_NAMES = {
    11: "Electron",
    13: "Muon",
    22: "Photon",
    211: "Pion",
    321: "Kaon",
    2212: "Proton",
    2112: "Neutron",
    1000010020: "Deuteron",
    0: "Unmatched",
}
PARTICLE_COLOURS = {
    "Electron": BLUE,
    "Muon": SALMON,
    "Proton": AQUA,
    "Photon": "#f5c26b",
    "Pion": GREEN,
    "Kaon": "#c9a0e8",
    "Deuteron": "#f2d27a",
    "Neutron": "#d9d9d9",
    "Nucleus": "#a6a6a6",
    "Unmatched": "#bbbbbb",
}

VIEW_ATTRS = {
    "u": ("reco_hits_x_u", "reco_hits_u", "reco_adcs_u", "true_neutrino_vtx_u"),
    "v": ("reco_hits_x_v", "reco_hits_v", "reco_adcs_v", "true_neutrino_vtx_v"),
    "w": ("reco_hits_x_w", "reco_hits_w", "reco_adcs_w", "true_neutrino_vtx_w"),
}


def use_style():
    """Apply the project's matplotlib style globally."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 10,
        "figure.figsize": (4, 3.5),
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })


def particle_name(pdg):
    """Readable name for a PDG code; nuclei other than the deuteron are grouped as "Nucleus"."""
    code = abs(int(pdg))
    if code in PARTICLE_NAMES:
        return PARTICLE_NAMES[code]
    return "Nucleus" if code > 1_000_000_000 else str(pdg)


def _axes(ax):
    return (plt.subplots()[1] if ax is None else ax)


def plot_event_trajectories(events, event, view="w", ax=None, colour_by="particle", show_vertex=True):
    """Event display: every PFO's hits in one view, coloured by true particle or by ADC.

    colour_by="particle" gives one colour and one legend entry per particle type
    (with a legend by particle name); colour_by="adc" colours each hit by its ADC.
    """
    ax = _axes(ax)
    x_attr, z_attr, adc_attr, vtx_attr = VIEW_ATTRS[view.lower()]
    pfos = np.where(events.event_number == event)[0]
    labelled = set()
    scatter = None
    for i in pfos:
        x, z = getattr(events, x_attr)[i], getattr(events, z_attr)[i]
        if len(x) == 0:
            continue
        if colour_by == "adc":
            scatter = ax.scatter(x, z, s=1, c=getattr(events, adc_attr)[i], cmap="RdYlBu_r")
            continue
        name = particle_name(events.mc_pdg[i])
        ax.scatter(x, z, s=1, color=PARTICLE_COLOURS.get(name, "grey"),
                   label=None if name in labelled else name)
        labelled.add(name)
    if show_vertex and len(pfos):
        i = pfos[0]
        ax.scatter(events.true_neutrino_vtx_x[i], getattr(events, vtx_attr)[i], s=4, color="black", zorder=3)
    if scatter is not None:
        plt.colorbar(scatter, ax=ax, label="ADC for each hit")
    elif labelled:
        ax.legend(loc="upper left", markerscale=1)
    ax.set_xlabel("Drift Coordinate (cm)")
    ax.set_ylabel(f"{view.upper()} Wire Coordinate (cm)")
    return ax


def plot_pfo(events, i, view="w", ax=None, colour_by_adc=False, show_vertex=True):
    """Display the hits of a single PFO, with the neutrino vertex as a black dot."""
    ax = _axes(ax)
    x_attr, z_attr, adc_attr, vtx_attr = VIEW_ATTRS[view.lower()]
    x, z = getattr(events, x_attr)[i], getattr(events, z_attr)[i]
    if colour_by_adc:
        sc = ax.scatter(x, z, s=1, c=getattr(events, adc_attr)[i], cmap="RdYlBu_r")
        plt.colorbar(sc, ax=ax, label="ADC for each hit")
    else:
        name = particle_name(events.mc_pdg[i])
        ax.scatter(x, z, s=1, color=PARTICLE_COLOURS.get(name, "grey"))
    if show_vertex:
        ax.scatter(events.true_neutrino_vtx_x[i], getattr(events, vtx_attr)[i], s=4, color="black", zorder=3)
    ax.set_xlabel("Drift Coordinate (cm)")
    ax.set_ylabel(f"{view.upper()} Wire Coordinate (cm)")
    return ax


def step_hist(samples, bins=50, ax=None, normalise=True, colours=None, xlabel=None, range=None):
    """Overlaid step histograms from {label: values}, each normalised to sum to 1.

    NaNs are dropped. Default colours: salmon, blue, aquamarine, then green
    (track and shower first).
    """
    ax = _axes(ax)
    default = [SALMON, BLUE, AQUA, GREEN]
    for k, (label, values) in enumerate(samples.items()):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        weights = np.full(len(values), 1 / len(values)) if normalise and len(values) else None
        colour = (colours or {}).get(label, default[k % len(default)])
        ax.hist(values, bins=bins, range=range, weights=weights, histtype="step", color=colour, label=label)
    ax.set_ylabel("Normalised Number of Occurances" if normalise else "Number of PFOs")
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.legend(loc="upper right")
    return ax


def purity_curve(y_true, score, n_thresholds=50):
    """Purity of each class as the cut on `score` moves (score high = class 1 = track).

    Returns (class-0 purity, class-1 purity) arrays, where
    track purity = true tracks / everything called a track, and likewise for showers.
    """
    y_true = np.asarray(y_true)
    cuts = np.quantile(score, np.linspace(0, 1, n_thresholds))
    p0, p1 = [], []
    for c in cuts:
        pred = score >= c
        p1.append(np.mean(y_true[pred] == 1) if pred.any() else 1.0)
        p0.append(np.mean(y_true[~pred] == 0) if (~pred).any() else 1.0)
    return np.array(p0), np.array(p1)


def plot_purity_roc(y_true, scores, ax=None, labels=("Shower", "Track")):
    """ROC curve drawn as the purity of class 1 against the purity of class 0.

    `scores` is {label: score array}; several scores are overlaid in different colours.
    """
    ax = _axes(ax)
    default = [SALMON, BLUE, AQUA, GREEN, "#c9a0e8", "#f5c26b"]
    for k, (label, score) in enumerate(scores.items()):
        p0, p1 = purity_curve(y_true, score)
        ax.scatter(p0, p1, s=12, color=default[k % len(default)], label=label)
    ax.set_xlabel(f"{labels[0]} Purity")
    ax.set_ylabel(f"{labels[1]} Purity")
    if len(scores) > 1:
        ax.legend(loc="lower left")
    return ax


def equal_count_bins(values, n_bins):
    """Bin edges holding roughly equal numbers of entries and covering every value."""
    values = np.asarray(values, dtype=float)
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
    edges[-1] = np.nextafter(edges[-1], np.inf)  # include the maximum in the last bin
    return edges


def binomial_efficiency(correct, values, bins, z=1.0):
    """Efficiency per bin of `values` with Wilson score intervals (z = 1 gives about 68%).

    Unlike the plain binomial error, the Wilson interval stays non-zero when a bin is
    0% or 100% efficient. Returns (x, eff, err_low, err_high, n): x is the median of the
    values in each non-empty bin and n the number of entries.
    """
    correct = np.asarray(correct, dtype=float)
    values = np.asarray(values, dtype=float)
    idx = np.digitize(values, bins) - 1
    rows = []
    for b in range(len(bins) - 1):
        sel = idx == b
        n = sel.sum()
        if n == 0:
            continue
        e = correct[sel].mean()
        centre = (e + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
        half = z * np.sqrt(e * (1 - e) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
        # clip: at 0% or 100% one bound equals e up to rounding
        rows.append((np.median(values[sel]), e, max(e - (centre - half), 0.0), max(centre + half - e, 0.0), n))
    x, eff, lo, hi, n = (np.array(col) for col in zip(*rows))
    return x, eff, lo, hi, n.astype(int)


def plot_efficiency(correct_by_label, values, bins=8, ax=None, xlabel="Number of Hits in PFO", log=True):
    """Efficiency vs `values` with Wilson errors, drawn as capped error bars with small points.

    `correct_by_label` is {label: boolean array}, e.g. {"GBDT": ..., "Pandora": ...}.
    `bins` is either an array of edges or a number of bins, in which case each bin holds
    roughly the same number of entries and the bins cover the full range. Points sit at
    the median value in each bin, and the number of entries per bin is written above it.
    """
    ax = _axes(ax)
    edges = equal_count_bins(values, bins) if np.isscalar(bins) else np.asarray(bins, dtype=float)
    styles = [(BLUE, SALMON), (SALMON, BLUE), (AQUA, GREEN)]
    n_series = len(correct_by_label)
    for k, (label, correct) in enumerate(correct_by_label.items()):
        bar, point = styles[k % len(styles)]
        x, e, lo, hi, n = binomial_efficiency(correct, values, edges)
        # nudge overlaid series sideways so their error bars don't hide each other
        offset = k - (n_series - 1) / 2
        x_plot = x * 1.06 ** offset if log else x + 0.02 * np.ptp(edges) * offset
        ax.errorbar(x_plot, e, yerr=[lo, hi], fmt="o", ms=1.5, color=point, ecolor=bar, capsize=4, label=label)
    for xi, ni in zip(x, n):
        ax.text(xi, 1.08, str(ni), ha="center", va="bottom", fontsize=7)
    if log:
        ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.17)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Efficiency")
    if n_series > 1:
        ax.legend(loc="lower right")
    return ax


def plot_feature_importance(names, importance, ax=None):
    """Horizontal bars of mean permutation importance with the fold-to-fold std as error bars.

    `importance` is (n_folds, n_features), e.g. from evaluation.repeated_cv. Features are
    sorted with the most important at the top.
    """
    ax = _axes(ax)
    importance = np.asarray(importance)
    mean, std = importance.mean(axis=0), importance.std(axis=0)
    order = np.argsort(mean)
    ax.barh(np.arange(len(names)), mean[order], xerr=std[order], color=SALMON,
            error_kw={"ecolor": BLUE, "capsize": 3})
    ax.set_yticks(np.arange(len(names)), [names[k] for k in order])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Drop in Accuracy When Shuffled")
    return ax


def plot_correlation_matrix(X, names, ax=None):
    """Pearson correlation between features (rows with any NaN are skipped), with values annotated."""
    ax = _axes(ax)
    X = np.asarray(X, dtype=float)
    corr = np.corrcoef(X[np.isfinite(X).all(axis=1)], rowvar=False)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr[i, j]) > 0.6 else "black")
    plt.colorbar(im, ax=ax, label="Correlation Coefficient")
    return ax


FEATURE_LABELS = {
    "ED": "Fraction of Energy Deposited by Final 25% of PFO",
    "LI": "Line Integral / Number of Hits (cm)",
    "AD": "Twice Std. Dev. of Angle Distribution (Radians)",
    "NPD": "Neutrino-to-PFO Distance (cm)",
    "RED": "Energy Deposited per cm in First 5 cm (MeV/cm)",
    "EF": "Fraction of Energy Deposited in First 5 cm",
    "NHits": "Number of Hits in PFO",
    "NChildren": "Number of Daughter PFOs",
    "LV": "Local Line Variance (cm$^2$)",
}
LOG_FEATURES = ("NPD", "RED", "NHits", "LV", "LI")


def plot_feature_histograms(X, y, names, axes=None, ncols=3, labels=FEATURE_LABELS, log=LOG_FEATURES):
    """Normalised track and shower histograms for each feature, in a grid.

    Features in `log` are drawn with log-spaced bins on a log x axis; NaNs are dropped and
    features with no finite values are hidden.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    if axes is None:
        nrows = int(np.ceil(len(names) / ncols))
        _, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for j, (name, ax) in enumerate(zip(names, axes)):
        v = X[:, j]
        ok = np.isfinite(v)
        if not ok.any():
            ax.set_visible(False)
            continue
        lo, hi = np.min(v[ok]), np.max(v[ok])
        positive = v[ok & (v > 0)]
        use_log = name in log and len(positive) >= 0.95 * ok.sum()
        if use_log:
            # a few exact zeros are drawn in the first bin
            lo = positive.min()
            v = np.where(ok, np.maximum(v, lo), v)
            bins = np.logspace(np.log10(lo), np.log10(hi), 31)
        elif name == "NChildren":
            bins = np.arange(-0.5, hi + 1.5)
        else:
            bins = np.linspace(lo, hi, 31) if hi > lo else 10
        step_hist({"Track-like": v[y == 1], "Shower-like": v[y == 0]}, bins=bins, ax=ax,
                  xlabel=labels.get(name, name))
        if use_log:
            ax.set_xscale("log")
    for ax in axes[len(names):]:
        ax.set_visible(False)
    return axes


METHOD_STYLES = {"Histogram": ":", "KDE": "-", "MLE": "--"}


def plot_pdf_overlay(models, X, y, names, axes=None, ncols=3, linear=("ED", "EF", "AD", "NChildren")):
    """Per-feature PDFs from fitted likelihood classifiers, drawn over the training data.

    `models` is {method name: fitted LikelihoodClassifier}, e.g. {"Histogram": ..., "KDE": ..., "MLE": ...}.
    For each feature the normalised data histogram of each class is shaded, and each method's
    track and shower PDFs are drawn as lines (Histogram dotted, KDE solid, MLE dashed).
    Positive features spanning more than two decades (except those in `linear`) are shown
    against log10(x), with the PDFs converted to densities per unit log10(x). Point masses
    at hard bounds are not drawn.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    n = len(names)
    if axes is None:
        nrows = int(np.ceil(n / ncols))
        _, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for j, (name, ax) in enumerate(zip(names, axes)):
        v = X[:, j]
        ok = np.isfinite(v)
        if not ok.any():
            ax.set_visible(False)
            continue
        pos = v[ok & (v > 0)]
        log = name not in linear and len(pos) >= 0.95 * ok.sum() and pos.max() / pos.min() > 100
        floor = 0.5 * pos.min() if log else None
        t = np.log10(np.maximum(v, floor)) if log else v
        lo, hi = np.nanmin(t[ok]), np.nanmax(t[ok])
        bins = np.linspace(lo, hi, 31) if hi > lo else 10
        for cls, colour in ((1, TRACK_COLOUR), (0, SHOWER_COLOUR)):
            sel = ok & (y == cls)
            ax.hist(t[sel], bins=bins, density=True, histtype="stepfilled", color=colour, alpha=0.25)
        grid_t = np.linspace(lo, hi, 400) if hi > lo else np.array([lo])
        grid_x = 10 ** grid_t if log else grid_t
        jac = grid_x * np.log(10) if log else 1.0
        for method, model in models.items():
            dens = model.densities_[j] if j < len(model.densities_) else None
            if dens is None:
                continue
            for d, colour in zip(dens, (SHOWER_COLOUR, TRACK_COLOUR)):
                ax.plot(grid_t, np.exp(d.logpdf(grid_x)) * jac, METHOD_STYLES.get(method, "-"),
                        color=colour, lw=1.2)
        ax.set_xlabel(f"log$_{{10}}$({name})" if log else name)
        ax.set_ylabel("Probability Density")
    for ax in axes[n:]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color="black", ls=ls, label=m) for m, ls in METHOD_STYLES.items() if m in models]
    handles += [plt.matplotlib.patches.Patch(color=TRACK_COLOUR, alpha=0.4, label="Track"),
                plt.matplotlib.patches.Patch(color=SHOWER_COLOUR, alpha=0.4, label="Shower")]
    axes[0].figure.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False)
    return axes


def save_figure(fig, directory, filename, formats=("svg",)):
    """Save `fig` as each of `formats` into `directory`, creating it if needed."""
    os.makedirs(directory, exist_ok=True)
    for fmt in formats:
        fig.savefig(os.path.join(directory, f"{filename}.{fmt}"))
