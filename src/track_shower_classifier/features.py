"""PFO-level features for track/shower and electron/photon classification.

All features use the W (collection) view: each hit's drift and wire coordinates and
its ADC, with the PFO vertex projected into that view (vtxX, vtxW). Hits are sorted
by distance from the PFO vertex, which is used as the distance travelled. PFOs
without a Pandora vertex start from the hit closest to the neutrino vertex.

Track vs shower:
    ED  - fraction of the ADC deposited in the last 25% of the PFO's extent
    LI  - line integral: total distance between consecutive hits / number of hits
    AD  - twice the standard deviation of a Gaussian fitted to the turning angles
          between consecutive hit-to-hit steps (close to 0 for tracks, large for showers)

Electron vs photon:
    NPD - 3D distance from the neutrino vertex to the PFO vertex
    RED - energy deposited per cm in the first 5 cm (DUNE: ADC * 0.0075 MeV; other
          detectors use the loader's dqdx_to_dedx calibration)
    EF  - fraction of the ADC deposited in the first 5 cm

Size and hierarchy:
    NHits     - number of stored W-view hits (reco_num_hits_w can be a few higher)
    NChildren - number of daughter PFOs (NaN if the data has no PFO hierarchy)

Shape:
    LV  - local line variance: the hits are cut into 5 cm slices along the PFO's main
          axis, a straight line is fitted to each slice, and LV is the median over
          slices of the mean squared perpendicular distance of the slice's hits from
          its line (cm^2). Short slices keep curved tracks thin and make the value
          independent of particle size. The line fit can be plain orthogonal (default)
          or robust (Huber / Tukey); the variance always uses every hit in the slice.
"""
import numpy as np
from scipy.optimize import curve_fit

TRACK_SHOWER_FEATURES = ["ED", "LI", "AD"]
ELECTRON_PHOTON_FEATURES = ["NPD", "RED", "EF"]
SIZE_FEATURES = ["NHits", "NChildren"]
SHAPE_FEATURES = ["LV"]
FEATURE_NAMES = TRACK_SHOWER_FEATURES + ELECTRON_PHOTON_FEATURES + SIZE_FEATURES + SHAPE_FEATURES

ADC_TO_MEV = 0.0075
START_LENGTH_CM = 5.0
END_FRACTION = 0.25
MIN_START_EXTENT_CM = 0.3  # about one wire pitch: charge per cm can't be resolved over less
LV_SEGMENT_CM = 5.0
LV_MIN_HITS = 4
# PFO selection for training and evaluation
MIN_SELECTED_HITS = 2
MIN_PURITY = 0
# Pandora stores float32 max for PFOs without a reconstructed vertex
MISSING = 1e30


def _missing(*values):
    return any(not np.isfinite(v) or abs(v) > MISSING for v in values)


def ordered_hits(x, w, adc, vtx_x, vtx_w):
    """Sort hits by distance from the PFO vertex. Returns (x, w, adc, distance)."""
    d = np.hypot(x - vtx_x, w - vtx_w)
    order = np.argsort(d, kind="stable")
    return x[order], w[order], adc[order], d[order]


def energy_deposition(adc, d):
    """ED: fraction of total ADC in the final 25% of the PFO's extent."""
    total = adc.sum()
    if total <= 0:
        return np.nan
    return adc[d >= (1 - END_FRACTION) * d.max()].sum() / total


def line_integral(x, w):
    """LI: summed distance between consecutive ordered hits, divided by the number of hits."""
    return np.hypot(np.diff(x), np.diff(w)).sum() / len(x)


def _gaussian(t, a, mu, sigma):
    return a * np.exp(-0.5 * ((t - mu) / sigma) ** 2)


def turning_angles(x, w):
    """Signed angle between consecutive step vectors, in (-pi, pi]."""
    dx, dw = np.diff(x), np.diff(w)
    keep = (dx != 0) | (dw != 0)
    phi = np.arctan2(dw[keep], dx[keep])
    return np.angle(np.exp(1j * np.diff(phi)))


def angle_distribution(x, w, bins=50):
    """AD: twice the sigma of a Gaussian fitted to the turning-angle histogram, capped at pi."""
    theta = turning_angles(x, w)
    if len(theta) < 3:
        return np.nan
    counts, edges = np.histogram(theta, bins=bins, range=(-np.pi, np.pi))
    centres = 0.5 * (edges[1:] + edges[:-1])
    sigma0 = max(np.std(theta), 1e-3)
    try:
        (_, _, sigma), _ = curve_fit(_gaussian, centres, counts, p0=(counts.max(), 0.0, sigma0),
                                     bounds=([0, -np.pi, 1e-4], [np.inf, np.pi, 10.0]))
    except (RuntimeError, ValueError):
        sigma = sigma0
    return min(2 * sigma, np.pi)


def start_energy(adc, d, length=START_LENGTH_CM, dqdx_to_dedx=None):
    """RED and EF from the hits within `length` cm of the PFO vertex.

    RED divides by the extent actually covered (at most `length`, at least
    MIN_START_EXTENT_CM), so PFOs shorter than 5 cm give large values. Charge per cm is converted to energy per
    cm with `dqdx_to_dedx` if given (detector-specific, set by the loader), and
    with the linear ADC_TO_MEV factor otherwise.
    """
    total = adc.sum()
    near = d <= length
    if total <= 0 or not near.any():
        return np.nan, np.nan
    extent = max(min(length, d[near].max()), MIN_START_EXTENT_CM)
    dqdx = adc[near].sum() / extent
    red = float(dqdx_to_dedx(dqdx)) if dqdx_to_dedx is not None else dqdx * ADC_TO_MEV
    return red, adc[near].sum() / total


def fit_line(points, weights=None):
    """Weighted orthogonal (total least squares) line fit to (n, 2) points.

    Returns (centre, direction, normal) as unit vectors; the direction is the
    principal axis of the weighted covariance.
    """
    weights = np.ones(len(points)) if weights is None else weights
    centre = (points * weights[:, None]).sum(axis=0) / weights.sum()
    d = points - centre
    _, vectors = np.linalg.eigh((d * weights[:, None]).T @ d / weights.sum())
    return centre, vectors[:, 1], vectors[:, 0]


def robust_line(points, weighting="plain", n_iter=20):
    """Orthogonal line fit, optionally made robust by iteratively reweighting the hits.

    weighting="plain" is a single orthogonal fit. "huber" (k = 1.345) down-weights hits
    with large perpendicular residuals; "tukey" (c = 4.685) gives zero weight to hits
    beyond c robust standard deviations. The scale is the MAD of the residuals.
    Returns (centre, direction, normal).
    """
    centre, direction, normal = fit_line(points)
    if weighting == "plain":
        return centre, direction, normal
    for _ in range(n_iter):
        r = (points - centre) @ normal
        scale = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-3
        if weighting == "huber":
            u = np.abs(r) / (1.345 * scale)
            weights = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
        elif weighting == "tukey":
            u = r / (4.685 * scale)
            weights = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
        else:
            raise ValueError(f"unknown weighting {weighting!r}")
        if weights.sum() < 2:
            break
        centre, direction, normal = fit_line(points, weights)
    return centre, direction, normal


def local_line_variance(x, w, segment=LV_SEGMENT_CM, weighting="plain", min_hits=LV_MIN_HITS):
    """LV: median over `segment`-cm slices of the variance of the hits about a line fitted to each slice.

    Slices run along the PFO's main axis; slices with fewer than `min_hits` hits are skipped,
    and NaN is returned if none qualify.
    """
    points = np.column_stack([x, w])
    centre, direction, _ = fit_line(points)
    along = (points - centre) @ direction
    variances = []
    for start in np.arange(along.min(), along.max() + 1e-9, segment):
        part = points[(along >= start) & (along < start + segment)]
        if len(part) >= min_hits:
            c, _, normal = robust_line(part, weighting)
            variances.append(np.mean(((part - c) @ normal) ** 2))
    return np.median(variances) if variances else np.nan


def neutrino_pfo_distance(events, i):
    """NPD: 3D distance between the reconstructed neutrino vertex and the PFO vertex."""
    vtx = [events.reco_particle_vtx_3d_x[i], events.reco_particle_vtx_3d_y[i], events.reco_particle_vtx_3d_z[i]]
    if _missing(*vtx):
        return np.nan
    return np.sqrt((events.neutrino_vtx_3d_x[i] - events.reco_particle_vtx_3d_x[i]) ** 2
                   + (events.neutrino_vtx_3d_y[i] - events.reco_particle_vtx_3d_y[i]) ** 2
                   + (events.neutrino_vtx_3d_z[i] - events.reco_particle_vtx_3d_z[i]) ** 2)


def pfo_features(events, i):
    """Return every feature in FEATURE_NAMES for PFO i (NaN where a feature can't be computed)."""
    out = dict.fromkeys(FEATURE_NAMES, np.nan)
    out["NPD"] = neutrino_pfo_distance(events, i)
    x = np.asarray(events.reco_hits_x_w[i], dtype=float)
    out["NHits"] = len(x)
    children = getattr(events, "reco_children_indices", None)
    out["NChildren"] = len(children[i]) if children is not None else np.nan
    if len(x) < 2:
        return out
    w = np.asarray(events.reco_hits_w[i], dtype=float)
    adc = np.asarray(events.reco_adcs_w[i], dtype=float)
    out["LV"] = local_line_variance(x, w)
    vtx_x, vtx_w = events.reco_particle_vtx_x[i], events.reco_particle_vtx_w[i]
    if _missing(vtx_x, vtx_w):
        # no PFO vertex: start from the hit closest to the neutrino vertex
        k = np.argmin(np.hypot(x - events.neutrino_vtx_x[i], w - events.neutrino_vtx_w[i]))
        vtx_x, vtx_w = x[k], w[k]
    x, w, adc, d = ordered_hits(x, w, adc, vtx_x, vtx_w)
    out["ED"] = energy_deposition(adc, d)
    out["LI"] = line_integral(x, w)
    out["AD"] = angle_distribution(x, w)
    out["RED"], out["EF"] = start_energy(adc, d, dqdx_to_dedx=getattr(events, "dqdx_to_dedx", None))
    return out


def select_pfos(events, min_hits=MIN_SELECTED_HITS, min_purity=MIN_PURITY):
    """Boolean mask of the PFOs used for training and evaluation.

    Keeps PFOs that are matched to an MC particle (mc_pdg != 0), have at least
    `min_hits` W-view hits, and have purity >= `min_purity`. The default MIN_PURITY
    of 0 applies no purity cut. Raising it (e.g. to 0.5) removes PFOs where most hits
    come from other particles, whose truth label doesn't describe what the hits look like.
    """
    n_hits = np.array([len(h) for h in events.reco_hits_w])
    return (events.mc_pdg != 0) & (n_hits >= min_hits) & (events.purity >= min_purity)


def compute_features(events, names=FEATURE_NAMES):
    """Return an (n_pfo, len(names)) float array, one row per PFO, columns in `names` order."""
    rows = [pfo_features(events, i) for i in range(len(events.event_number))]
    return np.array([[row[n] for n in names] for row in rows], dtype=float)
