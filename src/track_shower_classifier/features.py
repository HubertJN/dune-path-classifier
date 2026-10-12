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
    RED - energy deposited per cm in the first 5 cm (ADC * 0.0075 MeV)
    EF  - fraction of the ADC deposited in the first 5 cm

Size and hierarchy:
    NHits     - number of stored W-view hits (reco_num_hits_w can be a few higher)
    NChildren - number of daughter PFOs
"""
import numpy as np
from scipy.optimize import curve_fit

TRACK_SHOWER_FEATURES = ["ED", "LI", "AD"]
ELECTRON_PHOTON_FEATURES = ["NPD", "RED", "EF"]
SIZE_FEATURES = ["NHits", "NChildren"]
FEATURE_NAMES = TRACK_SHOWER_FEATURES + ELECTRON_PHOTON_FEATURES + SIZE_FEATURES

ADC_TO_MEV = 0.0075
START_LENGTH_CM = 5.0
END_FRACTION = 0.25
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


def start_energy(adc, d, length=START_LENGTH_CM):
    """RED and EF from the hits within `length` cm of the PFO vertex.

    RED divides by the extent actually covered (at most `length`), so PFOs
    shorter than 5 cm give large values.
    """
    total = adc.sum()
    near = d <= length
    if total <= 0 or not near.any():
        return np.nan, np.nan
    extent = min(length, d[near].max())
    red = adc[near].sum() * ADC_TO_MEV / extent if extent > 0 else np.nan
    return red, adc[near].sum() / total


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
    out["NChildren"] = len(events.reco_children_indices[i])
    if len(x) < 2:
        return out
    w = np.asarray(events.reco_hits_w[i], dtype=float)
    adc = np.asarray(events.reco_adcs_w[i], dtype=float)
    vtx_x, vtx_w = events.reco_particle_vtx_x[i], events.reco_particle_vtx_w[i]
    if _missing(vtx_x, vtx_w):
        # no PFO vertex: start from the hit closest to the neutrino vertex
        k = np.argmin(np.hypot(x - events.neutrino_vtx_x[i], w - events.neutrino_vtx_w[i]))
        vtx_x, vtx_w = x[k], w[k]
    x, w, adc, d = ordered_hits(x, w, adc, vtx_x, vtx_w)
    out["ED"] = energy_deposition(adc, d)
    out["LI"] = line_integral(x, w)
    out["AD"] = angle_distribution(x, w)
    out["RED"], out["EF"] = start_energy(adc, d)
    return out


def compute_features(events, names=FEATURE_NAMES):
    """Return an (n_pfo, len(names)) float array, one row per PFO, columns in `names` order."""
    rows = [pfo_features(events, i) for i in range(len(events.event_number))]
    return np.array([[row[n] for n in names] for row in rows], dtype=float)
