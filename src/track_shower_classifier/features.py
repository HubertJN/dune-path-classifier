"""The six PFO variables from my Master's project, computed from the W (collection) view.

Track vs shower:
    ED  - fraction of the ADC deposited in the last 25% of the PFO's extent
    LI  - sum of the distances between consecutive hits / number of hits
    AD  - twice the standard deviation of a Gaussian fitted to the angles between
          neighbouring hit-to-hit steps

Electron vs photon:
    NPD - distance from the neutrino vertex to the PFO vertex
    RED - energy deposited per cm in the first 5 cm (ADC x 0.0075 MeV on DUNE; MicroBooNE
          uses its own ADC-to-MeV calibration, set by the loader)
    EF  - fraction of the ADC deposited in the first 5 cm

Hits are ordered by distance from the PFO vertex, which is used as the distance travelled.
"""
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

TRACK_SHOWER_FEATURES = ["ED", "LI", "AD"]
ELECTRON_PHOTON_FEATURES = ["NPD", "RED", "EF"]
ADC_TO_MEV = 0.0075
START_LENGTH_CM = 5.0
END_FRACTION = 0.25
MISSING = 1e30  # Pandora stores float32 max for a missing vertex


def _missing(*values):
    return any(not np.isfinite(v) or abs(v) > MISSING for v in values)


def angle_distribution(x, w):
    """AD: 2 sigma of a one-component Gaussian fitted (sklearn GaussianMixture) to the step-to-step angles."""
    dx, dw = np.diff(x), np.diff(w)
    keep = (dx != 0) | (dw != 0)
    phi = np.arctan2(dw[keep], dx[keep])
    theta = np.angle(np.exp(1j * np.diff(phi)))  # wrap to (-pi, pi]
    if len(theta) < 3:
        return np.nan
    gm = GaussianMixture(n_components=1, reg_covar=1e-6).fit(theta[:, None])
    return min(2 * np.sqrt(gm.covariances_[0, 0, 0]), np.pi)


def pfo_features(events, i):
    """Return a dict of the six variables for PFO i (NaN where one can't be computed)."""
    out = dict.fromkeys(TRACK_SHOWER_FEATURES + ELECTRON_PHOTON_FEATURES, np.nan)
    vtx3d = [events.reco_particle_vtx_3d_x[i], events.reco_particle_vtx_3d_y[i], events.reco_particle_vtx_3d_z[i]]
    if not _missing(*vtx3d):
        nu = [events.neutrino_vtx_3d_x[i], events.neutrino_vtx_3d_y[i], events.neutrino_vtx_3d_z[i]]
        out["NPD"] = np.linalg.norm(np.subtract(nu, vtx3d))
    x = np.asarray(events.reco_hits_x_w[i], dtype=float)
    if len(x) < 2:
        return out
    w = np.asarray(events.reco_hits_w[i], dtype=float)
    adc = np.asarray(events.reco_adcs_w[i], dtype=float)
    vx, vw = events.reco_particle_vtx_x[i], events.reco_particle_vtx_w[i]
    if _missing(vx, vw):  # no PFO vertex: start from the hit nearest the neutrino vertex
        k = np.argmin(np.hypot(x - events.neutrino_vtx_x[i], w - events.neutrino_vtx_w[i]))
        vx, vw = x[k], w[k]
    d = np.hypot(x - vx, w - vw)
    order = np.argsort(d, kind="stable")
    x, w, adc, d = x[order], w[order], adc[order], d[order]
    total = adc.sum()
    if total <= 0:
        return out
    out["ED"] = adc[d >= (1 - END_FRACTION) * d.max()].sum() / total
    out["LI"] = np.hypot(np.diff(x), np.diff(w)).sum() / len(x)
    out["AD"] = angle_distribution(x, w)
    near = d <= START_LENGTH_CM
    if near.any():
        extent = max(min(START_LENGTH_CM, d[near].max()), 0.3)  # >= about one wire pitch
        dqdx = adc[near].sum() / extent
        convert = getattr(events, "dqdx_to_dedx", None)
        out["RED"] = float(convert(dqdx)) if convert is not None else dqdx * ADC_TO_MEV
        out["EF"] = adc[near].sum() / total
    return out


def build_table(events, min_hits=2):
    """One row per usable PFO: the six variables, event number, number of hits, true PDG and Pandora's track flag.

    Keeps PFOs matched to an MC particle (pdg != 0) with at least `min_hits` W-view hits.
    Adds `is_track` (truth: everything except e+-, gamma) and `pandora_track`.
    """
    rows = []
    for i in range(len(events.event_number)):
        n = len(events.reco_hits_w[i])
        if events.mc_pdg[i] == 0 or n < min_hits:
            continue
        rows.append({**pfo_features(events, i), "event": int(events.event_number[i]), "n_hits": n, "pdg": int(events.mc_pdg[i]),
                     "pandora_track": int(events.is_pandora_track[i])})
    df = pd.DataFrame(rows).dropna()
    df["is_track"] = (~df["pdg"].abs().isin([11, 22])).astype(int)
    return df.reset_index(drop=True)
