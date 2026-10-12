"""Loader for the MicroBooNE open simulation samples (HDF5, "NoWire" format).

The samples are simulated neutrino interactions overlaid on cosmic-ray data, published
by the MicroBooNE collaboration under CC-BY 4.0:
    nue NoWire:       https://doi.org/10.5281/zenodo.7261921
    inclusive NoWire: https://doi.org/10.5281/zenodo.8370883
Table and column definitions: https://github.com/uboone/OpenSamples (file-content-hdf5.md).

`load_microboone` returns a `MicroBooNEEvents` object with the same per-PFO attribute
names as `dune.Events`, so the features, plots and classifiers work unchanged:

- Only PFOs in the neutrino slice (the slice with the highest Pandora `nu_score` in each
  event) are kept; cosmic-ray PFOs are dropped.
- Hit coordinates are in cm: drift x = (time - 800 ticks) * 0.0548965 cm/tick and wire
  coordinate = wire number * 0.3 cm (collection plane, plane 2, is the "W" view).
- Truth matching is hit-count based: each hit belongs to the particle with the largest
  energy fraction in it, a PFO's best match is the particle owning most of its hits,
  purity is that particle's share of the PFO's hits, and completeness its share of the
  particle's hits in the event (all planes). Electromagnetic showers are trees of many
  Geant4 particles, so every e+/e-/photon whose parent is also e+/e-/photon is first
  credited to the particle that started the shower (e.g. a converting photon owns the
  hits of its e+e- pair). Delta rays from muons and other tracks stay separate.
- Pandora's own decision is `is_pandora_track` (pfp_pdg == 13) with the continuous
  `pandora_track_score` (trkshr_score, > 0.5 = track).
- MicroBooNE stores no PFO hierarchy, so `reco_children_indices` is None and the
  NChildren feature is NaN.
- Charge is converted to energy linearly with the collection-plane calibration of
  MicroBooNE, JINST 15 P03022 (2020), arXiv:1907.11736: C_cal = 5.077e-3 ADC/electron
  (simulation), W_ion = 23.6 eV, and the recombination factor of a minimum-ionising
  particle (2.12 MeV/cm) from that paper's modified box model (eq. 3.1), R_MIP = 0.63.
  That gives about 7.3e-3 MeV/ADC. The box model itself isn't applied hit by hit: RED sums
  overlapping 2D-projected charge near the PFO start, where a single-track recombination
  correction doesn't hold (and its exponential diverges). The paper's position-dependent
  dQ/dx corrections are not applied either, so energies are approximate.
"""
import h5py
import numpy as np

COLLECTION_PLANE = 2
WIRE_PITCH_CM = 0.3
TIME_TO_CM = 0.0548965  # cm per tick (sampling time x drift velocity), from uboone/OpenSamples
TRIGGER_OFFSET_TICKS = 800

# Collection-plane calibration, MicroBooNE JINST 15 P03022 (arXiv:1907.11736), section 3
C_CAL_ADC_PER_ELECTRON = 5.077e-3  # simulation value; data value is 4.113e-3
W_ION_MEV = 23.6e-6
E_FIELD_KV_CM = 0.273
DENSITY_G_CM3 = 1.38
BOX_BETA = 0.212
BOX_ALPHA = 0.93

MIP_DEDX_MEV_CM = 2.12  # mean energy loss of a minimum-ionising particle in liquid argon (PDG)

TRACK_PDG, SHOWER_PDG = 13, 11


def box_recombination(dedx_mev_cm):
    """Fraction of ionisation electrons surviving recombination, modified box model (eq. 3.1)."""
    xi = BOX_BETA * np.asarray(dedx_mev_cm, dtype=float) / (DENSITY_G_CM3 * E_FIELD_KV_CM)
    return np.log(BOX_ALPHA + xi) / xi


R_MIP = float(box_recombination(MIP_DEDX_MEV_CM))
MEV_PER_ADC = W_ION_MEV / (C_CAL_ADC_PER_ELECTRON * R_MIP)


def dqdx_to_dedx(dqdx_adc_per_cm):
    """Convert collection-plane charge per cm (ADC/cm) to energy per cm (MeV/cm), linearly at MIP recombination."""
    return np.asarray(dqdx_adc_per_cm, dtype=float) * MEV_PER_ADC


def _event_index(group):
    """Per-row event index from the `event_id.seq_cnt` (event sequence number, row count) pairs."""
    seq = group["event_id.seq_cnt"][:]
    return np.repeat(seq[:, 0], seq[:, 1]).astype(np.int64)


def _col(group, name):
    """A single-valued column as a 1D array (columns are stored with shape (n, 1))."""
    data = group[name][:]
    return data[:, 0] if data.ndim == 2 and data.shape[1] == 1 else data


def _keys(ev, ids):
    return ev.astype(np.int64) << 32 | (ids.astype(np.int64) & 0xFFFFFFFF)


class MicroBooNEEvents:
    """Per-PFO arrays for the neutrino-slice PFOs of a MicroBooNE HDF5 file (see module docstring)."""

    def __init__(self, filename):
        with h5py.File(filename, "r") as f:
            self._load(f)

    def _load(self, f):
        # ---- hits and their Pandora assignment (rows of hit_table and pandoraHit_table align)
        h, ph = f["hit_table"], f["pandoraHit_table"]
        hit_ev = _event_index(h)
        hit_id = _col(h, "hit_id")
        if not np.array_equal(_col(ph, "hit_id"), hit_id):
            raise ValueError("hit_table and pandoraHit_table rows are not aligned")
        plane = _col(h, "local_plane")
        x = (_col(h, "local_time").astype(float) - TRIGGER_OFFSET_TICKS) * TIME_TO_CM
        wire = _col(h, "local_wire").astype(float) * WIRE_PITCH_CM
        adc = _col(h, "integral").astype(float)
        pfp_of_hit = _col(ph, "pfp_id")
        slice_of_hit = _col(ph, "slice_id")

        # ---- truth: each hit's dominant particle (largest energy fraction), -1 if none
        e = f["edep_table"]
        e_key = _keys(_event_index(e), _col(e, "hit_id"))
        e_g4, e_frac = _col(e, "g4_id"), _col(e, "energy_fraction")
        order = np.lexsort((e_frac, e_key))
        last = np.r_[e_key[order][1:] != e_key[order][:-1], True]
        best_key, best_g4 = e_key[order][last], e_g4[order][last]
        hit_key = _keys(hit_ev, hit_id)
        pos = np.clip(np.searchsorted(best_key, hit_key), 0, len(best_key) - 1)
        hit_g4 = np.where(best_key[pos] == hit_key, best_g4[pos], -1)

        p = f["particle_table"]
        p_ev = _event_index(p)
        part_key = _keys(p_ev, _col(p, "g4_id"))
        parent_key = _keys(p_ev, _col(p, "parent_id"))
        part_pdg = _col(p, "g4_pdg")
        part_order = np.argsort(part_key)
        part_key, parent_key, part_pdg = part_key[part_order], parent_key[part_order], part_pdg[part_order]
        # fold electromagnetic shower trees into the particle that started them
        n_part = len(part_key)
        parent_pos = np.searchsorted(part_key, parent_key)
        parent_pos = np.where((parent_pos < n_part) & (part_key[np.minimum(parent_pos, n_part - 1)] == parent_key),
                              parent_pos, -1)
        em = np.isin(np.abs(part_pdg), (11, 22))
        top = np.arange(n_part)
        for _ in range(200):
            up = parent_pos[top]
            move = em[top] & (up >= 0) & em[np.maximum(up, 0)]
            if not move.any():
                break
            top[move] = up[move]
        # remap each hit's particle to its shower ancestor
        matched_hit = hit_g4 >= 0
        pos = np.searchsorted(part_key, _keys(hit_ev[matched_hit], hit_g4[matched_hit]))
        found = (pos < n_part) & (part_key[np.minimum(pos, n_part - 1)] == _keys(hit_ev[matched_hit], hit_g4[matched_hit]))
        ancestor_g4 = (part_key[top[np.minimum(pos, n_part - 1)]] & 0xFFFFFFFF).astype(np.int64)
        hit_g4 = hit_g4.astype(np.int64)
        hit_g4[np.flatnonzero(matched_hit)[found]] = ancestor_g4[found]

        # ---- neutrino slice per event: highest nu_score
        pr = f["pandoraPrimary_table"]
        pr_ev, pr_slice, pr_score = _event_index(pr), _col(pr, "slice_id"), _col(pr, "nu_score")
        pr_vtx, pr_wpos = pr["vtx"][:], pr["vtx_wire_pos"][:]
        order = np.lexsort((pr_score, pr_ev))
        last = np.r_[pr_ev[order][1:] != pr_ev[order][:-1], True]
        nu_rows = order[last]
        nu_slice = dict(zip(pr_ev[nu_rows], pr_slice[nu_rows]))
        nu_vtx = dict(zip(pr_ev[nu_rows], pr_vtx[nu_rows]))
        nu_w = dict(zip(pr_ev[nu_rows], pr_wpos[nu_rows][:, COLLECTION_PLANE] * WIRE_PITCH_CM))

        ev_tab = f["event_table"]
        ev_idx = _event_index(ev_tab)
        true_vtx = dict(zip(ev_idx, ev_tab["nu_vtx_corr"][:]))
        true_w = dict(zip(ev_idx, ev_tab["nu_vtx_wire_pos"][:][:, COLLECTION_PLANE] * WIRE_PITCH_CM))

        # ---- group hits by (event, pfp)
        clustered = pfp_of_hit >= 0
        pfo_hit_key = _keys(hit_ev[clustered], pfp_of_hit[clustered])
        rows = np.flatnonzero(clustered)[np.argsort(pfo_hit_key, kind="stable")]
        sorted_keys = np.sort(pfo_hit_key, kind="stable")
        starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
        ends = np.r_[starts[1:], len(sorted_keys)]
        group_of = dict(zip(sorted_keys[starts], zip(starts, ends)))

        # particle hit counts per event (all planes) for completeness
        truth_key = _keys(hit_ev[hit_g4 >= 0], hit_g4[hit_g4 >= 0])
        tk, tcount = np.unique(truth_key, return_counts=True)
        particle_hits = dict(zip(tk, tcount))

        # ---- one entry per neutrino-slice PFO
        pf = f["pandoraPfp_table"]
        pf_ev, pf_id = _event_index(pf), _col(pf, "pfp_id")
        pf_pdg, pf_score = _col(pf, "pfp_pdg"), _col(pf, "trkshr_score")
        pf_vtx, pf_wpos = pf["vtx"][:], pf["vtx_wire_pos"][:]

        cols = {k: [] for k in ("event", "x_w", "w", "adc_w", "vtx", "vtx_w", "pdg", "purity",
                                "completeness", "pandora_track", "pandora_score")}
        for k in range(len(pf_id)):
            ev = pf_ev[k]
            if pf_pdg[k] not in (TRACK_PDG, SHOWER_PDG) or ev not in nu_slice:
                continue
            g = group_of.get(int(_keys(np.array([ev]), np.array([pf_id[k]]))[0]))
            if g is None:
                continue
            hit_rows = rows[g[0]:g[1]]
            # keep the PFO only if most of its hits are in the event's neutrino slice
            if np.mean(slice_of_hit[hit_rows] == nu_slice[ev]) < 0.5:
                continue
            g4 = hit_g4[hit_rows]
            matched = g4[g4 >= 0]
            if len(matched):
                ids, counts = np.unique(matched, return_counts=True)
                best = ids[np.argmax(counts)]
                pur = counts.max() / len(g4)
                comp = counts.max() / particle_hits[int(_keys(np.array([ev]), np.array([best]))[0])]
                j = np.searchsorted(part_key, _keys(np.array([ev]), np.array([best]))[0])
                pdg = int(part_pdg[j]) if j < len(part_key) and part_key[j] == _keys(np.array([ev]), np.array([best]))[0] else 0
            else:
                pur, comp, pdg = 0.0, 0.0, 0
            on_w = hit_rows[plane[hit_rows] == COLLECTION_PLANE]
            cols["event"].append(ev)
            cols["x_w"].append(x[on_w])
            cols["w"].append(wire[on_w])
            cols["adc_w"].append(adc[on_w])
            cols["vtx"].append(pf_vtx[k])
            cols["vtx_w"].append(pf_wpos[k][COLLECTION_PLANE] * WIRE_PITCH_CM)
            cols["pdg"].append(pdg)
            cols["purity"].append(pur)
            cols["completeness"].append(comp)
            cols["pandora_track"].append(int(pf_pdg[k] == TRACK_PDG))
            cols["pandora_score"].append(pf_score[k])

        events = np.array(cols["event"], dtype=np.int64)
        _, self.event_number = np.unique(events, return_inverse=True)  # sequential, as in dune.Events
        self.source_event = events

        def obj(list_):
            out = np.empty(len(list_), dtype=object)
            out[:] = list_
            return out

        self.reco_hits_x_w, self.reco_hits_w, self.reco_adcs_w = obj(cols["x_w"]), obj(cols["w"]), obj(cols["adc_w"])
        self.reco_num_hits_w = np.array([len(a) for a in cols["x_w"]])
        vtx = np.array(cols["vtx"], dtype=float).reshape(-1, 3)
        self.reco_particle_vtx_3d_x, self.reco_particle_vtx_3d_y, self.reco_particle_vtx_3d_z = vtx.T
        self.reco_particle_vtx_x = vtx[:, 0]
        self.reco_particle_vtx_w = np.array(cols["vtx_w"], dtype=float)
        nvtx = np.array([nu_vtx[e] for e in events], dtype=float).reshape(-1, 3)
        self.neutrino_vtx_3d_x, self.neutrino_vtx_3d_y, self.neutrino_vtx_3d_z = nvtx.T
        self.neutrino_vtx_x = nvtx[:, 0]
        self.neutrino_vtx_w = np.array([nu_w[e] for e in events], dtype=float)
        tvtx = np.array([true_vtx[e] for e in events], dtype=float).reshape(-1, 3)
        self.true_neutrino_vtx_3d_x, self.true_neutrino_vtx_3d_y, self.true_neutrino_vtx_3d_z = tvtx.T
        self.true_neutrino_vtx_x = tvtx[:, 0]
        self.true_neutrino_vtx_w = np.array([true_w[e] for e in events], dtype=float)
        self.mc_pdg = np.array(cols["pdg"], dtype=int)
        self.purity = np.array(cols["purity"], dtype=float)
        self.completeness = np.array(cols["completeness"], dtype=float)
        shower = np.isin(np.abs(self.mc_pdg), (11, 22))
        self.is_true_track = np.where(self.mc_pdg == 0, 1, (~shower).astype(int))
        self.is_pandora_track = np.array(cols["pandora_track"], dtype=int)
        self.pandora_track_score = np.array(cols["pandora_score"], dtype=float)
        self.reco_children_indices = None  # no PFO hierarchy in the HDF5 files
        self.dqdx_to_dedx = dqdx_to_dedx


def load_microboone(filename):
    """Load the neutrino-slice PFOs of a MicroBooNE open-sample HDF5 file."""
    return MicroBooNEEvents(filename)
