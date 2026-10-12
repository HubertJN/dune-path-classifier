# Data

The data files are not part of this repository. This folder is where they go.

## MicroBooNE open samples (public)

Simulated neutrino interactions overlaid on cosmic-ray data from the MicroBooNE liquid-argon TPC. They are published by the MicroBooNE Collaboration under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/):

| Sample | DOI | Used for |
|---|---|---|
| BNB νe overlay, no wire info | [10.5281/zenodo.7261921](https://doi.org/10.5281/zenodo.7261921) | electron-rich showers |
| BNB inclusive overlay, no wire info | [10.5281/zenodo.8370883](https://doi.org/10.5281/zenodo.8370883) | realistic track/shower mix |

The full files are 2–11 GB each. `scripts/fetch_microboone.py` streams just the first N events, and only the tables that are needed, over HTTP range requests:

```bash
pip install -e ".[data]"
python scripts/fetch_microboone.py --sample nue --n-events 2000
python scripts/fetch_microboone.py --sample inclusive --n-events 2000
```

This writes `data/nue_NoWire_00_first2000.h5` and `data/BNB_All_NoWire_00_first2000.h5` (about 0.5–1 GB each). Expect each fetch to take tens of minutes.

### Tables used

Full definitions are in [uboone/OpenSamples `file-content-hdf5.md`](https://github.com/uboone/OpenSamples/blob/main/file-content-hdf5.md). Every table also has `event_id` and an `event_id.seq_cnt` index, which groups its rows by event.

| Table | Columns used | Meaning |
|---|---|---|
| `hit_table` | `hit_id`, `local_plane`, `local_wire`, `local_time`, `integral` | Reconstructed hits. Plane 2 is the collection ("W") plane, `local_time` is in ticks and `integral` is the charge in ADC. |
| `pandoraHit_table` | `hit_id`, `pfp_id`, `slice_id` | The Pandora PFO and slice of each hit (rows line up with `hit_table`). |
| `pandoraPfp_table` | `pfp_id`, `pfp_pdg`, `trkshr_score`, `vtx`, `vtx_wire_pos` | Pandora PFOs: 13 = track and 11 = shower, the track/shower score (> 0.5 = track), and the start point. |
| `pandoraPrimary_table` | `slice_id`, `nu_score`, `vtx`, `vtx_wire_pos` | Slice-level neutrino score and reconstructed neutrino vertex. |
| `edep_table` | `hit_id`, `g4_id`, `energy_fraction` | True particle contributions to each hit. |
| `particle_table` | `g4_id`, `g4_pdg` | True (Geant4) particles. |
| `event_table` | `nu_vtx_corr`, `nu_vtx_wire_pos` | True neutrino vertex, corrected for detector effects. |

### Conversions (`track_shower_classifier.io.microboone`)

- **Drift coordinate:** x = (time − 800 ticks) × 0.0548965 cm/tick, from `microboone_utils.tpcTimeToX` in OpenSamples.
- **Wire coordinate:** wire number × 0.3 cm, the collection-plane pitch.
- **Energy:** collection-plane calibration from MicroBooNE, *JINST* 15 P03022 (2020), [arXiv:1907.11736](https://arxiv.org/abs/1907.11736). It uses C_cal = 5.077 × 10⁻³ ADC/e⁻ (the simulation value), W_ion = 23.6 eV and the recombination factor of a minimum-ionising particle from the paper's modified box model (R ≈ 0.63). Together these give about 7.3 × 10⁻³ MeV/ADC, close to the DUNE sample's 7.5 × 10⁻³. The conversion is linear because RED sums overlapping charge near the shower start, where a per-track recombination correction doesn't apply. The paper's position-dependent dQ/dx corrections are not applied either, so RED in MeV/cm is approximate.

### Selection and truth

- **Neutrino slice:** only PFOs in the slice with the highest `nu_score` are used, so cosmic-ray PFOs are excluded.
- **Truth matching:** each hit is assigned to the particle with the largest energy fraction in it. A PFO's best match is the particle owning most of its hits; its purity is that particle's share of the PFO's hits, and its completeness is the particle's share of all its hits in the event.
- **Pandora baseline:** `pfp_pdg` gives the decision and `trkshr_score` gives the ROC curve.
- **No hierarchy:** the files store no PFO parent/child links, so the NChildren feature is NaN on MicroBooNE.

## DUNE simulation (not public)

`TrainingFile.root` is a simulated DUNE far-detector sample (Pandora output with Monte Carlo truth) that came with a university project starter kit. It cannot be redistributed. If you have it, put it at `data/TrainingFile.root`; the notebooks skip the DUNE sections when it's missing.
