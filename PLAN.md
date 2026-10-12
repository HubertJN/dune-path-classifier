# Plan

Outstanding work only: each task is removed once it's done. Goal: turn this into the **track-shower-classifier** portfolio repo, add histogram, MLE and KDE likelihood classifiers to compare against the GBDT and Pandora, and make it reproducible from public MicroBooNE data. Everything is committed locally only.

Key decisions:
- fresh public history on a local orphan branch, with the course PDFs and `TrainingFile.root` never published
- LGPL-3.0, with the author as `<YOUR NAME>`
- `src/` package, no tests or CI
- two notebooks, committed with outputs
- the report stays out of the repo; the README has a `<LINK TO FULL REPORT>` stub

## Tasks

### C. MicroBooNE loader
Decisions (2026-10-12):
- Schema checked remotely: hit/pandoraHit/pandoraPfp/pandoraPrimary/particle/edep/event tables. There are no PFO parent/child links.
- **Pandora baseline:** `pandoraPfp_table.pfp_pdg` (13 = track, 11 = shower) is the decision in the tables; `trkshr_score` gives Pandora's ROC curve.
- **PFOs:** neutrino slice only (the slice with the highest `nu_score`); cosmic PFOs are excluded.
- **NChildren:** NaN on MicroBooNE, kept on DUNE. The likelihoods must cope with an all-NaN feature.
- **Truth matching:** hit-count based. Each hit is assigned to the particle with the largest energy fraction for it; the PFO's best match is the particle owning the most hits, and purity is its share of the hits. No purity cut by default (`MIN_PURITY = 0`, set deliberately), as on DUNE.
- **Events:** 2000 per sample (νe and inclusive).
- **RED units:** search for a published MicroBooNE ADC→MeV calibration and cite it; if none is found, use ADC/cm.
- **Network:** this Python lacks CA certificates, so the fetch script must use certifi's bundle.
- DUNE results stay in the public notebooks and README.
- Work through B–G autonomously, committing locally per section, and stop only if blocked.
17. Install `h5py`, then fetch about 2000 events each of the νe and inclusive samples with `scripts/fetch_microboone.py`.
18. Inspect the HDF5 schema (tables, columns, units) and write it up in `data/README.md`.
19. Map hits to the common interface:
    - W plane (collection) only
    - wire number → cm (0.3 cm pitch)
    - time → drift cm
    - integral → ADC
20. Build per-PFO hit lists, PFO and neutrino vertices, and parent/child links from the Pandora tables.
21. Truth matching: give each PFO the true particle that owns most of its hits, and set its PDG code.
22. Work out if MicroBooNe data has existing track/shower labels to use as the baseline.
23. Make the ADC-to-MeV factor and the geometry constants per-source settings, since 0.0075 MeV/ADC applies to the DUNE simulation only.
24. Sanity checks:
    - event displays of a few νe events look right
    - feature distributions behave as on the DUNE data
    - label counts are sensible

### D. Notebooks
25. `01_exploration.ipynb`:
    - data contents
    - event displays for DUNE and MicroBooNE
    - feature histograms and correlation matrix
26. `02_classification.ipynb`:
    - track/shower: GBDT and the three likelihoods vs Pandora, on DUNE (if the file is present) and on MicroBooNE inclusive data
    - fitted-distribution table and PDF overlays
    - importance
    - held-out check
27. All markdown cells describe what each section does, in the style already used. Notebooks skip the DUNE sections cleanly if `TrainingFile.root` is missing.
28. Run all notebooks in a fresh kernel and commit them with outputs.
29. Delete `project.ipynb` and `transforms.ipynb` (`transforms.ipynb` is unused starter code).

### E. README, licence, metadata
30. Save the key figures to `docs/figures/` (event display, PDF overlays, ROC, importance).
31. README:
    - one-paragraph summary and results table
    - figures
    - feature table, with a short "where the features come from" note and the `<LINK TO FULL REPORT>` stub
    - data section (course file vs MicroBooNE CC-BY attribution)
    - install and usage
    - attribution for the starter kit
32. Add `COPYING` (GPL-3.0 text) and `COPYING.LESSER` (LGPL-3.0 text), set the pyproject licence, and put `<YOUR NAME>` wherever an author is needed.
33. `.gitignore`: data, ROOT/HDF5 files, `old/`, the course PDFs, `.venv` and checkpoints. (`PLAN.md` stays tracked locally but is left out of the public branch.) Remove the `.DS_Store` files.

### F. Local commits
34. Commit work locally on `main` at the end of each section (A–E). Nothing is pushed.

### G. Public history (local only)
35. Create a local orphan branch `public` with a single commit containing only the files in the target layout (no `PLAN.md`).
36. Check that commit contains no PDFs, no ROOT/HDF5 files, nothing from `old/`, and no student number (search the whole commit for "1807834").
37. Stop there: no remote is added and nothing is pushed until you ask.

## Extensions (not part of this cleanup)
- **Electron vs photon classifier** on the MicroBooNE νe sample: PFOs truth-matched to e± or γ, with GBDT and the three likelihoods on all features, plus importance and ROC. Pandora has no e/γ decision to compare against.

**Data caveat (e/γ):** `TrainingFile.root` has only 14 electrons and 52 photons, so the e/γ classifier needs the MicroBooNE νe sample.
