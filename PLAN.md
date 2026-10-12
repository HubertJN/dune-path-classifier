# Plan

Outstanding work only: each task is removed once it's done. Goal: turn this into the **track-shower-classifier** portfolio repo, add histogram, MLE and KDE likelihood classifiers to compare against the GBDT and Pandora, and make it reproducible from public MicroBooNE data. Everything is committed locally only.

Key decisions:
- fresh public history on a local orphan branch, with the course PDFs and `TrainingFile.root` never published
- LGPL-3.0, with the author as `<YOUR NAME>`
- `src/` package, no tests or CI
- two notebooks, committed with outputs
- the report stays out of the repo; the README has a `<LINK TO FULL REPORT>` stub

## Tasks

### C. MicroBooNE loader (remaining)
- Sanity-check the inclusive sample once `data/BNB_All_NoWire_00_first2000.h5` has downloaded: load time, species, purity, event display.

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
