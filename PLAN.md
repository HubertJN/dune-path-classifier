# Plan

Outstanding work only: each task is removed once it's done. Goal: turn this into the **track-shower-classifier** portfolio repo, add histogram, MLE and KDE likelihood classifiers to compare against the GBDT and Pandora, and make it reproducible from public MicroBooNE data. Everything is committed locally only.

Key decisions:
- fresh public history on a local orphan branch, with the course PDFs and `TrainingFile.root` never published
- LGPL-3.0, with the author as `<YOUR NAME>`
- `src/` package, no tests or CI
- two notebooks, committed with outputs
- the report stays out of the repo; the README has a `<LINK TO FULL REPORT>` stub

## Tasks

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
