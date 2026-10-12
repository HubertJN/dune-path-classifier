# Plan

Outstanding work only: each task is removed once it's done. Goal: turn this into the **track-shower-classifier** portfolio repo, add histogram, MLE and KDE likelihood classifiers to compare against the GBDT and Pandora, and make it reproducible from public MicroBooNE data. Everything is committed locally only.

Key decisions:
- fresh public history on a local orphan branch, with the course PDFs and `TrainingFile.root` never published
- LGPL-3.0, with the author as `<YOUR NAME>`
- `src/` package, no tests or CI
- two notebooks, committed with outputs
- the report stays out of the repo; the README has a `<LINK TO FULL REPORT>` stub

## Tasks

### Before publishing (needs a decision from you)
- An earlier `main` (commit d9ded76) was pushed to `origin` (github.com/HubertJN/dune-path-classifier). Its history contains the course PDFs, `TrainingFile.root`/`TrainingFile.old.root` and `python_scrtp.txt`. Make that GitHub repo private or delete it before publishing; force-pushing a new history doesn't remove old commits from forks or caches.
- The local branch `public` (commit 8115008) is the clean single-commit version to publish, preferably to a new repo named `track-shower-classifier`.
- Fill in `<YOUR NAME>` (README, pyproject) and `<LINK TO FULL REPORT>` (README) first.

## Extensions (not part of this cleanup)
- **Electron vs photon classifier** on the MicroBooNE νe sample: PFOs truth-matched to e± or γ, with GBDT and the three likelihoods on all features, plus importance and ROC. Pandora has no e/γ decision to compare against.

**Data caveat (e/γ):** `TrainingFile.root` has only 14 electrons and 52 photons, so the e/γ classifier needs the MicroBooNE νe sample.
