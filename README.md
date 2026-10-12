# track-shower-classifier

Classifies reconstructed particles in liquid-argon time projection chambers (LArTPCs) as **track-like** (muons, pions, protons) or **shower-like** (electrons, photons). It uses hand-built topological and calorimetric features with four classifiers: a gradient-boosted decision tree and three likelihood classifiers (histogram, kernel density and maximum-likelihood fits). All are benchmarked against the track/shower decision of [Pandora](https://github.com/PandoraPFA), the pattern-recognition software used by DUNE and MicroBooNE.

It runs on two datasets: a simulated DUNE far-detector sample and the public MicroBooNE open simulation samples.

## Results

Track/shower accuracy from repeated stratified 5-fold cross-validation (10 repeats). Each PFO is scored only by models that never saw it during training. Errors are binomial.

| Dataset | PFOs (tracks / showers) | GBDT | Histogram LH | KDE LH | MLE LH | Pandora |
|---|---|---|---|---|---|---|
| MicroBooNE νe | 4098 (1697 / 2401) | **87.9 ± 0.5%** | 80.2 ± 0.6% | 80.1 ± 0.6% | 77.5 ± 0.7% | 82.7 ± 0.6% |
| MicroBooNE inclusive | 1231 (1019 / 212) | **92.4 ± 0.8%** | 87.5 ± 0.9% | 87.0 ± 1.0% | 84.1 ± 1.0% | 91.3 ± 0.8% |
| DUNE simulation | 244 (179 / 65) | **85.7 ± 2.2%** | 80.7 ± 2.5% | 81.1 ± 2.5% | 79.1 ± 2.6% | 82.8 ± 2.4% |

- **The GBDT matches or beats Pandora on every dataset.** On the shower-rich MicroBooNE νe sample it is ahead in all 50 folds (+5.1 ± 1.3%), and its ROC AUC is 0.950 against 0.885 for Pandora's own track/shower score. On the inclusive sample the gain is smaller (+1.0 ± 1.7%, ahead in 31 of 50 folds), and on the small DUNE sample it is within the noise.
- **The likelihood classifiers trail Pandora by 2.5–7%.** They treat the features as independent, but several are correlated (Pearson |r| up to 0.72: LV with NHits on MicroBooNE νe, LV with LI on DUNE), so shared information is counted more than once. The histogram and KDE PDFs do better than the parametric MLE fits.
- **LV, the local line variance, is the most useful feature** on MicroBooNE for both the GBDT and the likelihoods. It measures how far hits scatter about straight lines fitted in 5 cm slices.

<p align="center">
  <img src="docs/figures/event_microboone.png" width="32%" alt="MicroBooNE electron shower event display">
  <img src="docs/figures/roc_microboone_nue.png" width="32%" alt="Purity ROC curves on MicroBooNE nue">
  <img src="docs/figures/efficiency_microboone_nue.png" width="32%" alt="Efficiency against number of hits">
</p>

<p align="center">
  <img src="docs/figures/importance_microboone_nue.png" width="70%" alt="Permutation feature importance">
</p>

The fitted likelihood PDFs for every feature (histogram, KDE and MLE overlaid) are in [`docs/figures/pdfs_microboone_nue.png`](docs/figures/pdfs_microboone_nue.png). All plots and tables are in the notebooks.

## Features

Every feature is computed per reconstructed particle (PFO) from its hits in the collection (W) view. Hits are ordered by distance from the PFO's start point.

| Feature | Definition | Why it separates tracks and showers |
|---|---|---|
| **ED** | Fraction of the charge deposited in the last 25% of the PFO's extent | Tracks deposit more towards their end (Bragg peak); showers deposit most energy early |
| **LI** | Total distance between consecutive hits ÷ number of hits | Shower hits are more scattered |
| **AD** | Twice the width of a Gaussian fitted to the turning angles between consecutive hit-to-hit steps | Near 0 for straight tracks, approaching π for showers |
| **NPD** | Distance from the neutrino vertex to the PFO start | Photons travel before converting, leaving a gap |
| **RED** | Energy deposited per cm in the first 5 cm | A photon converts into an e⁺e⁻ pair, so it deposits about twice the charge of a single electron |
| **EF** | Fraction of the charge deposited in the first 5 cm | Energy profile at the shower start |
| **NHits** | Number of W-view hits | Size |
| **NChildren** | Number of daughter PFOs (DUNE only) | Hierarchy |
| **LV** | Median variance of hits about straight lines fitted in 5 cm slices along the PFO | Tracks are locally thin, showers locally broad; slicing makes it independent of curvature and size |

ED, LI, AD, NPD, RED and EF come from my Master's project on track/shower and electron/photon separation at DUNE; the physics behind them is written up in the [full report](<LINK TO FULL REPORT>). LV, NHits and NChildren were added here.

## Classifiers

- **GBDT**: `HistGradientBoostingClassifier` with conservative settings for small samples (`models.make_gbdt`).
- **Likelihood classifiers** (`likelihood.py`): naive Bayes, summing per-feature log-likelihood ratios. They differ only in how each one-dimensional PDF is built:
  - **Histogram**: quantile-binned histograms with smoothing, the method from the Master's report.
  - **KDE**: Gaussian kernel density estimates.
  - **MLE**: parametric distributions fitted by maximum likelihood, with the shape for each feature chosen by AIC (beta, gamma, lognormal, exponential, Poisson, geometric), plus point masses at hard bounds.
- **Pandora**: Pandora's own track/shower decision, used as the baseline.

The main results use repeated stratified 5-fold cross-validation (10 repeats): every PFO is scored only by models that never saw it during training.

## Data

| Dataset | Access | Notes |
|---|---|---|
| MicroBooNE open samples (νe and inclusive BNB overlays) | Public, CC-BY 4.0; fetch with `scripts/fetch_microboone.py` | See [`data/README.md`](data/README.md) for tables, conversions and truth matching |
| DUNE far-detector simulation (`TrainingFile.root`) | Not redistributable (university project starter kit) | Notebooks skip DUNE sections if the file is missing |

MicroBooNE data: MicroBooNE Collaboration, open samples, [10.5281/zenodo.7261921](https://doi.org/10.5281/zenodo.7261921) and [10.5281/zenodo.8370883](https://doi.org/10.5281/zenodo.8370883), CC-BY 4.0.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[data]"
python scripts/fetch_microboone.py --sample nue --n-events 2000
python scripts/fetch_microboone.py --sample inclusive --n-events 2000
jupyter lab notebooks/
```

- `notebooks/01_exploration.ipynb`: data contents, event displays, feature distributions and correlations
- `notebooks/02_classification.ipynb`: GBDT and likelihood classifiers against Pandora, fitted PDFs, feature importance

```python
from track_shower_classifier.io import load_microboone
from track_shower_classifier.features import compute_features, select_pfos
from track_shower_classifier.models import make_gbdt

events = load_microboone("data/BNB_All_NoWire_00_first2000.h5")
sel = select_pfos(events)
X, y = compute_features(events)[sel], events.is_true_track[sel]
model = make_gbdt().fit(X, y)
```

## Layout

```
src/track_shower_classifier/
    io/dune.py, io/microboone.py   loaders with a common per-PFO interface
    features.py                    the nine features and the PFO selection
    likelihood.py                  histogram, KDE and MLE likelihood classifiers
    models.py                      GBDT
    evaluation.py                  repeated CV, comparison tables, permutation importance
    plotting.py                    event displays and result plots
notebooks/                         exploration and classification notebooks
scripts/fetch_microboone.py        streams subsets of the MicroBooNE open samples
```

## Acknowledgements

The DUNE loader (`io/dune.py`) is adapted from `uproot_io.py`, part of the starter kit supplied by the project supervisors.

## Licence

[LGPL-3.0-or-later](COPYING.LESSER) (see also [COPYING](COPYING)). © `<YOUR NAME>`.
