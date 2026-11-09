# Track/shower and electron/photon separation (reconstruction of the DUNE report)

Rebuilds the analysis of the report *Classification of neutrino-induced particles, and characterisation of showers at DUNE* using standard scikit-learn components. The report's DUNE file is no longer available, so this runs on the public MicroBooNE open samples (see `data/README.md`).

- **Track vs shower:** ED, LI and AD (`features.py`).
- **Electron vs photon:** NPD, RED and EF (`features.py`).
- **Likelihood:** per-class quantile histograms with equal priors, `KBinsDiscretizer` + `CategoricalNB`.
- **BDT:** `HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=0)`. The report used AdaBoost.
- **AD Gaussian fit:** `GaussianMixture(n_components=1)`.
- **Evaluation:** stratified 5-fold `cross_val_predict`, purity from `precision_recall_curve`, per-species efficiency with binomial errors, correlation matrices from `DataFrame.corr()`.

```bash
pip install -e ".[data]"
python scripts/fetch_microboone.py --sample nue --n-events 2000
python scripts/fetch_microboone.py --sample inclusive --n-events 2000
python scripts/run_analysis.py --dataset nue        # or inclusive; writes results/<dataset>/
```

## Results (5-fold cross-validated, binomial errors)

| Sample | Task | PFOs (0 / 1) | BDT | Likelihood | Report (BDT) |
|---|---|---|---|---|---|
| νe | track/shower | 3754 (2206 / 1548) | 77.5 ± 0.7% | 77.5 ± 0.7% | 87.2 ± 0.2% |
| νe | electron/photon | 2206 (1803 / 403) | 77.8 ± 0.9% | 66.6 ± 1.0% | 70.1 ± 0.5% |
| inclusive | track/shower | 1146 (194 / 952) | 85.0 ± 1.1% | 79.8 ± 1.2% | 87.2 ± 0.2% |
| inclusive | electron/photon | 194 (50 / 144) | 68.6 ± 3.3% | 54.1 ± 3.6% | 70.1 ± 0.5% |

Pandora's own track/shower decision scores 83.8% (νe) and 91.9% (inclusive). Full per-species tables, correlation matrices and figures are in `results/`.

## Caveats

- **Different data, different numbers.** MicroBooNE has a different detector response, reconstruction and truth matching from the report's DUNE simulation, so the figures above are not expected to match the report's. The ranking (BDT above likelihood) is reproduced; the absolute values are not comparable.
- **Overall efficiency is count-weighted.** The νe electron/photon sample has about 4x more electrons than photons, so "overall" tracks the electron efficiency (BDT: electron 82.8%, photon 55.6%). The BDT is class-balanced and the likelihood has equal priors to keep the comparison fair. The inclusive sample has very few electrons and photons, so its electron/photon numbers are noisy.
- **Truth labels:** shower = e±, γ; track = everything else. MicroBooNE has no muons to speak of in the νe sample (11 PFOs).
- The report doesn't state its train/test split, so cross-validation is used.
- "Maximum purity" ignores cuts that keep under 10% of the class, since the extreme tail rests on a handful of PFOs.
- No PFO hierarchy is stored in the MicroBooNE files; none of the report's six variables needs it.
