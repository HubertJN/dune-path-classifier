# DUNE track/shower and electron/photon separation (reconstruction)

Rebuilds the analysis of the report *Classification of neutrino-induced particles, and characterisation of showers at DUNE* using standard scikit-learn components.

- **Track vs shower:** ED, LI and AD (`features.py`).
- **Electron vs photon:** NPD, RED and EF (`features.py`).
- **Likelihood:** per-class quantile histograms with equal priors, `KBinsDiscretizer` + `CategoricalNB`.
- **BDT:** `HistGradientBoostingClassifier(max_iter=100, random_state=0)`. The report used AdaBoost.
- **AD Gaussian fit:** `GaussianMixture(n_components=1)`.
- **Evaluation:** stratified 5-fold `cross_val_predict`, purity from `precision_recall_curve`, per-species efficiency with binomial errors, correlation matrices from `DataFrame.corr()`.

```bash
pip install -e .
python scripts/run_analysis.py        # needs data/TrainingFile.root; writes results/
```

## Caveats

- `data/TrainingFile.root` has only 265 PFOs from 48 events (208 after the feature cuts; 51 electrons/photons). The report's quoted errors (±0.2% on 87.2%) imply tens of thousands of PFOs, so it used a larger file. The numbers here show the method working but cannot match the report, and the per-species errors are large.
- The report doesn't state its train/test split, so cross-validation is used.
- "Maximum purity" is the highest purity on the cut scan. At the extremes only a few PFOs pass the cut, so values near 100% are not reliable here.
- The data file is not redistributable and is git-ignored.
