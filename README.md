# Track/shower and electron/photon separation

This is a redo of my Master's project on classifying neutrino-induced particles and characterising showers at DUNE, this time built from standard scikit-learn components. The DUNE simulation I used originally is no longer available, so it runs on the public MicroBooNE open samples instead (see `data/README.md`).

- **Track vs shower:** ED, LI and AD (`features.py`).
- **Electron vs photon:** NPD, RED and EF (`features.py`).
- **Likelihood:** per-class quantile histograms with equal priors, `KBinsDiscretizer` + `CategoricalNB`.
- **BDT:** `HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=0)`.
- **AD Gaussian fit:** `GaussianMixture(n_components=1)`.
- **Data:** the νe and inclusive samples are combined into one table (4900 PFOs).
- **Evaluation:** 5-fold `StratifiedGroupKFold` (stratified on label × sample, with all PFOs of an event kept in one fold) through `cross_val_predict`, purity from `precision_recall_curve`, per-species efficiency with binomial errors, correlation matrices from `DataFrame.corr()`.

```bash
pip install -e ".[data]"
python scripts/fetch_microboone.py --sample nue --n-events 2000
python scripts/fetch_microboone.py --sample inclusive --n-events 2000
python scripts/run_analysis.py        # combines both samples; writes results/
```

## Results (5-fold cross-validated, binomial errors)

| Task | PFOs (0 / 1) | BDT | Likelihood | Pandora |
|---|---|---|---|---|
| track/shower | 4900 (2400 / 2500) | 79.0 ± 0.6% | 79.3 ± 0.6% | 85.7% |
| electron/photon | 2400 (1853 / 547) | 73.8 ± 0.9% | 66.0 ± 1.0% | n/a |

Per-sample overall efficiency, species tables, correlation matrices and figures are in `results/`.
