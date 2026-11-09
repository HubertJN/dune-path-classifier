# Track/shower and electron/photon separation (reconstruction of the DUNE report)

Rebuilds the analysis of the report *Classification of neutrino-induced particles, and characterisation of showers at DUNE* using standard scikit-learn components. The report's DUNE file is no longer available, so this runs on the public MicroBooNE open samples (see `data/README.md`).

- **Track vs shower:** ED, LI and AD (`features.py`).
- **Electron vs photon:** NPD, RED and EF (`features.py`).
- **Likelihood:** per-class quantile histograms with equal priors, `KBinsDiscretizer` + `CategoricalNB`.
- **BDT:** `HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=0)`. The report used AdaBoost.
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

| Task | PFOs (0 / 1) | BDT | Likelihood | Pandora | Report (BDT) |
|---|---|---|---|---|---|
| track/shower | 4900 (2400 / 2500) | 79.0 ± 0.6% | 79.3 ± 0.6% | 85.7% | 87.2 ± 0.2% |
| electron/photon | 2400 (1853 / 547) | 73.8 ± 0.9% | 66.0 ± 1.0% | n/a | 70.1 ± 0.5% |

Per-sample overall efficiency, species tables, correlation matrices and figures are in `results/`.

## Caveats

- **Different data, different numbers.** MicroBooNE has a different detector response, reconstruction and truth matching from the report's DUNE simulation, so the figures above are not expected to match the report's. The electron/photon BDT beats the likelihood as in the report; for track/shower the two tie here, and both are below Pandora. The absolute values are not comparable.
- **Combined sample.** νe is signal-enriched, so the combined class mix is not a physical beam mix. The two samples differ (e.g. electron/photon BDT: 75.2% on νe, 57.2% on inclusive, which has few electrons and photons), so per-sample numbers are reported too.
- **Overall efficiency is count-weighted.** Electrons outnumber photons about 3.4:1, so "overall" tracks the electron efficiency (BDT: electron 78.9%, photon 56.5%). The BDT is class-balanced and the likelihood has equal priors to keep the comparison fair.
- **Event grouping lowered the BDT.** With per-PFO folds (an earlier run) the BDT looked better than the likelihood on track/shower; grouping by event removes that leakage.
- **Truth labels:** shower = e±, γ; track = everything else.
- The report doesn't state its train/test split, so cross-validation is used.
- The combined set is about 5k PFOs against roughly 28k implied by the report's errors; more events can be fetched with `--n-events`.
- "Maximum purity" ignores cuts that keep under 10% of the class, since the extreme tail rests on a handful of PFOs.
- No PFO hierarchy is stored in the MicroBooNE files; none of the report's six variables needs it.
