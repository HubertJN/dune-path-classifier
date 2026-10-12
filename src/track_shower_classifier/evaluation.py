"""Compares track/shower classifiers with Pandora's own decision.

Labels: 1 = track, 0 = shower. Errors on rates are binomial.
"""
import numpy as np

from .plotting import particle_name


def _rate(k, n):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    return p, np.sqrt(p * (1 - p) / n)


def summary(y_true, pred):
    """Accuracy plus efficiency and purity for tracks and showers, as {metric: (value, error)}."""
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    out = {"Accuracy": _rate(np.sum(pred == y_true), len(y_true))}
    for cls, name in ((1, "Track"), (0, "Shower")):
        out[f"{name} efficiency"] = _rate(np.sum((pred == cls) & (y_true == cls)), np.sum(y_true == cls))
        out[f"{name} purity"] = _rate(np.sum((pred == cls) & (y_true == cls)), np.sum(pred == cls))
    return out


def species_efficiency(y_true, pred, pdg):
    """Fraction of each true particle species classified correctly, as {name: (value, error, count)}."""
    y_true, pred, pdg = np.asarray(y_true), np.asarray(pred), np.abs(np.asarray(pdg))
    out = {}
    for code in np.unique(pdg):
        sel = pdg == code
        value, err = _rate(np.sum(pred[sel] == y_true[sel]), sel.sum())
        out[particle_name(code)] = (value, err, int(sel.sum()))
    return out


def _fmt(value, err):
    return "   n/a        " if np.isnan(value) else f"{100 * value:5.1f} ± {100 * err:4.1f}%"


def compare_to_pandora(y_true, model_pred, pandora_pred, pdg, model_name="Model"):
    """Print a side-by-side comparison of the model and Pandora on the same PFOs.

    Also counts the PFOs where exactly one of the two is right, which is the
    fairest single number on a small sample (McNemar-style).
    Returns {"model": summary, "pandora": summary}.
    """
    y_true = np.asarray(y_true)
    model_pred, pandora_pred = np.asarray(model_pred), np.asarray(pandora_pred)
    m, p = summary(y_true, model_pred), summary(y_true, pandora_pred)

    print(f"{len(y_true)} PFOs: {np.sum(y_true == 1)} tracks, {np.sum(y_true == 0)} showers\n")
    print(f"{'':20s}{model_name:>16s}{'Pandora':>16s}")
    for key in m:
        print(f"{key:20s}{_fmt(*m[key]):>16s}{_fmt(*p[key]):>16s}")

    print(f"\n{'Efficiency by species':20s}")
    ms, ps = species_efficiency(y_true, model_pred, pdg), species_efficiency(y_true, pandora_pred, pdg)
    for name in ms:
        print(f"  {name + f' ({ms[name][2]})':18s}{_fmt(*ms[name][:2]):>16s}{_fmt(*ps[name][:2]):>16s}")

    model_ok, pandora_ok = model_pred == y_true, pandora_pred == y_true
    print(f"\nOnly {model_name} right: {np.sum(model_ok & ~pandora_ok)}   "
          f"only Pandora right: {np.sum(~model_ok & pandora_ok)}   "
          f"both right: {np.sum(model_ok & pandora_ok)}   both wrong: {np.sum(~model_ok & ~pandora_ok)}")
    return {"model": m, "pandora": p}


def compare_models(y_true, preds, pdg, baseline="Pandora"):
    """Print accuracy, efficiency and purity for several classifiers on the same PFOs.

    `preds` is {name: 0/1 predictions}, with the baseline (e.g. Pandora) among them.
    Also prints efficiency per particle species and, for each model, the number of
    PFOs where only it or only the baseline is right. Returns {name: summary}.
    """
    y_true = np.asarray(y_true)
    preds = {k: np.asarray(v) for k, v in preds.items()}
    names = list(preds)
    width = max(14, max(len(n) for n in names) + 2)
    summaries = {n: summary(y_true, p) for n, p in preds.items()}

    print(f"{len(y_true)} PFOs: {np.sum(y_true == 1)} tracks, {np.sum(y_true == 0)} showers\n")
    print(f"{'':20s}" + "".join(f"{n:>{width}s}" for n in names))
    for key in summaries[names[0]]:
        print(f"{key:20s}" + "".join(f"{_fmt(*summaries[n][key]):>{width}s}" for n in names))

    print("\nEfficiency by species")
    species = {n: species_efficiency(y_true, p, pdg) for n, p in preds.items()}
    for sp in species[names[0]]:
        label = f"{sp} ({species[names[0]][sp][2]})"
        print(f"  {label:18s}" + "".join(f"{_fmt(*species[n][sp][:2]):>{width}s}" for n in names))

    if baseline in preds:
        base_ok = preds[baseline] == y_true
        print(f"\nHead-to-head with {baseline} (PFOs where only one of the two is right):")
        for n in names:
            if n == baseline:
                continue
            ok = preds[n] == y_true
            print(f"  {n:22s} only {n} right: {np.sum(ok & ~base_ok):4d}   only {baseline} right: {np.sum(~ok & base_ok):4d}")
    return summaries


def fold_table(cv_results, y, baseline_pred, baseline="Pandora"):
    """Mean ± std of fold accuracy for several repeated_cv results, scored on the same folds as the baseline.

    All results must come from repeated_cv with the same splits (same random_state, n_splits, n_repeats).
    """
    y, baseline_pred = np.asarray(y), np.asarray(baseline_pred)
    folds = next(iter(cv_results.values()))["folds"]
    base = np.array([np.mean(baseline_pred[t] == y[t]) for t in folds])
    print(f"Accuracy over {len(folds)} folds of ~{len(folds[0])} PFOs (mean ± std across folds):")
    print(f"  {baseline:22s}{100 * base.mean():5.1f} ± {100 * base.std():4.1f}%")
    for name, res in cv_results.items():
        diff = res["accuracy"] - base
        print(f"  {name:22s}{100 * res['accuracy'].mean():5.1f} ± {100 * res['accuracy'].std():4.1f}%   "
              f"vs {baseline}: {100 * diff.mean():+5.1f} ± {100 * diff.std():4.1f}% "
              f"(ahead in {np.sum(diff > 0)}, behind in {np.sum(diff < 0)} folds)")
    return base


def repeated_cv(make_model, X, y, n_splits=5, n_repeats=10, random_state=0, n_permutations=5):
    """Repeated stratified k-fold cross-validation with permutation feature importance.

    Every PFO is predicted `n_repeats` times, each time by a model that wasn't trained
    on it. Returns a dict with:
        score       - mean out-of-fold decision function per PFO (> 0 means track)
        pred        - 1/0 prediction from `score`
        folds       - list of test-index arrays, one per fold
        accuracy    - model accuracy on each fold
        importance  - (n_folds, n_features) drop in fold accuracy when each feature is shuffled
    """
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import RepeatedStratifiedKFold

    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    score_sum, score_n = np.zeros(len(y)), np.zeros(len(y))
    folds, accuracy, importance = [], [], []
    for k, (train, test) in enumerate(cv.split(X, y)):
        model = make_model().fit(X[train], y[train])
        score_sum[test] += model.decision_function(X[test])
        score_n[test] += 1
        folds.append(test)
        accuracy.append(np.mean(model.predict(X[test]) == y[test]))
        if n_permutations:
            imp = permutation_importance(model, X[test], y[test], scoring="accuracy",
                                         n_repeats=n_permutations, random_state=k)
            importance.append(imp.importances_mean)
    score = score_sum / score_n
    return {"score": score, "pred": (score > 0).astype(int), "folds": folds,
            "accuracy": np.array(accuracy), "importance": np.array(importance)}


def cross_validate_models(makers, X, y, n_splits=5, n_repeats=10, random_state=0, n_permutations=5):
    """Run repeated_cv for every model factory in `makers` ({name: callable}) on the same folds.

    Returns {name: repeated_cv result}. Prints the ROC AUC of each model's mean
    out-of-fold score as it goes.
    """
    from sklearn.metrics import roc_auc_score

    results = {}
    for name, make in makers.items():
        results[name] = repeated_cv(make, X, y, n_splits=n_splits, n_repeats=n_repeats,
                                    random_state=random_state, n_permutations=n_permutations)
        print(f"{name:14s} ROC AUC {roc_auc_score(y, results[name]['score']):.3f}")
    return results


def fold_spread(cv_result, y, pandora_pred, model_name="Model"):
    """Print the mean and spread of fold accuracy for the model and Pandora on the same folds."""
    y, pandora_pred = np.asarray(y), np.asarray(pandora_pred)
    pandora_acc = np.array([np.mean(pandora_pred[t] == y[t]) for t in cv_result["folds"]])
    diff = cv_result["accuracy"] - pandora_acc
    n = len(diff)
    print(f"Accuracy over {n} folds of ~{len(cv_result['folds'][0])} PFOs (mean ± std across folds):")
    print(f"  {model_name:10s}{100 * cv_result['accuracy'].mean():5.1f} ± {100 * cv_result['accuracy'].std():4.1f}%")
    print(f"  {'Pandora':10s}{100 * pandora_acc.mean():5.1f} ± {100 * pandora_acc.std():4.1f}%")
    print(f"  {'Difference':10s}{100 * diff.mean():+5.1f} ± {100 * diff.std():4.1f}%  "
          f"({model_name} ahead in {np.sum(diff > 0)}, behind in {np.sum(diff < 0)}, level in {np.sum(diff == 0)} folds)")
    return pandora_acc
