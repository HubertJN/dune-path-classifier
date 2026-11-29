"""Run the track/shower and electron/photon analysis on the combined MicroBooNE nue + inclusive samples. Writes figures and tables to results/."""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from track_shower_classifier.classifiers import make_bdt, make_likelihood
from track_shower_classifier.evaluation import binomial_error, max_purities, species_table
from track_shower_classifier.features import ELECTRON_PHOTON_FEATURES, TRACK_SHOWER_FEATURES, build_table
from track_shower_classifier.io import load_microboone

warnings.filterwarnings("ignore", message="Bins whose width")  # AD is capped at pi, so some quantile bins collapse

SAMPLES = {"nue": "data/nue_NoWire_00_first2000.h5", "inclusive": "data/BNB_All_NoWire_00_first2000.h5"}
NAMES = {11: "Electron", 13: "Muon", 22: "Photon", 211: "Pi", 321: "K", 2212: "Proton", 2112: "Neutron", 1000010020: "Deuteron",
         1000020040: "Alpha", 1000180400: "Ar40"}
TASKS = {  # name -> (features, label column, class-0 name, class-1 name)
    "trackshower": (TRACK_SHOWER_FEATURES, "is_track", "Shower", "Track"),
    "eg": (ELECTRON_PHOTON_FEATURES, "is_photon", "Electron", "Photon"),
}


def hist2(ax, score, y, labels, xlabel, bins=30):
    for c, lab in enumerate(labels):
        ax.hist(score[y == c], bins=bins, histtype="step", density=True, label=lab)
    ax.set(xlabel=xlabel, ylabel="Density")
    ax.legend()


def purity_vs_cut(ax, y, score, labels, xlabel):
    p1, _, t1 = precision_recall_curve(y, score)
    p0, _, t0 = precision_recall_curve(1 - y, -score)
    ax.plot(t1, p1[:-1], label=f"{labels[1]} purity")
    ax.plot(-t0, p0[:-1], label=f"{labels[0]} purity")
    ax.set(xlabel=xlabel, ylabel="Purity")
    ax.legend()


def efficiency_vs_hits(ax, df, correct, bins=8):
    b = pd.qcut(df["n_hits"], bins, duplicates="drop")
    g = pd.Series(correct, index=df.index).groupby(b, observed=True).agg(["mean", "count"])
    x = df["n_hits"].groupby(b, observed=True).median()
    ax.errorbar(x, g["mean"], binomial_error(g["mean"] * g["count"], g["count"]), fmt="o-")
    ax.set(xscale="log", xlabel="Number of hits in PFO", ylabel="Efficiency")


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    tables = []
    for source, path in SAMPLES.items():
        t = build_table(load_microboone(path))
        t["source"] = source
        tables.append(t)
    df = pd.concat(tables, ignore_index=True)
    df["is_photon"] = (df["pdg"].abs() == 22).astype(int)
    df["group"] = df["source"] + "_" + df["event"].astype(str)  # PFOs of one event stay in the same fold
    df.to_csv(out / "features.csv", index=False)
    report = []
    for task, (feats, label, n0, n1) in TASKS.items():
        d = df if task == "trackshower" else df[df["pdg"].abs().isin([11, 22])].reset_index(drop=True)
        X, y = d[feats], d[label].to_numpy()
        report += [f"## {task}: {n0} (0) vs {n1} (1), {len(d)} PFOs ({(y == 0).sum()} / {(y == 1).sum()})\n",
                   "Correlation matrix\n", d[feats].corr().round(3).to_markdown(), ""]
        # stratify on label x source, and keep each event within one fold
        key = y * 2 + (d["source"] == "nue").to_numpy()
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, key, d["group"]))
        lh = cross_val_predict(make_likelihood(), X, y, cv=folds, method="predict_proba")[:, 1]
        bdt = cross_val_predict(make_bdt(), X, y, cv=folds, method="decision_function")
        for name, score, thr in [("likelihood", lh, 0.5), ("bdt", bdt, 0.0)]:
            pred = (score > thr).astype(int)
            p1, p0 = max_purities(y, score)
            report += [f"### {name}: max purity {n1} {100 * p1:.1f}%, {n0} {100 * p0:.1f}%\n",
                       species_table(d, pred == y, NAMES).round(2).to_markdown(), "",
                       "Overall by sample: " + ", ".join(f"{k} {100 * (pred == y)[(d['source'] == k).to_numpy()].mean():.1f}%"
                                                        for k in SAMPLES), ""]
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            hist2(ax[0], score, y, (n0, n1), f"{name} score")
            purity_vs_cut(ax[1], y, score, (n0, n1), f"{name} cut")
            fig.savefig(out / f"{task}_{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            if name == "bdt":
                fig, ax = plt.subplots(figsize=(5, 4))
                efficiency_vs_hits(ax, d, (pred == y))
                fig.savefig(out / f"{task}_efficiency_vs_hits.png", dpi=150, bbox_inches="tight")
                plt.close(fig)
        pandora = d["pandora_track"].to_numpy() if task == "trackshower" else None
        if pandora is not None:
            report += [f"### Pandora: {100 * (pandora == y).mean():.1f}% overall\n"]
    for col, feats in [("is_track", TRACK_SHOWER_FEATURES), ("is_photon", ELECTRON_PHOTON_FEATURES)]:
        sub = df if col == "is_track" else df[df["pdg"].abs().isin([11, 22])]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        for ax, f in zip(axes, feats):
            for c in (0, 1):
                ax.hist(sub.loc[sub[col] == c, f], bins=30, histtype="step", density=True, label=str(c))
            ax.set(xlabel=f)
        axes[0].legend(title=col)
        fig.savefig(out / f"variables_{col}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    (out / "report.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main(Path("results"))
