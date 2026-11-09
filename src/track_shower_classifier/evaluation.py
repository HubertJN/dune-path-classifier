"""Purity curves, per-species efficiencies and binomial errors."""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def binomial_error(k, n):
    """Binomial standard error of an efficiency k/n."""
    p = k / n
    return np.sqrt(p * (1 - p) / n)


def species_table(df, correct, names):
    """Efficiency (%) +- binomial error per |PDG| species, plus an overall row.

    `df` has a `pdg` column, `correct` is a boolean array, `names` maps |PDG| to a label.
    """
    g = pd.Series(correct, index=df.index).groupby(df["pdg"].abs())
    t = g.agg(["sum", "count"])
    t["Efficiency [%]"] = 100 * t["sum"] / t["count"]
    t["Error [%]"] = 100 * binomial_error(t["sum"], t["count"])
    t.index = [names.get(p, str(p)) for p in t.index]
    t.loc["Overall"] = [correct.sum(), len(correct), 100 * correct.mean(),
                        100 * binomial_error(correct.sum(), len(correct))]
    return t.drop(columns=["sum"]).rename(columns={"count": "PFOs"})


def max_purities(y, score, min_recall=0.1):
    """Maximum purity of class 1 (score cut upwards) and class 0 (score cut downwards).

    Purity = true positives / (true positives + false positives), i.e. sklearn's precision.
    Cuts that keep less than `min_recall` of the class are ignored, since purity at the
    extreme tail rests on a handful of PFOs.
    """
    out = []
    for target, s in ((y, score), (1 - y, -score)):
        p, r, _ = precision_recall_curve(target, s)
        out.append(p[:-1][r[:-1] >= min_recall].max())
    return out[0], out[1]
