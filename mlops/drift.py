"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI).

Run from the repository root:  PYTHONPATH=. python mlops/drift.py
Reference = data/train.csv. Compared with (a) data/test.csv and (b) a shifted copy of the test set.
PSI flags: < 0.1 no drift, 0.1 to 0.2 monitor, > 0.2 significant drift.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import SEED
from src.features import NUMERIC_FEATURES

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
EPS = 1e-4


def psi_from_shares(expected, actual):
    expected = np.where(expected == 0, EPS, expected)
    actual = np.where(actual == 0, EPS, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_numeric(ref, cur, bins=10):
    """Edges = reference quantiles; duplicate edges dropped; outer edges open. Returns (psi, bins used)."""
    ref, cur = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0, 1
    edges[0], edges[-1] = -np.inf, np.inf
    n_bins = len(edges) - 1
    if n_bins == 1:
        return 0.0, 1  # a single bin: both shares are 1, PSI is 0 by definition
    e = np.histogram(ref, edges)[0] / len(ref)
    a = np.histogram(cur, edges)[0] / len(cur)
    return psi_from_shares(e, a), n_bins


def psi_categorical(ref, cur, categories=("clear", "rain", "heavy_rain", "missing")):
    r = ref.fillna("missing").value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    c = cur.fillna("missing").value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    return psi_from_shares(r, c)


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(ref, cur, model_inputs=("items", "order_value_inr", "distance_km", "rider_load", "promo_used")):
    rows = []
    for c in NUMERIC_INPUTS:
        psi, nb = psi_numeric(ref[c], cur[c])
        ks = ks_2samp(ref[c].dropna(), cur[c].dropna())
        rows.append({"feature": c, "role": "model feature" if c in model_inputs else "not a model feature",
                     "bins used": nb, "KS statistic": ks.statistic, "KS p-value": ks.pvalue, "PSI": psi, "flag": flag(psi)})
    psi_w = psi_categorical(ref["weather"], cur["weather"])
    rows.append({"feature": "weather", "role": "model feature", "bins used": 4, "KS statistic": np.nan,
                 "KS p-value": np.nan, "PSI": psi_w, "flag": flag(psi_w)})
    return pd.DataFrame(rows)


def shifted_copy(test, seed=SEED):
    """distance_km + 4, and relabel rows of every other weather value (missing included) as heavy_rain until
    heavy_rain is exactly 25 percent of the rows (rounded to the nearest whole row)."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    others = s.index[s["weather"] != "heavy_rain"]           # NaN != "heavy_rain" is True, so missing is included
    need = target - int((s["weather"] == "heavy_rain").sum())
    pick = np.random.default_rng(seed).choice(others, size=need, replace=False)
    s.loc[pick, "weather"] = "heavy_rain"
    assert int((s["weather"] == "heavy_rain").sum()) == target
    return s, need, target


if __name__ == "__main__":
    ref, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    shifted, need, target = shifted_copy(test)
    print(f"weather missing: train {ref.weather.isna().sum()} of {len(ref)}, test {test.weather.isna().sum()} of {len(test)}")
    print(f"shifted copy: {need} rows relabelled to reach {target} heavy_rain rows")
    pd.set_option("display.width", 200)
    print("(a) train vs test\n", drift_table(ref, test).to_string(index=False))
    print("(b) train vs shifted test\n", drift_table(ref, shifted).to_string(index=False))
