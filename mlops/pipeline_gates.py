"""Release gates: data quality, model quality and output sanity. Exits with a non-zero status if any gate fails.

Run from the repository root:
    PYTHONPATH=. python mlops/pipeline_gates.py                         # normal run on data/train.csv
    PYTHONPATH=. python mlops/pipeline_gates.py --train some_copy.csv   # e.g. a deliberately broken copy
    PYTHONPATH=. python mlops/pipeline_gates.py --min-minority-share 0.03
The minority-share threshold is configurable because a naturally rare event (cancellations are about 6.5 percent)
would make a fixed 5 percent rule fail as soon as the cancel rate drifts down, even though the data are healthy.
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error
from sklearn.pipeline import Pipeline

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features


def gate(name, checks):
    """checks: list of (passed: bool, description). Returns (passed, reasons)."""
    reasons = [f"{'PASS' if ok else 'FAIL'}: {desc}" for ok, desc in checks]
    return all(ok for ok, _ in checks), reasons


def data_quality_gate(train, eta_pipe, cancel_pipe, min_minority_share):
    checks = []
    for name, pipe in [("eta", eta_pipe), ("cancel", cancel_pipe)]:
        prep = Pipeline(pipe.steps[:2])  # build_features + fitted ColumnTransformer (imputation inside)
        X = prep.transform(train)
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
        expected = len(pipe.named_steps["prep"].get_feature_names_out())
        checks.append((not np.isnan(X).any(), f"{name}: no missing values after the pipeline's imputation"))
        checks.append((X.shape[1] == expected, f"{name}: feature count {X.shape[1]} == expected {expected}"))
    feats = build_features(train, cancel_pipe.steps[0][1].kw_args["freq_counts"])
    constant = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if feats[c].nunique(dropna=True) <= 1]
    checks.append((not constant, f"no constant feature (constant: {constant or 'none'})"))
    y = train["cancelled"]
    checks.append((set(y.unique()) <= {0, 1} and y.nunique() == 2, f"cancelled is binary 0/1 (values {sorted(int(v) for v in y.unique())})"))
    share = float(min(y.mean(), 1 - y.mean()))
    checks.append((share >= min_minority_share, f"minority-class share {share:.4f} >= {min_minority_share}"))
    return gate("data-quality gate", checks)


def model_gate(test, eta_pipe, cancel_pipe, baseline_mean):
    eta_rmse = float(np.sqrt(mean_squared_error(test.delivery_time_min, eta_pipe.predict(test))))
    base_rmse = float(np.sqrt(mean_squared_error(test.delivery_time_min, np.full(len(test), baseline_mean))))
    proba = cancel_pipe.predict_proba(test)[:, 1]
    pr_auc = float(average_precision_score(test.cancelled, proba))
    pos = float(test.cancelled.mean())
    return gate("model gate", [
        (eta_rmse <= 0.7 * base_rmse, f"ETA test RMSE {eta_rmse:.3f} at least 30% below baseline {base_rmse:.3f} "
                                      f"(limit {0.7 * base_rmse:.3f})"),
        (pr_auc >= 2 * pos, f"cancel PR-AUC {pr_auc:.4f} >= 2 x positive rate {pos:.4f} = {2 * pos:.4f}"),
        (not np.isnan(proba).any(), "predicted probabilities contain no NaN"),
    ]), proba


def output_gate(test, eta_pipe, proba, threshold):
    labels = (proba >= threshold).astype(int)
    eta = eta_pipe.predict(test)
    return gate("output gate", [
        (set(np.unique(labels)) <= {0, 1}, f"cancel-risk labels only 0 or 1 (found {sorted(np.unique(labels).tolist())})"),
        (bool((eta > 0).all()), f"ETA predictions all positive (min {eta.min():.2f})"),
    ])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority-share", type=float, default=0.05)
    args = ap.parse_args(argv)
    train, test = pd.read_csv(args.train), pd.read_csv(args.test)
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]

    results = [("data-quality gate",) + data_quality_gate(train, eta_pipe, cancel_pipe, args.min_minority_share)]
    (ok_m, reasons_m), proba = model_gate(test, eta_pipe, cancel_pipe, pd.read_csv("data/train.csv").delivery_time_min.mean())
    results.append(("model gate", ok_m, reasons_m))
    results.append(("output gate",) + output_gate(test, eta_pipe, proba, threshold))
    print(f"release gates on train={args.train} test={args.test}")
    for name, ok, reasons in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        for r in reasons:
            print("    " + r)
    all_ok = all(ok for _, ok, _ in results)
    print("RESULT:", "ALL GATES PASSED" if all_ok else "RELEASE BLOCKED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
