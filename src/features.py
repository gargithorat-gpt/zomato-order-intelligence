"""Feature engineering and preprocessing shared by Part B (ETA and cancellation) and Part E (serving).

The saved pipelines start with FunctionTransformer(build_features, kw_args={"freq_counts": ...}), so the
training-set restaurant counts travel inside the pickle and the service calls exactly the same code.
"""
import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import SEED

RESTAURANTS_PATH = "data/restaurants.csv"

# Raw order columns the models may use (the serving input schema in Part E follows this list).
RAW_INPUT_COLS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]

# Distance bands (km): short <= 2, medium (2, 5], long > 5. Used as the binned feature and in error analysis.
DIST_BINS = [0, 2, 5, np.inf]
DIST_LABELS = ["short", "medium", "long"]

NUMERIC_FEATURES = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used", "hour", "is_peak",
                    "hour_sin", "hour_cos", "restaurant_freq", "dist_x_rain", "rating", "avg_prep_min", "price_tier"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

# Leakage register: every orders.csv column that is NOT a model input, with the reason.
LEAKAGE_REGISTER = [
    ("order_id", "excluded", "Row identifier; carries no information about the order and would only let a model memorise rows."),
    ("customer_id", "excluded", "Identifier with 1,800 levels; would memorise customers rather than generalise, and is personal data."),
    ("delivery_time_min", "excluded", "Target of the ETA model. For the cancel model it is only known after delivery, so it leaks the outcome."),
    ("cancelled", "excluded", "Target of the cancel model; for the ETA model it is an outcome only known after the order ends."),
    ("refund_issued", "excluded", "Recorded after the order outcome (every cancelled order is refunded): a direct leak."),
    ("prep_time_min", "excluded (not known at estimate time)",
     "The actual kitchen preparation time for this order, only known once the food is ready. At order time we use the "
     "restaurant's historical avg_prep_min (from restaurants.csv) instead."),
    ("rider_load", "kept (known at estimate time)",
     "Number of orders already assigned to the rider: the dispatch system knows this queue when the estimate is shown."),
]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(RESTAURANTS_PATH)


def build_features(df, freq_counts):
    """Order rows -> model feature frame.

    (a) join restaurants.csv, (b) hour and peak flag (19 to 21 inclusive) from order_ts, (c) cyclical hour,
    (d) restaurant_id frequency from the training-set counts (unknown id -> 0),
    (e) interaction distance x rain indicator, and a binned distance feature.
    """
    out = pd.DataFrame(index=df.index)
    for col in ["city", "items", "order_value_inr", "distance_km", "rider_load", "weather", "payment_mode", "promo_used"]:
        out[col] = df[col].values
    out = out.astype({"items": float, "order_value_inr": float, "distance_km": float, "rider_load": float,
                      "promo_used": float})
    out["weather"] = out["weather"].astype(object).where(out["weather"].notna(), np.nan)

    rest = _restaurants().set_index("restaurant_id")
    rid = df["restaurant_id"].astype(int)
    out["rating"] = rid.map(rest["rating"]).values
    out["avg_prep_min"] = rid.map(rest["avg_prep_min"]).values
    out["price_tier"] = rid.map(rest["price_tier"]).astype(float).values
    out["cuisine"] = rid.map(rest["cuisine"]).values

    hour = pd.to_datetime(df["order_ts"]).dt.hour.astype(float).values
    out["hour"] = hour
    out["is_peak"] = ((hour >= 19) & (hour <= 21)).astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    out["restaurant_freq"] = rid.map(lambda r: freq_counts.get(int(r), 0)).astype(float).values

    rain = out["weather"].map({"clear": 0.0, "rain": 1.0, "heavy_rain": 1.0})   # NaN weather stays NaN -> imputed
    out["dist_x_rain"] = out["distance_km"] * rain
    out["distance_band"] = pd.cut(out["distance_km"], bins=DIST_BINS, labels=DIST_LABELS).astype(object)
    out["distance_band"] = out["distance_band"].where(out["distance_km"].notna(), np.nan)
    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def restaurant_freq_counts(train):
    """{restaurant_id: number of training orders}. Uses no target, so computing it once on the whole
    training set is acceptable; it is never recomputed from new data."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def make_preprocessor(linear=True):
    """Imputation + scaling + one-hot, fitted on training data only (inside the pipeline).
    linear=True: OneHotEncoder(drop="first") so the design matrix with an intercept has full rank."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    ohe = (OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False) if linear
           else OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)])
    return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)])


def make_pipeline(model, freq_counts, linear=True, pipeline_cls=Pipeline, extra_steps=()):
    """build_features -> preprocessing -> [optional extra steps such as a sampler] -> model."""
    steps = [("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
             ("prep", make_preprocessor(linear))]
    steps += list(extra_steps)
    steps.append(("model", model))
    return pipeline_cls(steps)


def eta_validation_split(train):
    """The single ETA validation split (80/20 of the training set, seed 42), reused everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_names(prep):
    """Readable names of the columns produced by a fitted ColumnTransformer."""
    return [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
