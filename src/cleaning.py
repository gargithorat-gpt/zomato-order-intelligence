"""Part A cleaning, outlier flagging and train-only imputation for orders.csv."""
import numpy as np
import pandas as pd

from src.config import CITIES, MISSING_COLS, NUMERIC_IMPUTE_COLS, RAW_ORDERS


def load_raw_orders(path=RAW_ORDERS):
    """Load the dirty file so that the text "NA" stays text until cleaning step 2.

    With pandas defaults, "NA" would already become NaN at load time and cleaning step 2
    would have nothing to do. Genuinely empty cells are still read as missing.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _missing_cells(df):
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, df):
    log.append({"step": step, "rows": len(df), "missing_cells": _missing_cells(df)})


def parse_order_ts(s):
    """Parse the two timestamp formats, each with its own explicit format string.

    A single pd.to_datetime call is unsafe here: without a format it raises, with
    format="mixed" day-first strings whose day <= 12 are read month-first, and with
    dayfirst=True year-first strings get their day and month swapped (pandas 3.x).
    """
    s = s.astype(str).str.strip()
    year_first = s.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    day_first = s.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[year_first] = pd.to_datetime(s[year_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def parse_order_value(s):
    """Turn values such as 'INR 1,240' or '1240.0' into floats."""
    cleaned = s.astype(str).str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="raise").astype(float)


def clean_orders(df):
    """Apply the four cleaning steps in order. Returns (clean_df, log) where log is a list
    of {step, rows, missing_cells} dicts (missing cells summed over the four columns that
    carry missing values: distance_km, prep_time_min, rider_load, weather)."""
    log = []
    df = df.copy()
    _log(log, "raw", df)

    # Cleaning step 1: exact duplicate rows, keep the first occurrence.
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "1 remove exact duplicates", df)

    # Cleaning step 2: standardise strings.
    for col in ["city", "weather", "payment_mode"]:
        df[col] = df[col].astype(str).str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].str.lower().replace({"na": np.nan})
    df["payment_mode"] = df["payment_mode"].str.lower()
    _log(log, "2 standardise strings (text NA -> missing)", df)

    # Cleaning step 3: correct types.
    df["order_value_inr"] = parse_order_value(df["order_value_inr"])
    df["order_ts"] = parse_order_ts(df["order_ts"])
    for col in ["distance_km", "prep_time_min", "rider_load"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    for col in ["order_id", "customer_id", "restaurant_id", "items", "promo_used", "cancelled", "refund_issued"]:
        df[col] = df[col].astype(int)
    _log(log, "3 correct types (value to float, two date formats)", df)

    # Cleaning step 4: impossible values. NaN distances are kept (missing, not impossible).
    impossible = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~impossible].reset_index(drop=True)
    _log(log, "4 remove impossible values (items 0, distance < 0)", df)
    return df, log


def check_clean(df):
    """Assertions that fail loudly if cleaning went wrong."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    lo, hi = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
    assert df["order_ts"].between(lo, hi).all(), "timestamp outside 2026-01-01 .. 2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    assert set(df["weather"].dropna().unique()) <= {"clear", "rain", "heavy_rain"}


def iqr_fences(train, col="order_value_inr"):
    """Tukey fences learned from the training set only."""
    q1, q3 = train[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(train, test, col="order_value_inr"):
    """Add is_value_outlier (1 outside the train IQR fences) to both sets. Rows are kept."""
    lo, hi = iqr_fences(train, col)
    out = []
    for df in (train, test):
        df = df.copy()
        df["is_value_outlier"] = ((df[col] < lo) | (df[col] > hi)).astype(int)
        out.append(df)
    return out[0], out[1], (lo, hi)


def impute_train_test(train, test):
    """Medians (numeric) and the mode (weather) are learned on the training set only."""
    fill = {c: float(train[c].median()) for c in NUMERIC_IMPUTE_COLS}
    fill["weather"] = train["weather"].mode().iloc[0]
    tr, te = train.fillna(fill), test.fillna(fill)
    assert tr.isna().sum().sum() == 0 and te.isna().sum().sum() == 0, "missing values after imputation"
    return tr, te, fill
