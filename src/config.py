"""Shared constants. Every path is relative to the repository root (run scripts from there)."""
SEED = 42

DATA = "data"
REPORTS = "reports"
MODELS = "models"

RAW_ORDERS = f"{DATA}/orders.csv"
TRAIN = f"{DATA}/train.csv"
TEST = f"{DATA}/test.csv"
TRAIN_IMPUTED = f"{DATA}/train_imputed.csv"
TEST_IMPUTED = f"{DATA}/test_imputed.csv"

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]
