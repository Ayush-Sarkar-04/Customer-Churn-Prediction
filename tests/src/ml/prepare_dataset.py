import csv
import os

import pandas as pd

from config import TRAINING_DATA_DIR


DEFAULT_DATASET_PATH = TRAINING_DATA_DIR / "customer_features.csv"
TARGET_COLUMN = "churn"

DATASET_COLUMNS = [
    "customer_id",
    "observation_date",
    "customer_tenure",
    "recency",
    "frequency",
    "monetary",
    "average_bill",
    "average_purchase_gap",
    "campaigns_sent",
    "campaigns_delivered",
    "campaigns_clicked",
    "campaigns_redeemed",
    "previous_redemptions",
    "delivery_rate",
    "click_rate",
    "redemption_rate",
    "campaigns_since_last_purchase",
    "future_90d_purchases",
    "churn",
]

# Older versions of the dataset omitted this label from the header.
# Support those files without modifying them.
LEGACY_HEADER_WITH_MISSING_CAMPAIGNS_REDEEMED = [
    name for name in DATASET_COLUMNS if name != "campaigns_redeemed"
]

# Click and delivery outcomes have no event timestamps in the source schema.
# Keep them for descriptive analytics, outside the historical model features.
FEATURE_COLUMNS = [
    "customer_tenure", "recency", "frequency", "monetary",
    "average_bill", "average_purchase_gap", "campaigns_sent",
    "previous_redemptions", "campaigns_since_last_purchase",
]


def _validate_csv_width(path):
    """Validate row widths and accepted header without changing the source."""
    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("ML dataset is empty") from None

        canonical_header = header == DATASET_COLUMNS
        known_legacy_header = (
            header == LEGACY_HEADER_WITH_MISSING_CAMPAIGNS_REDEEMED
        )
        if not canonical_header and not known_legacy_header:
            raise ValueError(
                "Unexpected ML dataset header. Expected the canonical 19-column "
                "schema or the known header missing 'campaigns_redeemed'. "
                "The source CSV was not modified."
            )

        expected_width = len(DATASET_COLUMNS)
        for row_number, row in enumerate(reader, start=2):
            if len(row) != expected_width:
                raise ValueError(
                    f"Malformed ML dataset: row {row_number} has {len(row)} "
                    f"fields; expected {expected_width}. The source CSV was "
                    "not modified."
                )

        return header


def load_ml_dataset(path=DEFAULT_DATASET_PATH):
    """Load the training data; source file is never rewritten."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"ML dataset not found: {path}")

    header = _validate_csv_width(path)
    if header == LEGACY_HEADER_WITH_MISSING_CAMPAIGNS_REDEEMED:
        df = pd.read_csv(
            path,
            header=0,
            names=DATASET_COLUMNS,
            encoding="utf-8-sig",
        )
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")

    if df.empty:
        raise ValueError("ML dataset is empty")
    if TARGET_COLUMN not in df.columns:
        raise ValueError("ML dataset is missing the churn target")
    return df


def prepare_features(df):
    """Validate inference features without requiring labels or losing row identity."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    missing = [column for column in FEATURE_COLUMNS if column not in df]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    import numpy as np
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Model features contain missing or non-finite numeric values")
    return X


def prepare_ml_dataset(df):
    X = prepare_features(df)
    if TARGET_COLUMN not in df:
        raise ValueError("Missing required column: churn")
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if not y.isin([0, 1]).all():
        raise ValueError("Churn target must contain only binary values 0 and 1")
    return X, y.astype(int)


def load_and_prepare_ml_dataset(path=DEFAULT_DATASET_PATH):
    return prepare_ml_dataset(load_ml_dataset(path))
