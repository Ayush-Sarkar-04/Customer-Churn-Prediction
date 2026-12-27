"""90-day revenue exposure proxy.

This is a prioritization proxy based on a model score and extrapolated spend.
It is not an estimate of intervention impact, revenue loss, or ROI.
Historical campaign spending remains separate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_economic_value_at_risk(
    df: pd.DataFrame,
    churn_probability_column: str = "churn_probability",
    customer_value_column: str = "future_value_estimate_90d",
) -> pd.DataFrame:
    """Calculate exposure from a 90-day spend estimate, preserving unknowns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    missing = [col for col in [churn_probability_column, customer_value_column] if col not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    legacy_columns = {"net_value_at_risk", "expected_value_at_risk"} & set(df.columns)
    if legacy_columns:
        raise ValueError("Remove obsolete net-value or expected-value columns before calculating 90-day exposure.")
    result = df.copy()
    probability = pd.to_numeric(result[churn_probability_column], errors="raise")
    value = pd.to_numeric(result[customer_value_column], errors="raise")
    if probability.isna().any() or not probability.between(0, 1).all():
        raise ValueError("Churn probabilities must be between 0 and 1.")
    if ((value.dropna() < 0).any() or not np.isfinite(value.dropna()).all()):
        raise ValueError("90-day spend estimates must be finite and nonnegative.")
    result[churn_probability_column] = probability
    result[customer_value_column] = value
    result["revenue_exposure_90d"] = probability * value
    return result


def rank_customers_by_economic_value(
    df: pd.DataFrame,
    value_column: str = "revenue_exposure_90d",
    top_n: int | None = None,
) -> pd.DataFrame:
    """Rank available exposure values; unknowns stay unranked at the end."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    missing = [col for col in ["customer_id", value_column] if col not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df["customer_id"].isna().any():
        raise ValueError("Customer ID contains missing values.")
    if top_n is not None and (not isinstance(top_n, int) or top_n < 1):
        raise ValueError("top_n must be a positive integer.")
    result = df.copy()
    values = pd.to_numeric(result[value_column], errors="raise")
    if not np.isfinite(values.dropna()).all() or (values.dropna() < 0).any():
        raise ValueError("Exposure must be finite and nonnegative.")
    result[value_column] = values
    result["economic_priority_rank"] = values.rank(method="min", ascending=False).astype("Int64")
    result = result.sort_values([value_column, "customer_id"], ascending=[False, True], na_position="last")
    if top_n is not None:
        result = result.loc[result[value_column].notna()].head(top_n)
    return result.reset_index(drop=True)


def calculate_economic_value_summary(df: pd.DataFrame) -> dict:
    """Summarize known 90-day exposure and separately recorded campaign cost."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    missing = [col for col in ["revenue_exposure_90d", "historical_campaign_cost"] if col not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    exposure = pd.to_numeric(df["revenue_exposure_90d"], errors="raise")
    cost = pd.to_numeric(df["historical_campaign_cost"], errors="raise")
    if not np.isfinite(exposure.dropna()).all() or (exposure.dropna() < 0).any():
        raise ValueError("Exposure must be finite and nonnegative.")
    if cost.isna().any() or not np.isfinite(cost).all() or (cost < 0).any():
        raise ValueError("Historical campaign cost must be finite and nonnegative.")
    return {
        "customer_count": len(df),
        "customers_with_exposure": int(exposure.notna().sum()),
        "customers_without_exposure": int(exposure.isna().sum()),
        "total_revenue_exposure_90d": float(exposure.sum()) if exposure.notna().any() else None,
        "average_revenue_exposure_90d": float(exposure.mean()) if exposure.notna().any() else None,
        "historical_campaign_cost": float(cost.sum()),
    }
