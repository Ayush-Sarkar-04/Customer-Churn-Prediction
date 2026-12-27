"""Rank 90-day exposure proxies within each observation cohort."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.economic_value import rank_customers_by_economic_value


def calculate_economic_priority(df: pd.DataFrame) -> pd.DataFrame:
    """Assign percentile tiers to known exposure values. Unknowns remain unavailable."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    missing = [col for col in ["customer_id", "revenue_exposure_90d"] if col not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    result = df.copy()
    values = pd.to_numeric(result["revenue_exposure_90d"], errors="raise")
    if result["customer_id"].isna().any():
        raise ValueError("customer_id contains missing values.")
    if not np.isfinite(values.dropna()).all() or (values.dropna() < 0).any():
        raise ValueError("Exposure must be finite and nonnegative.")
    result["revenue_exposure_90d"] = values
    if "observation_date" in result:
        ranks = values.groupby(result["observation_date"], dropna=False).rank(method="average", pct=True)
    else:
        ranks = values.rank(method="average", pct=True)
    result["economic_priority_score"] = ranks * 100
    result["economic_priority_tier"] = pd.cut(
        result["economic_priority_score"],
        bins=[0, 25, 50, 75, 101],
        labels=["Low", "Medium", "High", "Critical"],
        right=False, include_lowest=True,
    ).astype("string").fillna("Unavailable")
    return result


def rank_economic_priority(df: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
    return rank_customers_by_economic_value(df, top_n=top_n)


def summarize_economic_priority(df: pd.DataFrame) -> dict:
    required = ["customer_id", "economic_priority_tier", "revenue_exposure_90d"]
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    missing = [col for col in required if col not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    values = pd.to_numeric(df["revenue_exposure_90d"], errors="raise")
    if not np.isfinite(values.dropna()).all() or (values.dropna() < 0).any():
        raise ValueError("Exposure must be finite and nonnegative.")
    counts = df["economic_priority_tier"].value_counts()
    return {
        "observation_count": len(df),
        "customer_count": int(df["customer_id"].nunique()),
        **{f"{tier.lower()}_customers": int(counts.get(tier, 0))
           for tier in ["Critical", "High", "Medium", "Low", "Unavailable"]},
        "total_revenue_exposure_90d": float(values.sum()) if values.notna().any() else None,
    }
