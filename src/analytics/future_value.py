"""Recency-aware customer value estimates for churn economics.

All calculations are relative to a customer's observation date and exclude
transactions after that date. Estimates are descriptive extrapolations from
historical spend, not predictive lifetime value or causal estimates of revenue
saved by retention activity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.data.dates import parse_project_dates


REQUIRED_TRANSACTION_COLUMNS = {"customer_id", "transaction_date", "bill_amount"}
REQUIRED_OBSERVATION_COLUMNS = {"customer_id", "observation_date"}
WINDOW_DAYS = (90, 180, 365)


def _validate_frame(df: pd.DataFrame, required: set[str], name: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _prepare_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    _validate_frame(transactions, REQUIRED_TRANSACTION_COLUMNS, "transactions")
    data = transactions.copy()

    if data["customer_id"].isna().any():
        raise ValueError("transactions contains missing customer IDs.")

    data["customer_id"] = data["customer_id"].astype(str).str.strip()
    if data["customer_id"].eq("").any():
        raise ValueError("transactions contains blank customer IDs.")

    data["transaction_date"] = parse_project_dates(data["transaction_date"])
    if data["transaction_date"].isna().any():
        raise ValueError("transactions contains invalid transaction dates.")

    data["bill_amount"] = pd.to_numeric(data["bill_amount"], errors="coerce")
    if data["bill_amount"].isna().any() or not np.isfinite(data["bill_amount"]).all():
        raise ValueError("bill_amount must contain finite numeric values.")
    if (data["bill_amount"] < 0).any():
        raise ValueError("bill_amount cannot contain negative values.")

    return data


def _prepare_observations(observations: pd.DataFrame) -> pd.DataFrame:
    _validate_frame(observations, REQUIRED_OBSERVATION_COLUMNS, "observations")
    data = observations.copy()

    if data["customer_id"].isna().any():
        raise ValueError("observations contains missing customer IDs.")
    data["customer_id"] = data["customer_id"].astype(str).str.strip()
    if data["customer_id"].eq("").any():
        raise ValueError("observations contains blank customer IDs.")

    data["observation_date"] = parse_project_dates(data["observation_date"])
    if data["observation_date"].isna().any():
        raise ValueError("observations contains invalid observation dates.")
    return data


def estimate_future_customer_value(
    observations: pd.DataFrame,
    transactions: pd.DataFrame,
    windows: tuple[int, ...] = WINDOW_DAYS,
    fallback_window_days: int = 365,
    minimum_transactions: int = 2,
    estimator: str = "adaptive",
) -> pd.DataFrame:
    """Estimate value over the next 90 days using trailing transaction history.

    Parameters
    ----------
    observations:
        One or more rows with ``customer_id`` and ``observation_date``.
        All additional columns are preserved.
    transactions:
        Transaction rows with ``customer_id``, ``transaction_date`` and
        ``bill_amount``.
    windows:
        Trailing lookback windows to calculate, defaulting to 90, 180 and 365
        days. Each window's observed revenue is scaled to a 90-day equivalent.
    fallback_window_days:
        Lookback window used for the primary estimate when the 90-day window
        has fewer than ``minimum_transactions`` transactions. Must be present
        in ``windows``.
    minimum_transactions:
        Minimum count in the 90-day window required to use the 90-day rate.

    Returns
    -------
    DataFrame
        Original observation rows plus historical-window metrics and:
        ``future_value_estimate_90d``, ``future_value_method``,
        ``future_value_transaction_count`` and ``future_value_data_status``.

    Notes
    -----
    The estimate is a simple spend-rate extrapolation, not a trained forecast.
    It does not adjust for seasonality, margin, churn intervention effect or
    uncertainty. Insufficient history is explicitly flagged.
    """
    if not windows or any(not isinstance(day, (int, np.integer)) or day <= 0 for day in windows):
        raise ValueError("windows must contain positive integer day counts.")
    if len(set(windows)) != len(windows):
        raise ValueError("windows must not contain duplicate day counts.")
    if fallback_window_days not in windows:
        raise ValueError("fallback_window_days must be one of windows.")
    if not isinstance(minimum_transactions, int) or minimum_transactions < 1:
        raise ValueError("minimum_transactions must be a positive integer.")

    obs = _prepare_observations(observations)
    tx = _prepare_transactions(transactions)

    result = obs.copy()
    # Avoid accidental collision with input columns when recomputing outputs.
    output_columns = []
    for days in windows:
        output_columns.extend([
            f"historical_revenue_{days}d",
            f"transaction_count_{days}d",
            f"revenue_rate_90d_{days}d",
        ])
    output_columns.extend([
        "future_value_estimate_90d",
        "future_value_method",
        "future_value_transaction_count",
        "future_value_data_status",
    ])
    result = result.drop(columns=[c for c in output_columns if c in result.columns])

    if estimator not in {"adaptive", "90d", "180d", "365d", "weighted"}:
        raise ValueError("Unknown revenue estimator.")
    if estimator != "adaptive" and not set(WINDOW_DAYS).issubset(windows):
        raise ValueError("Alternative estimators require 90, 180 and 365-day windows.")

    # Group by observation date instead of repeatedly scanning each customer's history.
    # The normal project has at most ten quarterly cohorts.
    metrics = pd.DataFrame(index=range(len(obs)), columns=output_columns, dtype=object)
    position = obs.reset_index(drop=True)
    for date, group in position.groupby("observation_date", sort=False):
        eligible = tx.loc[tx["transaction_date"] < date + pd.Timedelta(days=1)]
        for days in windows:
            start_date = date - pd.Timedelta(days=days - 1)
            history = eligible.loc[eligible["transaction_date"] >= start_date]
            stats = history.groupby("customer_id")["bill_amount"].agg(["sum", "size"])
            revenue = group["customer_id"].map(stats["sum"]).fillna(0).to_numpy(dtype=float)
            count = group["customer_id"].map(stats["size"]).fillna(0).to_numpy(dtype=int)
            metrics.loc[group.index, f"historical_revenue_{days}d"] = revenue
            metrics.loc[group.index, f"transaction_count_{days}d"] = count
            metrics.loc[group.index, f"revenue_rate_90d_{days}d"] = revenue * 90.0 / days
    for days in windows:
        for prefix in ("historical_revenue", "revenue_rate_90d"):
            col = f"{prefix}_{days}d"
            metrics[col] = metrics[col].astype(float)
        col = f"transaction_count_{days}d"
        metrics[col] = metrics[col].astype(int)
    recent = metrics["transaction_count_90d"] if 90 in windows else np.zeros(len(obs))
    fallback = metrics[f"transaction_count_{fallback_window_days}d"]
    recent_ok = recent >= minimum_transactions
    no_history = (fallback == 0) & ~recent_ok
    if estimator == "adaptive":
        current = metrics["revenue_rate_90d_90d"] if 90 in windows else np.zeros(len(obs))
        estimate = np.where(recent_ok, current, metrics[f"revenue_rate_90d_{fallback_window_days}d"])
        method = np.select([recent_ok, fallback >= minimum_transactions, fallback > 0],
                           ["90d_history", f"{fallback_window_days}d_fallback", f"{fallback_window_days}d_low_history"],
                           default="no_history")
        count = np.where(recent_ok, recent, fallback)
        status = np.select([recent_ok, fallback >= minimum_transactions, fallback > 0],
                           ["sufficient_recent_history", "fallback_history_used", "insufficient_history"],
                           default="no_transaction_history")
    else:
        count = metrics["transaction_count_365d"].to_numpy()
        no_history = count == 0
        if estimator == "weighted":
            estimate = (.5 * metrics["revenue_rate_90d_90d"] + .3 * metrics["revenue_rate_90d_180d"]
                        + .2 * metrics["revenue_rate_90d_365d"])
        else:
            estimate = metrics[f"revenue_rate_90d_{estimator}"]
            count = metrics[f"transaction_count_{estimator}"].to_numpy()
        method = np.where(no_history, "no_history", estimator)
        status = np.select([no_history, count < minimum_transactions],
                           ["no_transaction_history", "insufficient_history"], default="observed_history")
    metrics["future_value_estimate_90d"] = np.where(no_history, np.nan, estimate)
    metrics["future_value_method"] = method
    metrics["future_value_transaction_count"] = count
    metrics["future_value_data_status"] = status
    metrics.index = obs.index
    return pd.concat([result, metrics], axis=1)
