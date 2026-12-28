"""Economic estimates aligned to each customer's observation date."""
import numpy as np
import pandas as pd

from src.analytics.future_value import estimate_future_customer_value
from src.analytics.revenue_evaluation import selected_revenue_estimator
from src.analytics.economic_value import calculate_economic_value_at_risk
from src.analytics.economic_priority import calculate_economic_priority
from src.data.dates import parse_project_dates


def build_economic_data(observations, transactions, campaigns, *, estimator=None):
    required = {"customer_id", "observation_date", "churn_probability"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(f"Missing observation fields: {sorted(missing)}")
    obs = observations.copy().reset_index(drop=True)
    obs["customer_id"] = obs["customer_id"].astype("string").str.strip()
    obs["observation_date"] = parse_project_dates(obs["observation_date"])
    if obs["observation_date"].isna().any():
        raise ValueError("Invalid observation dates")
    prob = pd.to_numeric(obs["churn_probability"], errors="raise")
    if prob.isna().any() or not prob.between(0, 1).all():
        raise ValueError("Churn probability must be between 0 and 1")
    obs = estimate_future_customer_value(obs, transactions, estimator=estimator or selected_revenue_estimator())
    # Missing spend history stays missing and is excluded from exposure totals.
    obs = calculate_economic_priority(calculate_economic_value_at_risk(obs))

    tx = transactions.copy()
    tx["customer_id"] = tx["customer_id"].astype("string").str.strip()
    tx["transaction_date"] = parse_project_dates(tx["transaction_date"])
    cp = campaigns.copy()
    cp["customer_id"] = cp["customer_id"].astype("string").str.strip()
    cp["campaign_date"] = parse_project_dates(cp["campaign_date"])
    if tx["transaction_date"].isna().any() or cp["campaign_date"].isna().any():
        raise ValueError("Invalid transaction or campaign dates")
    cp["campaign_cost"] = pd.to_numeric(cp["campaign_cost"], errors="raise")
    if not np.isfinite(cp["campaign_cost"]).all() or (cp["campaign_cost"] < 0).any():
        raise ValueError("Campaign cost must be nonnegative")
    tx["bill_amount"] = pd.to_numeric(tx["bill_amount"], errors="raise")
    histories = []
    for date in obs["observation_date"].unique():
        date = pd.Timestamp(date)
        revenue = (tx[tx["transaction_date"] <= date]
                   .groupby("customer_id")["bill_amount"].sum())
        costs = (cp[cp["campaign_date"] <= date]
                 .groupby("customer_id")["campaign_cost"].sum())
        group = obs.loc[obs["observation_date"] == date].copy()
        group["historical_revenue"] = group["customer_id"].map(revenue).fillna(0)
        group["historical_campaign_cost"] = group["customer_id"].map(costs).fillna(0)
        histories.append(group)
    if not histories:
        obs["historical_revenue"] = pd.Series(dtype=float)
        obs["historical_campaign_cost"] = pd.Series(dtype=float)
        return obs
    return pd.concat(histories).sort_index()
