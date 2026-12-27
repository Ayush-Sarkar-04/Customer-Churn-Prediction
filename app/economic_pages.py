"""Economic views using the shared 90-day exposure calculation."""
import pandas as pd
import streamlit as st

from src.analytics.economic_dashboard import build_economic_data


def build_economic_dataset(customer_analytics, transactions, campaigns):
    data = customer_analytics.copy()
    if "observation_date" not in data and "prediction_observation_date" in data:
        data["observation_date"] = data["prediction_observation_date"]
    return build_economic_data(data, transactions, campaigns)


def render_economic_intelligence_page(customer_analytics, transactions, campaigns):
    data = build_economic_dataset(customer_analytics, transactions, campaigns)
    st.subheader("90-day revenue exposure proxy")
    st.caption("Model score multiplied by an estimated 90-day spend rate. "
               "Probabilities may be uncalibrated. Historical campaign costs are shown separately.")
    known = data.dropna(subset=["revenue_exposure_90d"])
    st.write(f"Estimates available for {len(known)} of {len(data)} customers")
    st.dataframe(data[["customer_id", "observation_date", "future_value_estimate_90d",
                       "future_value_data_status", "revenue_exposure_90d",
                       "economic_priority_tier", "historical_campaign_cost"]], hide_index=True)


def render_retention_planning_page(customer_analytics, transactions, campaigns):
    render_economic_intelligence_page(customer_analytics, transactions, campaigns)
