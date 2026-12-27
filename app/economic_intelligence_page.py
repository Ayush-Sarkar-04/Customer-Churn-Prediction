"""Economic dashboard view."""
import pandas as pd
import plotly.express as px
import streamlit as st

from config import COLOR_PRIMARY, COLOR_SECONDARY, COLOR_TERTIARY, COLOR_ALERT
from dashboard_components import apply_chart_style, render_kpi_card, render_page_header, render_themed_table
from dashboard_data import prepare_customer_search_data
from src.analytics.economic_dashboard import build_economic_data
from src.data.dates import parse_project_dates


@st.cache_data(show_spinner=False)
def build_economic_intelligence_data(customer_analytics, transactions, campaigns):
    analytics = prepare_customer_search_data(customer_analytics)
    return build_economic_data(analytics, transactions, campaigns)


def render_economic_intelligence(customer_analytics, transactions, campaigns):
    render_page_header(
        "Economic Intelligence",
        "Compare estimated 90-day revenue exposure with historical campaign spend.",
    )
    economic = build_economic_intelligence_data(customer_analytics, transactions, campaigns)
    if economic.empty:
        st.info("No economic intelligence data is available.")
        return

    known = economic.dropna(subset=["revenue_exposure_90d"])
    missing = len(economic) - len(known)
    st.caption(
        "Exposure is a model score multiplied by a trailing-spend estimate for 90 days. "
        "Probabilities may be uncalibrated. This is a prioritization proxy, not a revenue forecast, "
        "treatment effect or return on investment. Historical campaign spend is shown separately."
    )
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("HISTORICAL REVENUE", f"₹{economic['historical_revenue'].sum():,.0f}",
                        "Recorded by observation date", COLOR_PRIMARY)
    with k2:
        render_kpi_card("CAMPAIGN SPEND", f"₹{economic['historical_campaign_cost'].sum():,.0f}",
                        "Historical campaign costs", COLOR_SECONDARY)
    with k3:
        value = f"₹{known['revenue_exposure_90d'].sum():,.0f}" if len(known) else "Unavailable"
        render_kpi_card("90-DAY EXPOSURE PROXY", value,
                        f"{len(known):,} customers with estimates", COLOR_ALERT)
    with k4:
        render_kpi_card("NO RECENT SPEND HISTORY", f"{missing:,}",
                        "Excluded from exposure totals", COLOR_TERTIARY)

    st.divider()
    st.subheader("Customer Exposure")
    if known.empty:
        st.info("No customers have sufficient recorded spending history for an estimate.")
    else:
        top = known.nlargest(20, "revenue_exposure_90d").copy()
        fig = px.bar(top.sort_values("revenue_exposure_90d"), x="revenue_exposure_90d",
                     y="customer_id", orientation="h", color_discrete_sequence=[COLOR_PRIMARY])
        fig = apply_chart_style(fig)
        fig.update_layout(xaxis_title="90-day revenue exposure proxy (₹)", yaxis_title=None, height=500)
        st.plotly_chart(fig, width="stretch")
        columns = ["customer_id", "observation_date", "churn_probability", "future_value_estimate_90d",
                   "future_value_data_status", "revenue_exposure_90d", "economic_priority_tier", "historical_campaign_cost"]
        table = top[columns].copy()
        table.columns = ["Customer ID", "Observation date", "Churn probability", "90-day spend estimate",
                         "History status", "90-day exposure proxy", "Relative priority", "Historical campaign spend"]
        render_themed_table(table)
        st.divider()
        st.subheader("Estimated Spend vs Churn Probability")
        st.caption("Bubble size shows the 90-day exposure proxy. Values are heuristic estimates.")
        scatter = known.copy()
        scatter["bubble_size"] = scatter["revenue_exposure_90d"].clip(lower=0)
        if scatter["bubble_size"].max() > 0:
            fig = px.scatter(scatter, x="future_value_estimate_90d", y="churn_probability",
                             size="bubble_size", hover_data=["customer_id", "future_value_data_status",
                                                            "historical_campaign_cost"],
                             color_discrete_sequence=[COLOR_PRIMARY])
            fig = apply_chart_style(fig)
            fig.update_layout(xaxis_title="Estimated 90-day spend (₹)", yaxis_title="Churn probability")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("All available exposure estimates are zero.")

    st.divider()
    st.subheader("Historical Campaign Spend")
    st.caption("Campaign costs are summed through each customer's observation date and are not subtracted from exposure.")
    dated_campaigns = campaigns.copy()
    dated_campaigns["customer_id"] = dated_campaigns["customer_id"].astype("string").str.strip()
    dated_campaigns["campaign_date"] = parse_project_dates(dated_campaigns["campaign_date"])
    dated_campaigns = dated_campaigns.merge(
        economic[["customer_id", "observation_date"]], on="customer_id", how="inner"
    )
    dated_campaigns = dated_campaigns[dated_campaigns["campaign_date"] <= dated_campaigns["observation_date"]]
    if not dated_campaigns.empty and "campaign_type" in dated_campaigns:
        by_type = dated_campaigns.groupby("campaign_type", as_index=False)["campaign_cost"].sum()
        fig = px.bar(by_type.sort_values("campaign_cost"), x="campaign_cost", y="campaign_type",
                     orientation="h", color_discrete_sequence=[COLOR_SECONDARY])
        fig = apply_chart_style(fig)
        fig.update_layout(xaxis_title="Historical campaign spend (₹)", yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    render_themed_table(economic[["customer_id", "observation_date", "historical_campaign_cost"]]
                        .sort_values("historical_campaign_cost", ascending=False).head(20))
