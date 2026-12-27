"""Campaign performance and affinity views."""
import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    COLOR_BACKGROUND, COLOR_SURFACE, COLOR_TEXT, COLOR_TEXT_MUTED,
    COLOR_BORDER, COLOR_GRID, COLOR_PRIMARY, COLOR_SECONDARY, COLOR_TERTIARY,
    COLOR_ALERT,
)
from dashboard_components import (
    apply_chart_style, render_kpi_card, render_page_header, render_themed_table,
)
from src.analytics.campaign import calculate_campaign_funnel, calculate_campaign_performance
from src.analytics.campaign_affinity import calculate_campaign_affinity, calculate_campaign_type_affinity


def calculate_campaign_metrics(campaigns):
    return calculate_campaign_funnel(campaigns)


def calculate_campaign_type_performance(campaigns):
    return calculate_campaign_performance(campaigns).drop(columns="total_cost")


def render_campaign_performance(campaigns):
    """Render campaign funnel and campaign-type performance table."""

    render_page_header(
        "Campaign Performance",
        "Measure campaign reach, engagement and redemption across the overall funnel and individual campaign types.",
    )

    campaign_metrics = calculate_campaign_metrics(
        campaigns
    )

    # =====================================================
    # CAMPAIGN KPIs
    # =====================================================

    col1, col2, col3, col4 = st.columns(4, gap="small")

    with col1:
        render_kpi_card(
            "SENT",
            f"{campaign_metrics['sent']:,}",
            "Campaign messages sent",
            COLOR_PRIMARY,
        )

    with col2:
        render_kpi_card(
            "DELIVERED",
            f"{campaign_metrics['delivered']:,}",
            f"Delivery rate {campaign_metrics['delivery_rate']:.2%}",
            COLOR_SECONDARY,
        )

    with col3:
        render_kpi_card(
            "CLICKED",
            f"{campaign_metrics['clicked']:,}",
            f"Click rate {campaign_metrics['click_rate']:.2%}",
            COLOR_TERTIARY,
        )

    with col4:
        render_kpi_card(
            "REDEEMED",
            f"{campaign_metrics['redeemed']:,}",
            f"Redemption rate {campaign_metrics['redemption_rate']:.2%}",
            COLOR_ALERT,
        )

    # =====================================================
    # CAMPAIGN FUNNEL
    # =====================================================

    st.divider()
    st.subheader("Campaign Funnel")
    st.caption(
        "Sequential movement from campaign delivery through interaction and redemption."
    )

    funnel_data = pd.DataFrame(
        {
            "Stage": [
                "Sent",
                "Delivered",
                "Clicked",
                "Redeemed",
            ],
            "Customers": [
                campaign_metrics["sent"],
                campaign_metrics["delivered"],
                campaign_metrics["clicked"],
                campaign_metrics["redeemed"],
            ],
        }
    )

    fig = px.funnel(
        funnel_data,
        x="Customers",
        y="Stage",
    )

    fig.update_traces(
        marker_color=COLOR_PRIMARY,
        marker_line_width=0,
        textfont_color=COLOR_TEXT,
    )

    fig = apply_chart_style(fig)
    fig.update_layout(
        height=390,
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )

    # =========================================================
    # CAMPAIGN TYPE PERFORMANCE
    # =========================================================

    st.divider()
    st.subheader("Campaign Performance by Type")
    st.caption(
        "Compare campaign reach, engagement and redemption across campaign types."
    )

    campaign_type_data = (
        calculate_campaign_type_performance(
            campaigns
        )
    )

    display_campaign_data = (
        campaign_type_data.copy()
    )

    display_campaign_data["delivery_rate"] = (
        display_campaign_data["delivery_rate"]
        .map(lambda x: f"{x:.2%}")
    )

    display_campaign_data["click_rate"] = (
        display_campaign_data["click_rate"]
        .map(lambda x: f"{x:.2%}")
    )

    display_campaign_data["redemption_rate"] = (
        display_campaign_data["redemption_rate"]
        .map(lambda x: f"{x:.2%}")
    )

    display_campaign_data["total_reward_value"] = (
        display_campaign_data["total_reward_value"]
        .map(lambda x: f"₹{x:,.0f}")
    )

    display_campaign_data.columns = [
        "Campaign Type",
        "Sent",
        "Delivered",
        "Clicked",
        "Redeemed",
        "Reward Value",
        "Delivery Rate",
        "Click Rate",
        "Redemption Rate",
    ]

    st.markdown(
        '<div class="app-table-wrap">'
        + display_campaign_data.to_html(
            index=False,
            classes="app-table",
            border=0,
            escape=True,
        )
        + '</div>',
        unsafe_allow_html=True,
    )


def render_campaign_affinity(campaigns):
    """
    Render customer-level campaign affinity analysis.

    Campaign affinity is based on campaign delivery and click
    behaviour by customer and campaign type. Click rate is
    calculated as clicked / delivered, so undelivered campaigns
    do not create a click opportunity.
    """

    render_page_header(
        "Campaign Affinity",
        "Understand which campaign types each customer engages with based on delivered campaigns and clicks.",
    )

    affinity_data = calculate_campaign_affinity(campaigns)

    if affinity_data.empty:
        st.info("No campaign affinity data is available.")
        return

    # -----------------------------------------------------
    # Overall affinity summary
    # -----------------------------------------------------

    total_customers = affinity_data["customer_id"].nunique()
    total_campaign_types = affinity_data["campaign_type"].nunique()
    total_delivered = int(affinity_data["campaigns_delivered"].sum())
    total_clicked = int(affinity_data["campaigns_clicked"].sum())

    col1, col2, col3, col4 = st.columns(4, gap="medium")

    with col1:
        render_kpi_card(
            "CUSTOMERS ANALYZED",
            f"{total_customers:,}",
            "Customers with campaign history",
            COLOR_PRIMARY,
        )

    with col2:
        render_kpi_card(
            "CAMPAIGN TYPES",
            f"{total_campaign_types:,}",
            "Campaign types with observed activity",
            COLOR_PRIMARY,
        )

    with col3:
        render_kpi_card(
            "DELIVERED",
            f"{total_delivered:,}",
            "Delivered campaign opportunities",
            COLOR_SECONDARY,
        )

    with col4:
        render_kpi_card(
            "CLICKS",
            f"{total_clicked:,}",
            "Observed customer interactions",
            COLOR_TERTIARY,
        )

    # -----------------------------------------------------
    # Customer lookup
    # -----------------------------------------------------

    st.divider()
    st.subheader("Customer Campaign Affinity")
    st.caption(
        "Search a customer to compare campaign exposure and click behaviour across campaign types."
    )

    affinity_data = affinity_data.copy()
    affinity_data["customer_id"] = (
        affinity_data["customer_id"].astype(str).str.strip()
    )

    customer_ids = sorted(
        affinity_data["customer_id"].dropna().unique().tolist()
    )

    search_query = st.text_input(
        "Customer ID",
        placeholder="Type a customer ID, e.g. C00 or C0036",
        key="campaign_affinity_customer_search",
    ).strip()

    if not search_query:
        st.info(
            "Enter a customer ID or partial ID to inspect campaign affinity."
        )
    else:
        query_lower = search_query.lower()

        matching_ids = [
            customer_id
            for customer_id in customer_ids
            if query_lower in customer_id.lower()
        ]

        if not matching_ids:
            st.warning(
                f"No customer IDs found matching '{search_query}'."
            )
        else:
            exact_matches = [
                customer_id
                for customer_id in matching_ids
                if customer_id.lower() == query_lower
            ]

            if exact_matches:
                selected_customer_id = exact_matches[0]
            elif len(matching_ids) == 1:
                selected_customer_id = matching_ids[0]
            else:
                st.caption(
                    f"{len(matching_ids):,} customer IDs match "
                    f"'{search_query}'. Select a customer:"
                )
                selected_customer_id = st.selectbox(
                    "Matching customers",
                    matching_ids,
                    label_visibility="collapsed",
                    key="campaign_affinity_customer_result",
                )

            customer_affinity = affinity_data[
                affinity_data["customer_id"] == selected_customer_id
            ].copy()

            if customer_affinity.empty:
                st.info("No campaign affinity records are available for this customer.")
            else:
                st.markdown(
                    f"**Campaign response profile — {selected_customer_id}**"
                )

                customer_affinity = customer_affinity.sort_values(
                    ["click_rate", "campaigns_delivered", "campaigns_clicked"],
                    ascending=[False, False, False],
                )

                chart_data = customer_affinity.sort_values(
                    "click_rate",
                    ascending=True,
                ).copy()

                fig = px.bar(
                    chart_data,
                    x="click_rate",
                    y="campaign_type",
                    orientation="h",
                    text="click_rate",
                    color_discrete_sequence=[COLOR_PRIMARY],
                )

                fig = apply_chart_style(fig)
                fig.update_layout(
                    xaxis_title="Click Rate",
                    yaxis_title=None,
                    xaxis_tickformat=".0%",
                    showlegend=False,
                    height=360,
                )
                fig.update_traces(
                    texttemplate="%{text:.1%}",
                    textposition="outside",
                    marker_line_width=0,
                    textfont_color=COLOR_TEXT,
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                )

                display_affinity = customer_affinity[
                    [
                        "campaign_type",
                        "campaigns_sent",
                        "campaigns_delivered",
                        "campaigns_clicked",
                        "campaigns_not_clicked",
                        "click_rate",
                    ]
                ].copy()

                display_affinity["click_rate"] = (
                    display_affinity["click_rate"]
                    .map(
                        lambda x: "—"
                        if pd.isna(x)
                        else f"{float(x):.2%}"
                     )
             )

                display_affinity.columns = [
                    "Campaign Type",
                    "Sent",
                    "Delivered",
                    "Clicked",
                    "Not Clicked",
                    "Click Rate",
                ]

                render_themed_table(display_affinity)

    # -----------------------------------------------------
    # Campaign-type affinity benchmark
    # -----------------------------------------------------

    st.divider()
    st.subheader("Campaign Type Affinity")
    st.caption(
        "Overall customer engagement by campaign type. "
        "Click rate is based on delivered campaigns."
    )

    type_affinity = calculate_campaign_type_affinity(campaigns)

    if type_affinity.empty:
        st.info("No campaign-type affinity data is available.")
        return

    type_chart = type_affinity.sort_values(
        "click_rate",
        ascending=True,
    ).copy()

    fig = px.bar(
        type_chart,
        x="click_rate",
        y="campaign_type",
        orientation="h",
        text="click_rate",
        color_discrete_sequence=[COLOR_PRIMARY],
    )

    fig = apply_chart_style(fig)
    fig.update_layout(
        xaxis_title="Click Rate",
        yaxis_title=None,
        xaxis_tickformat=".0%",
        showlegend=False,
        height=350,
    )
    fig.update_traces(
        texttemplate="%{text:.1%}",
        textposition="outside",
        marker_line_width=0,
        textfont_color=COLOR_TEXT,
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )

    display_type_affinity = type_affinity.copy()

    if "click_rate" in display_type_affinity.columns:
        display_type_affinity["click_rate"] = (
            display_type_affinity["click_rate"]
            .map(
                lambda x: "—"
                if pd.isna(x)
                else f"{float(x):.2%}"
            )
        )

    display_type_affinity.columns = [
        column.replace("_", " ").title()
        for column in display_type_affinity.columns
    ]

    render_themed_table(display_type_affinity)

