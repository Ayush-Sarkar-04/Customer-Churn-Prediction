import sys
from pathlib import Path
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    COLOR_BACKGROUND,
    COLOR_SURFACE,
    COLOR_SURFACE_LIGHT,
    COLOR_SURFACE_ALT,
    COLOR_TEXT,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_DARK,
    COLOR_BORDER,
    COLOR_GRID,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_TERTIARY,
    COLOR_ALERT,
    COLOR_NEUTRAL,
    COLOR_WHITE,
    COLOR_CARD,
    COLOR_CARD_TEXT,
    COLOR_CARD_MUTED,
    CHART_PALETTE,
    RISK_COLORS,
    RETENTION_PRIORITY_COLORS,
)

from data_quality_page import render_data_quality_page
from customer_search_page import render_customer_search_page
from data_upload_page import (
    initialize_dataset_state,
    render_data_upload_page,
)
from model_diagnostics_page import render_model_diagnostics_page
from dashboard_components import (
    apply_chart_style, render_kpi_card, render_page_header, render_themed_table,
)
from campaign_pages import render_campaign_performance, render_campaign_affinity
from dashboard_data import prepare_customer_search_data
from economic_intelligence_page import build_economic_intelligence_data, render_economic_intelligence

from src.analytics.customer import build_customer_analytics
from src.data.custom_pipeline import build_custom_customer_analytics
from src.ml.feature_importance import load_random_forest_feature_importance
from src.ml.model_bundle import MODEL_FILES, resolve_model_path, model_metadata


# =========================================================
# CHART STYLE
# =========================================================

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Customer Intelligence System",
    layout="wide",
)

# Apply the global UI theme from config.py.
# Theme changes should be made in config.py only.
THEME_CSS = """
<style>
    :root {
        --bg: __COLOR_BACKGROUND__;
        --surface: __COLOR_SURFACE__;
        --surface-light: __COLOR_SURFACE_LIGHT__;
        --surface-alt: __COLOR_SURFACE_ALT__;
        --border: __COLOR_BORDER__;
        --grid: __COLOR_GRID__;
        --text: __COLOR_TEXT__;
        --text-muted: __COLOR_TEXT_MUTED__;
        --text-dark: __COLOR_TEXT_DARK__;
        --primary: __COLOR_PRIMARY__;
        --secondary: __COLOR_SECONDARY__;
        --alert: __COLOR_ALERT__;
        --card: __COLOR_CARD__;
        --card-text: __COLOR_CARD_TEXT__;
        --card-muted: __COLOR_CARD_MUTED__;
    }

    /* =====================================================
       GLOBAL
       ===================================================== */

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: var(--bg);
    }

    [data-testid="stHeader"] {
        background: var(--bg);
    }

    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"] p,
    label {
        color: var(--text);
    }

    /* =====================================================
       SIDEBAR — COMPACT, NO UNNECESSARY SCROLLING
       ===================================================== */

    [data-testid="stSidebar"] {
        background: var(--bg);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 0.75rem;
        padding-bottom: 0.55rem;
    }

    [data-testid="stSidebar"] .stButton {
        margin: 0 0 5px 0;
    }

    [data-testid="stSidebar"] .stButton > button {
        min-height: 39px !important;
        height: 39px !important;
        padding: 0.35rem 0.65rem !important;
        justify-content: center !important;
        text-align: center !important;
        background: var(--surface-alt) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
        font-size: 11px !important;
        font-weight: 600 !important;
        box-shadow: none !important;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        background: var(--surface) !important;
        border-color: var(--primary) !important;
        color: var(--text-dark) !important;
    }

    [data-testid="stSidebar"] button[data-testid="baseButton-primary"] {
        background: var(--primary) !important;
        border-color: var(--primary) !important;
        color: var(--text) !important;
    }

    .sidebar-brand {
        color: var(--text) !important;
        font-size: 24px;
        font-weight: 800;
        line-height: 0.96;
        letter-spacing: -0.045em;
    }

    .sidebar-tagline {
        color: var(--text-muted) !important;
        font-size: 9px;
        font-weight: 700;
        margin-top: 8px;
        letter-spacing: .10em;
    }

    .sidebar-dataset-button .stButton > button {
        min-height: 34px !important;
        height: 34px !important;
        font-size: 9px !important;
        letter-spacing: .07em !important;
        text-transform: uppercase !important;
        justify-content: flex-start !important;
        padding-left: 12px !important;
        background: var(--surface-alt) !important;
        border-color: var(--border) !important;
    }

    .sidebar-section-label {
        color: var(--text-muted);
        font-size: 8px;
        font-weight: 800;
        letter-spacing: .15em;
        text-transform: uppercase;
        margin: 7px 0 5px 1px;
    }

    .sidebar-divider {
        height: 1px;
        background: var(--border);
        margin: 7px 0;
    }

    /* =====================================================
       CONTENT
       ===================================================== */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--card) !important;
        border-color: var(--border) !important;
        border-radius: 8px;
    }

    /* Bordered cards use the cream theme surface for visual variation. */
    [data-testid="stVerticalBlockBorderWrapper"]
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stVerticalBlockBorderWrapper"]
    [data-testid="stMetricValue"],
    [data-testid="stVerticalBlockBorderWrapper"]
    [data-testid="stMetricLabel"],
    [data-testid="stVerticalBlockBorderWrapper"] label {
        color: var(--card-text) !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"]
    .stCaption,
    [data-testid="stVerticalBlockBorderWrapper"]
    [data-testid="stCaptionContainer"] {
        color: var(--card-muted) !important;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div,
    textarea {
        background: var(--surface-alt) !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
    }

    input, textarea {
        color: var(--text) !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        background: var(--surface-alt) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
        font-weight: 600;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: var(--surface) !important;
        border-color: var(--primary) !important;
        color: var(--text-dark) !important;
    }

    .stButton > button[kind="primary"],
    button[data-testid="baseButton-primary"] {
        background: var(--primary) !important;
        color: var(--text) !important;
        border-color: var(--primary) !important;
    }

    [data-testid="stAlert"] {
        background: var(--surface-alt) !important;
        border: 1px solid var(--border) !important;
        color: var(--text) !important;
    }

    [data-testid="stMetricValue"] {
        color: var(--text) !important;
        font-weight: 700;
    }

    [data-testid="stMetricLabel"],
    .stCaption,
    [data-testid="stCaptionContainer"] {
        color: var(--text-muted) !important;
    }

    /* Keep native dataframe containers visually connected to the page. */
    [data-testid="stDataFrame"] {
        background: var(--surface-alt) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        overflow: hidden !important;
        padding: 0 !important;
    }

    /* -----------------------------------------------------
       HTML TABLES
       Used by Data Quality and Campaign Affinity so the
       complete table surface follows the application theme.
       ----------------------------------------------------- */
    .app-table-wrap {
        width: 100%;
        margin: 0;
        border: 1px solid var(--border);
        border-radius: 8px;
        overflow: hidden;
        background: var(--surface-alt);
    }

    .app-table {
        width: 100%;
        border-collapse: collapse;
        border-spacing: 0;
        background: var(--surface-alt);
        color: var(--text);
        font-size: 12px;
        line-height: 1.35;
    }

    .app-table thead th {
        background: var(--card);
        color: var(--card-text);
        font-weight: 700;
        text-align: left;
        padding: 10px 12px;
        border-bottom: 1px solid var(--border);
        white-space: nowrap;
    }

    .app-table tbody td {
        background: var(--surface-alt);
        color: var(--text);
        padding: 9px 12px;
        border-bottom: 1px solid var(--grid);
        vertical-align: middle;
    }

    .app-table tbody tr:last-child td {
        border-bottom: 0;
        background: var(--surface-alt);
    }

    .app-table tbody tr:nth-child(even) td {
        background: var(--surface);
    }

    .app-table tbody tr:hover td {
        background: var(--surface-light);
    }

    .app-table tbody td:first-child {
        font-weight: 600;
    }

    /* Sidebar dataset control is an indicator/shortcut, not a
       primary action. Keep it on the normal surface even when
       the Data & Upload page is active. */
    .sidebar-dataset-button button[data-testid="baseButton-primary"],
    .sidebar-dataset-button button[kind="primary"] {
        background: var(--surface-alt) !important;
        color: var(--text) !important;
        border-color: var(--border) !important;
    }

    .sidebar-dataset-button button[data-testid="baseButton-primary"]:hover,
    .sidebar-dataset-button button[kind="primary"]:hover {
        background: var(--surface) !important;
        border-color: var(--primary) !important;
        color: var(--text) !important;
    }

    button[data-baseweb="tab"] {
        color: var(--text-muted) !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--text) !important;
        border-bottom-color: var(--primary) !important;
    }

    [data-testid="stFileUploader"] section {
        background: var(--card) !important;
        border: 1px dashed var(--border) !important;
        border-radius: 8px;
    }

    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploader"] section * {
        color: var(--card-text) !important;
    }

    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] span {
        color: var(--card-muted) !important;
    }

    /* File uploader action button — keep it inside the application theme. */
    [data-testid="stFileUploader"] button {
        background: var(--surface) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
        box-shadow: none !important;
        font-weight: 600 !important;
    }

    [data-testid="stFileUploader"] button:hover {
        background: var(--surface-light) !important;
        color: var(--text) !important;
        border-color: var(--primary) !important;
    }

    /* Sidebar dataset indicator — compact, centered and not a full-size nav button. */
    [data-testid="stSidebar"] div[class*="st-key-sidebar_dataset_control"] .stButton > button {
        width: 145px !important;
        min-width: 145px !important;
        max-width: 145px !important;
        min-height: 29px !important;
        height: 29px !important;
        padding: 0.15rem 0.55rem !important;
        margin: 0 auto !important;
        justify-content: center !important;
        text-align: center !important;
        font-size: 9px !important;
        letter-spacing: .06em !important;
    }

    hr {
        border-color: var(--border) !important;
    }

    /* Radio controls */
    [data-baseweb="radio"] [role="radio"][aria-checked="true"] {
        border-color: var(--primary) !important;
        background: var(--primary) !important;
    }
</style>
"""

THEME_CSS = (
    THEME_CSS
    .replace("__COLOR_BACKGROUND__", COLOR_BACKGROUND)
    .replace("__COLOR_SURFACE__", COLOR_SURFACE)
    .replace("__COLOR_SURFACE_LIGHT__", COLOR_SURFACE_LIGHT)
    .replace("__COLOR_SURFACE_ALT__", COLOR_SURFACE_ALT)
    .replace("__COLOR_BORDER__", COLOR_BORDER)
    .replace("__COLOR_GRID__", COLOR_GRID)
    .replace("__COLOR_TEXT__", COLOR_TEXT)
    .replace("__COLOR_TEXT_MUTED__", COLOR_TEXT_MUTED)
    .replace("__COLOR_TEXT_DARK__", COLOR_TEXT_DARK)
    .replace("__COLOR_PRIMARY__", COLOR_PRIMARY)
    .replace("__COLOR_SECONDARY__", COLOR_SECONDARY)
    .replace("__COLOR_ALERT__", COLOR_ALERT)
    .replace("__COLOR_CARD__", COLOR_CARD)
    .replace("__COLOR_CARD_TEXT__", COLOR_CARD_TEXT)
    .replace("__COLOR_CARD_MUTED__", COLOR_CARD_MUTED)
)

st.markdown(THEME_CSS, unsafe_allow_html=True)


# =========================================================
# DATASET PATHS
# =========================================================

CUSTOMERS_PATH = PROJECT_ROOT / "data" / "training" / "customers.csv"
TRANSACTIONS_PATH = PROJECT_ROOT / "data" / "training" / "transactions.csv"
CAMPAIGNS_PATH = PROJECT_ROOT / "data" / "training" / "campaigns.csv"
FEATURES_PATH = PROJECT_ROOT / "data" / "training" / "customer_features_asof.csv"
MODEL_PATH = resolve_model_path()


# =========================================================
# LOAD DEMO DATA
# =========================================================

@st.cache_data
def load_demo_data():
    """
    Load the fixed demo datasets used by the application.
    """

    customers = pd.read_csv(CUSTOMERS_PATH)
    transactions = pd.read_csv(TRANSACTIONS_PATH)
    campaigns = pd.read_csv(CAMPAIGNS_PATH)

    return customers, transactions, campaigns


# =========================================================
# LOAD CUSTOMER ANALYTICS
# =========================================================

@st.cache_data
def load_customer_analytics(model_path=MODEL_PATH):
    """
    Build the integrated customer analytics dataset.

    This combines:
    - RFM features
    - customer segmentation
    - churn prediction
    - churn probability
    - risk classification
    - campaign engagement
    """

    features = pd.read_csv(FEATURES_PATH)

    analytics = build_customer_analytics(
        features,
        model_path=model_path,
    )

    return analytics


# =========================================================
# ACTIVE DATASET
# =========================================================

def get_active_dataset():
    """Return the raw datasets currently selected by the user."""

    active_dataset = st.session_state.get(
        "active_dataset",
        "Demo Dataset",
    )

    custom_data = st.session_state.get("custom_data")

    if active_dataset == "Custom Data" and custom_data:
        return (
            custom_data["customers"],
            custom_data["transactions"],
            custom_data["campaigns"],
            "Custom Data",
        )

    customers, transactions, campaigns = load_demo_data()

    return (
        customers,
        transactions,
        campaigns,
        "Demo Dataset",
    )


@st.cache_data(show_spinner=False)
def load_custom_customer_analytics(
    customers,
    transactions,
    campaigns,
    model_path=MODEL_PATH,
):
    """Build prediction and retention analytics for custom data."""

    custom_data = {
        "customers": customers,
        "transactions": transactions,
        "campaigns": campaigns,
    }

    return build_custom_customer_analytics(
        custom_data,
        model_path=model_path,
    )


def load_active_customer_analytics(
    customers,
    transactions,
    campaigns,
    data_mode,
):
    """Return analytics for the currently active dataset."""

    model_path = resolve_model_path(st.session_state.get("selected_churn_model"))
    if data_mode == "Custom Data":
        return load_custom_customer_analytics(
            customers,
            transactions,
            campaigns, model_path=model_path,
        )

    return load_customer_analytics(model_path)


# =========================================================
# LOAD MODEL FEATURE IMPORTANCE
# =========================================================

@st.cache_data
def load_feature_importance(model_path=MODEL_PATH):
    """
    Load feature importance from the validated default churn model.
    """

    return load_random_forest_feature_importance(
        model_path=model_path,
    )


# =========================================================
# PREPARE CUSTOMER-LEVEL DATA
# =========================================================



# =========================================================
# CAMPAIGN METRICS
# =========================================================







# =========================================================
# REUSABLE UI COMPONENTS
# =========================================================





# =========================================================
# THEMED TABLE HELPER
# =========================================================



# =========================================================
# EXECUTIVE OVERVIEW
# =========================================================

def render_executive_overview(
    customers,
    transactions,
    campaigns,
    customer_analytics,
    data_mode,
):
    """Render the executive landing page with three clean KPI sections."""

    customer_data = prepare_customer_search_data(customer_analytics, customers)

    # =====================================================
    # SOURCE-FILE BUSINESS METRICS
    # =====================================================

    total_customers = len(customers)
    total_transactions = len(transactions)
    total_campaigns = len(campaigns)

    total_revenue = pd.to_numeric(
        transactions["bill_amount"],
        errors="coerce",
    ).sum()

    # =====================================================
    # CUSTOMER HEALTH METRICS
    # =====================================================

    churned_customers = int(
        (customer_data["churn_prediction"] == 1).sum()
    )
    churn_label = "PREDICTED CHURN"
    churn_description = "Customers predicted to churn by the model"

    very_high_risk = int(
        (customer_data["risk_level"] == "Very High").sum()
    )

    high_risk = int(
        (customer_data["risk_level"] == "High").sum()
    )

    overall_churn_probability = customer_data["churn_probability"].mean()

    # =====================================================
    # ECONOMIC EXPOSURE METRICS
    # =====================================================

    # Reuse the same Economic Intelligence calculation pipeline used by the
    # dedicated page so the Home page remains a summary, not a second
    # economic calculation engine.
    economic_data = build_economic_intelligence_data(
        customer_analytics,
        transactions,
        campaigns,
    )

    average_customer_value = pd.to_numeric(
        economic_data["historical_revenue"],
        errors="coerce",
    ).fillna(0).mean()

    expected_value_at_risk = pd.to_numeric(
        economic_data["revenue_exposure_90d"], errors="coerce"
    ).sum(min_count=1)

    campaign_spend = economic_data["historical_campaign_cost"].sum()
    missing_exposure = int(economic_data["revenue_exposure_90d"].isna().sum())

    # =====================================================
    # HEADER
    # =====================================================

    render_page_header(
        "Customer Churn Prediction & Campaign Analytics",
        "An integrated view of customer behavior, segmentation, churn risk and campaign performance.",
    )

    # =====================================================
    # BUSINESS OVERVIEW
    # =====================================================

    st.subheader("Business Overview")
    st.caption("Key metrics from the registered customer, transaction and campaign records.")

    col1, col2, col3, col4 = st.columns(4, gap="medium")

    with col1:
        render_kpi_card(
            "CUSTOMERS",
            f"{total_customers:,}",
            "Registered customers",
            COLOR_PRIMARY,
        )

    with col2:
        render_kpi_card(
            "TRANSACTIONS",
            f"{total_transactions:,}",
            "Recorded transactions",
            COLOR_PRIMARY,
        )

    with col3:
        render_kpi_card(
            "CAMPAIGNS",
            f"{total_campaigns:,}",
            "Campaign records",
            COLOR_PRIMARY,
        )

    with col4:
        render_kpi_card(
            "TOTAL REVENUE",
            f"₹{total_revenue:,.0f}",
            "Revenue from transactions",
            COLOR_PRIMARY,
        )

    # Deliberate separation between source metrics and ML metrics.
    st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)

    # =====================================================
    # CUSTOMER HEALTH
    # =====================================================

    st.subheader("Customer Health")
    st.caption("Churn prediction and probability-based risk indicators from the validated default churn model.")

    col1, col2, col3, col4 = st.columns(4, gap="medium")

    with col1:
        render_kpi_card(
            churn_label,
            f"{churned_customers:,}",
            churn_description,
            COLOR_ALERT,
        )

    with col2:
        render_kpi_card(
            "VERY HIGH RISK",
            f"{very_high_risk:,}",
            "Highest churn probability tier",
            COLOR_ALERT,
        )

    with col3:
        render_kpi_card(
            "HIGH RISK",
            f"{high_risk:,}",
            "High churn probability tier",
            COLOR_SECONDARY,
        )

    with col4:
        render_kpi_card(
            "AVG. CHURN PROBABILITY",
            f"{overall_churn_probability:.1%}",
            "Average model probability",
            COLOR_PRIMARY,
        )

    # Deliberate separation between customer health and economic exposure.
    st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)

    # =====================================================
    # ECONOMIC EXPOSURE
    # =====================================================

    st.subheader("Economic Exposure")
    st.caption(
        "The 90-day exposure proxy uses model scores and historical spend. Campaign spend is reported separately."
    )

    col1, col2, col3, col4 = st.columns(4, gap="medium")

    with col1:
        render_kpi_card(
            "AVG. CUSTOMER VALUE",
            f"₹{average_customer_value:,.0f}",
            "Average historical value per customer",
            COLOR_PRIMARY,
        )

    with col2:
        render_kpi_card(
            "90-DAY EXPOSURE PROXY",
            f"₹{expected_value_at_risk:,.0f}" if pd.notna(expected_value_at_risk) else "Unavailable",
            "Model score × estimated 90-day spend",
            COLOR_ALERT,
        )

    with col3:
        render_kpi_card(
            "CAMPAIGN SPEND",
            f"₹{campaign_spend:,.0f}",
            "Historical campaign costs",
            COLOR_SECONDARY,
        )

    with col4:
        render_kpi_card(
            "NO RECENT SPEND HISTORY",
            f"{missing_exposure:,}",
            "Excluded from exposure estimate",
            COLOR_TERTIARY,
        )


# =========================================================
# CUSTOMER INTELLIGENCE
# =========================================================

def render_customer_segmentation(customer_analytics, customers, data_mode):
    """Render customer segmentation and churn-risk intelligence."""

    customer_data = prepare_customer_search_data(
        customer_analytics
    )

    render_page_header(
        "Customer Intelligence",
        "Understand customer segments, churn exposure, retention priority and the model's strongest signals.",
    )

    st.caption(
        f"Analysis uses the latest available observation for each customer profile ({len(customer_data):,} current profiles)."
    )

    # =====================================================
    # CUSTOMER SEGMENTS + CHURN RISK
    # =====================================================

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("Customer Segments")

        segment_counts = (
            customer_data["customer_segment"]
            .value_counts()
            .reset_index()
        )

        segment_counts.columns = [
            "Segment",
            "Customers",
        ]

        fig = px.bar(
            segment_counts.sort_values(
                "Customers",
                ascending=True,
            ),
            x="Customers",
            y="Segment",
            orientation="h",
            text="Customers",
            color_discrete_sequence=[COLOR_PRIMARY],
        )

        fig = apply_chart_style(fig)
        fig.update_layout(
            xaxis_title="Customers",
            yaxis_title=None,
            showlegend=False,
            height=360,
        )
        fig.update_traces(
            textposition="outside",
            marker_line_width=0,
            textfont_color=COLOR_TEXT,
        )

        st.plotly_chart(
            fig,
            width="stretch",
        )

    with col2:
        st.subheader("Churn Risk Distribution")

        risk_counts = (
            customer_data["risk_level"]
            .value_counts()
            .reindex(
                [
                    "Low",
                    "Medium",
                    "High",
                    "Very High",
                ],
                fill_value=0,
            )
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Level",
            "Customers",
        ]

        fig = px.bar(
            risk_counts.sort_values(
                "Customers",
                ascending=True,
            ),
            x="Customers",
            y="Risk Level",
            orientation="h",
            text="Customers",
            color="Risk Level",
            color_discrete_map=RISK_COLORS,
        )

        fig = apply_chart_style(fig)
        fig.update_layout(
            xaxis_title="Customers",
            yaxis_title=None,
            showlegend=False,
            height=360,
        )
        fig.update_traces(
            textposition="outside",
            marker_line_width=0,
            textfont_color=COLOR_TEXT,
        )

        st.plotly_chart(
            fig,
            width="stretch",
        )

    # =====================================================
    # SEGMENT × CHURN RISK
    # =====================================================

    st.divider()
    st.subheader("Segment × Churn Risk")
    st.caption(
        "Composition of each customer segment across the four predicted churn-risk tiers."
    )

    segment_risk = (
        customer_data
        .groupby(
            [
                "customer_segment",
                "risk_level",
            ]
        )
        .size()
        .reset_index(name="Customers")
    )

    segment_order = [
        "Champions",
        "Loyal Customers",
        "Potential Loyalists",
        "Regular Customers",
        "At Risk",
        "Inactive",
        "Lost",
    ]

    segment_risk["customer_segment"] = pd.Categorical(
        segment_risk["customer_segment"],
        categories=segment_order,
        ordered=True,
    )

    risk_order = [
        "Low",
        "Medium",
        "High",
        "Very High",
    ]

    segment_risk["risk_level"] = pd.Categorical(
        segment_risk["risk_level"],
        categories=risk_order,
        ordered=True,
    )

    fig = px.bar(
        segment_risk.sort_values(
            ["customer_segment", "risk_level"]
        ),
        x="Customers",
        y="customer_segment",
        color="risk_level",
        color_discrete_map=RISK_COLORS,
        orientation="h",
        barmode="stack",
    )

    fig = apply_chart_style(fig)
    fig.update_layout(
        xaxis_title="Customers",
        yaxis_title=None,
        legend_title="Risk Level",
        height=390,
    )
    fig.update_traces(
        marker_line_width=0,
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )

# =========================================================
# RETENTION & MODEL INSIGHTS
# =========================================================

def render_retention_model_insights(customer_analytics, customers, data_mode):
    """Render model drivers followed by retention-priority analytics."""

    customer_data = prepare_customer_search_data(customer_analytics, customers)

    render_page_header(
        "Retention & Model Insights",
        "Prioritize customers for retention and understand the strongest signals used by the churn model.",
    )

    # =====================================================
    # CHURN DRIVERS — FULL WIDTH
    # =====================================================

    st.subheader("Churn Drivers")
    st.caption(
        "Native feature importance — normalized model signal, not causal impact."
    )

    feature_importance = load_feature_importance(resolve_model_path(st.session_state.get("selected_churn_model"))).copy()

    top_features = (
        feature_importance
        .head(10)
        .sort_values("importance", ascending=True)
        .copy()
    )

    top_features["importance_pct"] = top_features["importance"] * 100

    fig = px.bar(
        top_features,
        x="importance_pct",
        y="feature",
        orientation="h",
        text="importance_pct",
        color_discrete_sequence=[COLOR_PRIMARY],
    )

    fig = apply_chart_style(fig)
    fig.update_layout(
        xaxis_title="Importance (%)",
        yaxis_title=None,
        showlegend=False,
        height=500,
        margin={"l": 45, "r": 50, "t": 25, "b": 55},
    )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        marker_line_width=0,
        textfont_color=COLOR_TEXT,
    )

    st.plotly_chart(fig, width="stretch")

    with st.expander("View complete feature ranking"):
        feature_table = feature_importance.copy()
        feature_table["importance"] = feature_table["importance"].map(
            lambda x: f"{x:.2%}"
        )
        feature_table.columns = ["Rank", "Feature", "Importance"]
        render_themed_table(feature_table)

    # =====================================================
    # RETENTION PRIORITY — FULL WIDTH
    # =====================================================

    st.divider()
    st.subheader("Retention Priority")
    st.caption(
        "A heuristic score uses 60% model probability and 40% within-date historical value percentile. Thresholds are illustrative."
    )

    required_priority_columns = {
        "retention_priority",
        "retention_priority_score",
    }

    if not required_priority_columns.issubset(customer_data.columns):
        st.info("Retention priority analytics are unavailable.")
        return

    priority_order = ["Critical", "High", "Medium", "Low"]

    priority_counts = (
        customer_data["retention_priority"]
        .value_counts()
        .reindex(priority_order, fill_value=0)
        .reset_index()
    )
    priority_counts.columns = ["Retention Priority", "Customers"]

    critical_count = int(
        (customer_data["retention_priority"] == "Critical").sum()
    )

    high_priority_count = int(
        customer_data["retention_priority"].isin(["Critical", "High"]).sum()
    )

    average_priority_score = pd.to_numeric(
        customer_data["retention_priority_score"],
        errors="coerce",
    ).mean()

    # -----------------------------------------------------
    # Four distinct retention KPIs
    # -----------------------------------------------------

    kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4, gap="medium")

    with kpi_1:
        render_kpi_card(
            "CRITICAL",
            f"{critical_count:,}",
            "Highest retention priority",
            COLOR_ALERT,
        )

    with kpi_2:
        render_kpi_card(
            "HIGH PRIORITY",
            f"{high_priority_count:,}",
            "High or critical priority customers",
            COLOR_PRIMARY,
        )

    with kpi_3:
        render_kpi_card(
            "AVG. PRIORITY SCORE",
            f"{average_priority_score:.1f}",
            "Average retention priority score",
            COLOR_SECONDARY,
        )

    with kpi_4:
        render_kpi_card(
            "HIGH + CRITICAL",
            f"{high_priority_count:,}",
            "Customers requiring priority action",
            COLOR_TERTIARY,
        )

    # -----------------------------------------------------
    # Full-width priority distribution
    # -----------------------------------------------------

    st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
    st.markdown("**Priority Distribution**")

    fig = px.bar(
        priority_counts.sort_values("Customers", ascending=True),
        x="Customers",
        y="Retention Priority",
        orientation="h",
        text="Customers",
        color="Retention Priority",
        color_discrete_map=RETENTION_PRIORITY_COLORS,
    )

    fig = apply_chart_style(fig)
    fig.update_layout(
        xaxis_title="Customers",
        yaxis_title=None,
        showlegend=False,
        height=480,
        margin={"l": 35, "r": 55, "t": 25, "b": 55},
    )
    fig.update_traces(
        textposition="outside",
        marker_line_width=0,
        textfont_color=COLOR_TEXT,
    )

    st.plotly_chart(fig, width="stretch")


# =========================================================
# CAMPAIGN PERFORMANCE
# =========================================================



# =========================================================
# CAMPAIGN AFFINITY
# =========================================================




# =========================================================
# ECONOMIC INTELLIGENCE
# =========================================================






def _set_page(page_name):
    """Set the active application page and rerun the Streamlit app."""
    # Choosing Custom Data on the Data & Upload page is only a workflow
    # selection. It must not persist as a visible state when the user leaves
    # the page unless validated custom data is actually active.
    if page_name != "Data & Upload":
        active_dataset = st.session_state.get("active_dataset", "Demo Dataset")
        custom_data = st.session_state.get("custom_data")
        custom_is_active = (
            active_dataset == "Custom Data"
            and isinstance(custom_data, dict)
            and all(
                custom_data.get(key) is not None
                for key in ("customers", "transactions", "campaigns")
            )
        )
        if not custom_is_active:
            st.session_state["data_source_mode"] = "Demo Dataset"

    st.session_state["current_page"] = page_name
    st.rerun()


def render_sidebar():
    """Render the compact application sidebar."""

    active_dataset = st.session_state.get(
        "active_dataset",
        "Demo Dataset",
    )
    current_page = st.session_state.get(
        "current_page",
        "Home Page",
    )
    options = list(MODEL_FILES)
    default = model_metadata().get("selected_model", "Random Forest")
    st.sidebar.selectbox("Churn model", options, index=options.index(default) if default in options else 2, key="selected_churn_model")

    # ---------------------------------------------------------
    # BRAND
    # ---------------------------------------------------------

    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            Customer<br>Intelligence
        </div>
        <div class="sidebar-tagline">
            CHURN &amp; CAMPAIGN ANALYTICS
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # DYNAMIC DATASET CONTROL
    # ---------------------------------------------------------
    # This is both the active-dataset indicator and the shortcut
    # to the Data & Upload page.

    dataset_label = (
        "●  CUSTOM DATA"
        if active_dataset == "Custom Data"
        else "●  DEMO DATASET"
    )

    st.sidebar.markdown(
        '<div class="sidebar-dataset-button">',
        unsafe_allow_html=True,
    )

    if st.sidebar.button(
        dataset_label,
        width="content",
        type="primary" if current_page == "Data & Upload" else "secondary",
        key="sidebar_dataset_control",
    ):
        _set_page("Data & Upload")

    st.sidebar.markdown(
        "</div>",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        '<div class="sidebar-divider"></div>',
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # HOME
    # ---------------------------------------------------------

    if st.sidebar.button(
        "⌂  Home Page",
        width="stretch",
        type="primary" if current_page == "Home Page" else "secondary",
        key="sidebar_home",
    ):
        _set_page("Home Page")

    st.sidebar.markdown(
        '<div class="sidebar-divider"></div>',
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # ---------------------------------------------------------
    # CUSTOMER SEARCH
    # ---------------------------------------------------------

    if st.sidebar.button(
        "⌕  Customer Search",
        width="stretch",
        type="primary" if current_page == "Customer Search" else "secondary",
        key="sidebar_customer_search",
    ):
        _set_page("Customer Search")

    st.sidebar.markdown(
        '<div class="sidebar-divider"></div>',
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # MODEL QUALITY
    # ---------------------------------------------------------

    st.sidebar.markdown(
        '<div class="sidebar-section-label">MODEL QUALITY</div>',
        unsafe_allow_html=True,
    )

    if st.sidebar.button(
        "◌  Model Diagnostics",
        width="stretch",
        type="primary" if current_page == "Model Diagnostics" else "secondary",
        key="sidebar_model_diagnostics",
    ):
        _set_page("Model Diagnostics")

    if st.sidebar.button(
        "▧  Data Quality",
        width="stretch",
        type="primary" if current_page == "Data Quality" else "secondary",
        key="sidebar_data_quality",
    ):
        _set_page("Data Quality")

    st.sidebar.markdown(
        '<div class="sidebar-divider"></div>',
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # ANALYTICS
    # ---------------------------------------------------------

    st.sidebar.markdown(
        '<div class="sidebar-section-label">ANALYTICS</div>',
        unsafe_allow_html=True,
    )

    analytics_pages = [
        (
            "▥  Customer Intelligence",
            "Customer Intelligence",
            "sidebar_customer_intelligence",
        ),
        (
            "⌁  Retention & Model Insights",
            "Retention & Model Insights",
            "sidebar_retention",
        ),
        (
            "◈  Campaign Performance",
            "Campaign Performance",
            "sidebar_campaign_performance",
        ),
        (
            "⌘  Campaign Affinity",
            "Campaign Affinity",
            "sidebar_campaign_affinity",
        ),
    ]

    for label, page_name, key in analytics_pages:
        if st.sidebar.button(
            label,
            width="stretch",
            type="primary" if current_page == page_name else "secondary",
            key=key,
        ):
            _set_page(page_name)

    st.sidebar.markdown(
        '<div class="sidebar-divider"></div>',
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # RETENTION
    # ---------------------------------------------------------

    st.sidebar.markdown(
        '<div class="sidebar-section-label">RETENTION</div>',
        unsafe_allow_html=True,
    )

    if st.sidebar.button(
        "◉  Economic Intelligence",
        width="stretch",
        type="primary" if current_page == "Economic Intelligence" else "secondary",
        key="sidebar_economic_intelligence",
    ):
        _set_page("Economic Intelligence")


def main():

    initialize_dataset_state()

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Home Page"

    render_sidebar()

    page = st.session_state["current_page"]

    # =====================================================
    # DATA & UPLOAD
    # =====================================================

    if page == "Data & Upload":
        render_data_upload_page()
        st.stop()

    # =====================================================
    # LOAD ACTIVE SOURCE DATA
    # =====================================================

    customers, transactions, campaigns, data_mode = get_active_dataset()

    # =====================================================
    # HOME PAGE
    # =====================================================

    if page == "Home Page":

        with st.spinner("Preparing customer intelligence..."):
            customer_analytics = load_active_customer_analytics(
                customers,
                transactions,
                campaigns,
                data_mode,
            )

        render_executive_overview(
            customers,
            transactions,
            campaigns,
            customer_analytics,
            data_mode,
        )

    # =====================================================
    # ECONOMIC INTELLIGENCE
    # =====================================================

    elif page == "Economic Intelligence":

        with st.spinner("Preparing customer intelligence..."):
            customer_analytics = load_active_customer_analytics(
                customers,
                transactions,
                campaigns,
                data_mode,
            )

        render_economic_intelligence(
            customer_analytics,
            transactions,
            campaigns,
        )

    # =====================================================
    # CUSTOMER INTELLIGENCE
    # =====================================================

    elif page == "Customer Intelligence":

        with st.spinner("Preparing customer intelligence..."):
            customer_analytics = load_active_customer_analytics(
                customers,
                transactions,
                campaigns,
                data_mode,
            )

        render_customer_segmentation(customer_analytics, customers, data_mode)

    # =====================================================
    # RETENTION & MODEL INSIGHTS
    # =====================================================

    elif page == "Retention & Model Insights":

        with st.spinner("Preparing retention and model insights..."):
            customer_analytics = load_active_customer_analytics(
                customers,
                transactions,
                campaigns,
                data_mode,
            )

        render_retention_model_insights(customer_analytics, customers, data_mode)

    # =====================================================
    # MODEL DIAGNOSTICS
    # =====================================================

    elif page == "Model Diagnostics":

        with st.spinner("Preparing model diagnostics..."):
            customer_analytics = load_active_customer_analytics(
                customers,
                transactions,
                campaigns,
                data_mode,
            )

        render_model_diagnostics_page(
            customer_analytics,
            customers,
            data_mode,
        )

    # =====================================================
    # CAMPAIGN PERFORMANCE
    # =====================================================

    elif page == "Campaign Performance":

        render_campaign_performance(campaigns)

    # =====================================================
    # CAMPAIGN AFFINITY
    # =====================================================

    elif page == "Campaign Affinity":

        render_campaign_affinity(campaigns)

    # =====================================================
    # DATA QUALITY
    # =====================================================

    elif page == "Data Quality":

        render_data_quality_page(
            customers,
            transactions,
            campaigns,
        )

    # =====================================================
    # CUSTOMER SEARCH
    # =====================================================

    elif page == "Customer Search":

        with st.spinner("Preparing customer analytics..."):
            customer_analytics = load_active_customer_analytics(
                customers,
                transactions,
                campaigns,
                data_mode,
            )

        search_data = prepare_customer_search_data(customer_analytics, customers)

        render_customer_search_page(search_data)
# APPLICATION ENTRY POINT
if __name__ == "__main__":
    main()
