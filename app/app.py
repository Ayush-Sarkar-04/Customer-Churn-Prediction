"""Streamlit entry point. Keep customer data in the current session."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "app"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pandas as pd
import streamlit as st

from src.analytics.pipeline import build_analytics_snapshot
from src.data.custom_pipeline import _get_observation_date
from src.ml.model_bundle import MODEL_FILES, model_metadata
from ui import S, navigation, tabs, report, go_to
from insights import overview, customers, economics
from planning import retention
from evidence import campaigns, diagnostics, management

st.set_page_config(
    page_title="Customer Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={},
)
st.html(ROOT / "app/tokens.css")
st.html(ROOT / "app/style.css")


@st.cache_data
def demo():
    base = ROOT / "data/training"
    return (
        [
            pd.read_csv(base / f"{name}.csv")
            for name in ("customers", "transactions", "campaigns")
        ],
        pd.read_csv(base / "customer_features_asof.csv"),
    )


def change_dataset():
    if S.dataset == "Custom" and "custom" not in S:
        go_to(6)


def main():
    for key in list(S):
        if key.startswith("plan_"):
            S[key] = S[key]
    if S.get("page") != 3:
        S.pop("editor_base", None)
    page = navigation()
    raw, features = demo()
    left, a, b, c = st.columns([2.65, 1.25, 1.58, 1.98], vertical_alignment="center")
    left.title(page, anchor=False)
    source_only = S.page == 6 or (S.page == 4 and S.stage < 2)
    left.caption(
        [
            "Portfolio health and next steps",
            "Segments and customer history",
            "Risk, value and revenue at stake",
            "Audience selection and budget",
            "Campaign response and evidence",
            "Model performance and errors",
            "Source files and coverage",
        ][S.page]
    )
    custom = (
        a.selectbox(
            "Dataset", ["Demo", "Custom"], key="dataset", on_change=change_dataset
        )
        == "Custom"
    )
    frames = S.get("custom") if custom else raw
    dates = sorted(features.observation_date.unique(), reverse=True)
    if custom:
        dates = (
            [str(_get_observation_date(*frames[1:]).date())]
            if frames
            else ["Upload required"]
        )
    date = b.selectbox(
        "Observation date",
        dates,
        disabled=custom or source_only or S.page == 5,
        key="date_custom" if custom else "date_demo",
    )
    model = c.selectbox(
        "Model",
        list(MODEL_FILES),
        index=list(MODEL_FILES).index(model_metadata()["selected_model"]),
        key="model",
        disabled=source_only,
    )
    tabs(page)
    context = (
        "Custom" if custom else "Synthetic demo",
        date,
        model,
        S.get("revision", 0) if custom else 0,
    )
    if S.get("context") != context:
        S.context = context
        S.pop("plan_segments", None)
        for key in [
            "snapshot",
            "target_result",
            "budget_result",
            "diagnostic_result",
            "campaign_result",
            "filters",
            "proposal",
            "editor_base",
        ]:
            S.pop(key, None)
    S.active_frames = frames
    if S.page == 6:
        management(frames, raw, custom)
    elif not frames:
        st.info(
            "No custom dataset is active. Validate and activate three CSV files in Data Management."
        )
        st.button("Open upload", on_click=go_to, args=(6,))
    else:
        if "snapshot" not in S and not source_only and S.page != 5:
            with st.spinner("Scoring the selected observation…"):
                S.snapshot = build_analytics_snapshot(
                    *frames,
                    features=None if custom else features,
                    observation_date=date,
                    model_name=model,
                )
        if not custom and date != dates[0] and S.page not in [4, 5]:
            st.caption(
                "Retrospective scoring with today’s saved model. This is not a historical backtest."
            )
        [overview, customers, economics, retention, campaigns, diagnostics][S.page](
            S.get("snapshot"), frames, custom
        )
    from ui import PAGES

    report(" · ".join([page, PAGES[page][S.stage], *context[:3]]))


try:
    main()
except (ValueError, FileNotFoundError, KeyError) as exc:
    st.error(
        "This view is unavailable. Check the selected data and coverage in Data Management."
    )
    st.text(str(exc))
