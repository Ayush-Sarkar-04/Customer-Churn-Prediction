"""Shared navigation, evidence panels and safe local exports."""

from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PAGES = {
    "Executive Overview": ["Briefing", "Business health", "Risks and actions"],
    "Customer Analysis": ["Intelligence", "Segmentation", "Customer search"],
    "Churn & Economics": ["Churn risk", "Future revenue", "Economic exposure"],
    "Retention Planning": ["Objective", "Targeting", "Budget", "Review"],
    "Campaign Intelligence": ["Performance", "Affinity", "Recommendations"],
    "Model Diagnostics": [
        "Overview",
        "Threshold analysis",
        "Calibration",
        "Failure analysis",
        "Segment audit",
        "Explainability",
    ],
    "Data Management": ["Upload", "Data quality", "Coverage", "Dataset preview"],
}
ICONS = [
    "bar_chart",
    "group",
    "payments",
    "track_changes",
    "campaign",
    "monitoring",
    "database",
]
S = st.session_state


def go_to(page, tab=0):
    S.page, S.stage = page, tab


def link(label, page, tab=0, **kwargs):
    st.button(label, on_click=go_to, args=(page, tab), **kwargs)


def navigation():
    if "page" not in S:
        go_to(0)
    with st.sidebar:
        if "compact_sidebar" not in S:
            S.compact_sidebar = False
        st.html('<div class="sidebar-compact-marker"></div>' if S.compact_sidebar else '<div class="sidebar-expanded-marker"></div>')
        st.button("Expand sidebar" if S.compact_sidebar else "Collapse sidebar", key="sidebar_toggle",
                  icon=":material/keyboard_double_arrow_right:" if S.compact_sidebar else ":material/keyboard_double_arrow_left:",
                  help="Expand sidebar" if S.compact_sidebar else None,
                  on_click=lambda: S.update(compact_sidebar=not S.compact_sidebar))
        st.html('<div class="brand">Customer<br>Intelligence</div>')
        with st.container(gap="xxsmall"):
            for i, page in enumerate(PAGES):
                if i in (0, 3, 5):
                    st.html(
                        '<div class="nav-section">'
                        + {0: "Intelligence", 3: "Decisions", 5: "System"}[i]
                        + "</div>"
                    )
                link(
                    "Overview" if i == 0 else page,
                    i,
                    key=f"nav{i}",
                    width="stretch",
                    type="primary" if i == S.page else "secondary",
                    icon=f":material/{ICONS[i]}:",
                    help=page if S.compact_sidebar else None,
                )
    return list(PAGES)[S.page]


def tabs(page):
    with st.container(key="tabs", horizontal=True, gap="small"):
        for j, title in enumerate(PAGES[page]):
            link(
                title,
                S.page,
                j,
                key=f"tab{S.page}_{j}",
                type="primary" if j == S.stage else "secondary",
            )
    S.report = []


def fmt(value):
    if pd.isna(value):
        return "Unavailable"
    return f"{value:,.2f}"


def save(text):
    S.report.append(escape(str(text)))


def metrics(*pairs):
    cells = "".join(
        f"<div>{escape(label)}<strong>{escape(str(value))}</strong></div>"
        for label, value in pairs
    )
    st.html(f'<div class="strip">{cells}</div>')
    save(" · ".join(f"{label} {value}" for label, value in pairs))


def objective(title, detail):
    st.header(title, anchor=False)
    st.html(f'<div class="purpose">{escape(detail)}</div>')
    save(title + " — " + detail)


def notes(finding, outcome, action, limit):
    body = (
        f"<strong>{escape(str(finding))}</strong><p>{escape(str(outcome))}</p>"
        f'<p class="application">{escape(str(action))}</p>'
        f"<small>{escape(str(limit))}</small>"
    )
    S.report.append(body)
    st.html('<div class="notes">' + body + "</div>")


def csv_bytes(df):
    safe = df.copy()
    for col in safe.select_dtypes(include=["object", "string", "category"]):
        safe[col] = safe[col].map(
            lambda x: (
                "'" + x
                if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@"))
                else x
            )
        )
    safe.columns = [
        ("'" if str(c).lstrip().startswith(("=", "+", "-", "@")) else "") + str(c)
        for c in safe
    ]
    return safe.to_csv(index=False).encode("utf-8-sig")


def columns(df):
    config = {}
    for col in df:
        label = (
            str(col)
            .replace("_", " ")
            .capitalize()
            .replace(" id", " ID")
            .replace("90d", "90 days")
            .replace(" pct", " (%)")
        )
        label = {
            "customer_id": "Customer ID",
            "customer_segment": "Segment",
            "churn_probability": "Churn risk",
            "revenue_exposure_90d": "90-day exposure",
            "future_value_estimate_90d": "90-day revenue",
            "retention_priority_score": "Priority",
            "roc_auc": "ROC AUC",
            "pr_auc": "PR AUC",
            "f1_score": "F1",
            "churn_probability_pct": "Risk (%)",
        }.get(col, label)
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            config[col] = st.column_config.DateColumn(label, format="DD MMM YYYY")
        elif (
            pd.api.types.is_numeric_dtype(df[col])
            and (
                str(col).endswith("_rate")
                or col
                in (
                    "churn_probability",
                    "threshold",
                    "precision",
                    "recall",
                    "predicted",
                    "actual",
                    "accuracy",
                )
            )
            and col != "threshold"
        ):
            config[col] = st.column_config.NumberColumn(label, format="percent")
        elif pd.api.types.is_float_dtype(df[col]):
            config[col] = st.column_config.NumberColumn(
                label,
                format=(
                    "%.4f"
                    if col
                    in (
                        "threshold",
                        "pr_auc",
                        "roc_auc",
                        "brier_score",
                        "f1_score",
                        "native",
                        "permutation_pr_auc",
                    )
                    else "%.2f"
                ),
            )
        else:
            config[col] = st.column_config.Column(label, pinned=col == "customer_id")
    return config


def table(df, name, key=None):
    if df.empty:
        st.info("No matching rows. Adjust the filters or select another snapshot.")
        return
    st.dataframe(
        df,
        column_config=columns(df),
        hide_index=True,
        width="stretch",
        height=min(400, 42 + 36 * len(df)),
    )
    st.download_button(
        "Download " + name + " · CSV",
        lambda: csv_bytes(df),
        name.replace(" ", "_") + ".csv",
        "text/csv",
        on_click="ignore",
        key="csv_" + (key or name),
    )


def report(context):
    if not S.report:
        return
    body = "<hr>".join(S.report)
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{escape(context)}</title>
    <style>body{{max-width:52rem;margin:3rem auto;color:#352a25;font:18px/1.5 Times,serif}}
    hr{{border:0;border-top:1px solid #ad8b54}}h1{{color:#933e23}}</style>
    <h1>Customer Intelligence</h1><h2>{escape(context)}</h2>{body}</html>"""
    st.download_button(
        "Printable summary · HTML",
        html,
        "analysis.html",
        "text/html",
        on_click="ignore",
    )


@st.fragment
def bars(df, category, measure, label, key, second=None):
    if len(df) > 30:
        st.caption(
            "Chart shows the first 30 categories. The source table includes all categories."
        )
    fig = go.Figure()
    number = (
        ",.0f"
        if measure in ("high_risk", "customers", "delivered", "campaigns_delivered")
        else ".3f" if measure == "permutation_pr_auc" else ",.2f"
    )
    for field, color in [(measure, "#95692F"), (second, "#933E23")]:
        if field:
            fig.add_bar(
                x=df[field].head(30),
                y=df[category].head(30).astype(str).str.replace("_", " ", regex=False).str.replace(r"(?<!^)(?=[A-Z])", " ", regex=True),
                orientation="h",
                name=field.replace("_", " ").title(),
                marker_color=(
                    color
                    if second
                    else [
                        "#933E23" if v == df[field].max() else "#997344"
                        for v in df[field].head(30)
                    ]
                ),
                texttemplate="%{x:" + number + "}",
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y} · %{x:"
                + number
                + "}<extra>%{fullData.name}</extra>",
            )
    fig.update_layout(
        title=dict(text=escape(label), font_size=19),
        height=min(1150, max(280, 130 + (64 if second else 45) * min(24, len(df)))),
        margin=dict(l=16, r=100, t=70, b=55, pad=8),
        bargap=0.32,
        bargroupgap=0.18,
        font=dict(family="Times New Roman, Times, serif", size=16, color="#352A25"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(autorange="reversed", automargin=True, ticklabelstandoff=12, tickfont=dict(size=15)),
        xaxis=dict(gridcolor="#ded3c2", rangemode="tozero", automargin=True, ticklabelstandoff=10),
        legend=dict(orientation="h", y=-0.2),
        clickmode="event+select",
    )
    chart_key = f"{key}_{S.page}_{S.stage}_{S.context}"
    event = st.plotly_chart(
        fig,
        key=chart_key,
        theme=None,
        on_select="rerun",
        config={
            "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d", "autoScale2d", "select2d"],
        },
    )
    rows = sorted({i for i in event.selection.point_indices if 0 <= i < len(df)})
    panel = st.expander(
        "Chart data and filters",
        expanded=bool(rows),
        key=chart_key + "_details",
        on_change="rerun",
    )
    if not panel.open and not rows:
        return
    with panel:
        chosen = st.multiselect(
            "Show categories", df[category].tolist(), key=chart_key + "_filter"
        )
        subset = (
            df[df[category].isin(chosen)] if chosen else df.iloc[rows] if rows else df
        )
        table(subset, key + " values")


def diagnostic_plot(frame, cutoff=None):
    fig = go.Figure()
    if cutoff is None:
        fig.add_scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="#74614e", dash="dot"),
            name="Perfect calibration",
        )
        fig.add_scatter(
            x=frame.predicted,
            y=frame.actual,
            customdata=frame.customers,
            mode="lines+markers",
            line=dict(color="#933E23"),
            name="Observed",
            hovertemplate="Predicted %{x:.1%} · observed %{y:.1%}<br>%{customdata} customers<extra></extra>",
        )
        x, y = "Mean predicted probability", "Observed churn"
    else:
        for field, color, symbol in [
            ("precision", "#933E23", "circle"),
            ("recall", "#526c55", "diamond"),
        ]:
            fig.add_scatter(
                x=frame.cutoff.astype(float),
                y=frame[field],
                name=field.title(),
                mode="lines+markers",
                marker_symbol=symbol,
                line=dict(color=color),
                hovertemplate="%{x:.2%} cutoff · %{y:.1%}<extra>%{fullData.name}</extra>",
            )
        fig.add_vline(x=cutoff, line_color="#775932", line_dash="dot")
        x, y = f"Threshold · dotted line at {cutoff:.2%}", "Score"
    axis = dict(tickformat=".0%", range=[-0.02, 1.02], gridcolor="#e2d8c6")
    fig.update_layout(
        height=390,
        margin=dict(t=65, b=75, l=85, r=35, pad=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Times New Roman, Times, serif", size=16, color="#352A25"),
        legend=dict(orientation="h", y=1.13),
        xaxis=dict(title=x, **axis),
        yaxis=dict(title=y, **axis),
    )
    st.plotly_chart(fig, theme=None, config={"displaylogo": False})
