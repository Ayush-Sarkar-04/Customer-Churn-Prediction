"""Shared dashboard presentation helpers."""
import streamlit as st

from config import (
    COLOR_BACKGROUND, COLOR_TEXT, COLOR_TEXT_MUTED, COLOR_WHITE,
    COLOR_BORDER, COLOR_SURFACE, COLOR_SURFACE_ALT, COLOR_GRID, COLOR_PRIMARY,
    COLOR_SECONDARY, COLOR_TERTIARY,
)

CHART_FONT = "Arial"

CHART_LAYOUT = {
    "font": {
        "family": CHART_FONT,
        "color": COLOR_TEXT,
    },
    "paper_bgcolor": COLOR_BACKGROUND,
    "plot_bgcolor": COLOR_BACKGROUND,
    "margin": {
        "l": 45,
        "r": 25,
        "t": 30,
        "b": 45,
    },
    "hoverlabel": {
        "bgcolor": COLOR_SURFACE,
        "font": {
            "color": COLOR_TEXT,
            "family": CHART_FONT,
        },
        "bordercolor": COLOR_BORDER,
    },
}


def apply_chart_style(fig):
    """
    Apply the application's global chart styling.
    """

    fig.update_layout(**CHART_LAYOUT)

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=COLOR_BORDER,
        tickfont={
            "color": COLOR_TEXT_MUTED,
            "family": CHART_FONT,
        },
        title_font={
            "color": COLOR_TEXT_MUTED,
            "family": CHART_FONT,
        },
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLOR_GRID,
        zeroline=False,
        linecolor=COLOR_BORDER,
        tickfont={
            "color": COLOR_TEXT_MUTED,
            "family": CHART_FONT,
        },
        title_font={
            "color": COLOR_TEXT_MUTED,
            "family": CHART_FONT,
        },
    )

    return fig


def render_kpi_card(title, value, description, accent_color=COLOR_PRIMARY):
    """Render a compact product-style KPI card."""
    with st.container(border=True):
        st.markdown(
            f"""
            <div style="height:3px;background:{accent_color};margin:-1rem -1rem 0 -1rem;
                        border-radius:8px 8px 0 0;"></div>
            <div style="padding-top:8px;">
                <div style="font-size:11px;font-weight:700;letter-spacing:.08em;
                            color:{COLOR_TEXT_MUTED};">{title}</div>
                <div style="font-size:25px;font-weight:700;line-height:1.25;
                            color:{COLOR_WHITE};margin-top:5px;">{value}</div>
                <div style="font-size:11px;color:{COLOR_TEXT_MUTED};margin-top:5px;">
                    {description}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_page_header(title, description):
    """Render the consistent product header used across analytical pages."""
    active_dataset = st.session_state.get("active_dataset", "Demo Dataset")
    badge_color = COLOR_PRIMARY if active_dataset == "Custom Data" else COLOR_TERTIARY

    left, right = st.columns([5.5, 1.5], vertical_alignment="center")
    with left:
        st.markdown(
            f'<div style="font-size:31px;font-weight:750;letter-spacing:-.03em;">{title}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="font-size:13px;color:{COLOR_TEXT_MUTED};margin-top:4px;">{description}</div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""<div style="text-align:right;margin-top:4px;">
                <span style="display:inline-block;padding:5px 10px;border-radius:14px;
                background:{COLOR_SURFACE_ALT};border:1px solid {COLOR_BORDER};
                color:{badge_color};font-size:11px;font-weight:700;">
                {active_dataset.upper()}
                </span>
            </div>""",
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div style="height:1px;background:{COLOR_BORDER};margin:16px 0 20px;"></div>',
        unsafe_allow_html=True,
    )


def render_themed_table(dataframe):
    """Render a dataframe as a theme-controlled HTML table."""
    if dataframe is None or dataframe.empty:
        st.info("No data available.")
        return

    st.markdown(
        '<div class="app-table-wrap">'
        + dataframe.to_html(
            index=False,
            classes="app-table",
            border=0,
            escape=True,
        )
        + '</div>',
        unsafe_allow_html=True,
    )

