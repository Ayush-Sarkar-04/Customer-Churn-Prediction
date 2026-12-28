"""Customer, economic and executive views over the same observation."""

from html import escape
import pandas as pd
import streamlit as st

from src.data.dates import parse_project_dates
from ui import columns, S, bars, fmt, link, metrics, notes, objective, save, table

SEG = "customer_segment"
EXP = "revenue_exposure_90d"
FUT = "future_value_estimate_90d"
RISK = "churn_probability"
LIMIT = "Exposure estimates potential revenue at risk. An intervention may recover only part of it or none."


def groups(df, field=SEG):
    return df.groupby(field, as_index=False).agg(
        customers=("customer_id", "size"),
        risk_pct=(RISK, lambda x: 100 * x.mean()),
        high_risk=(RISK, lambda x: x.ge(0.5).sum()),
        known=(EXP, "count"),
        exposure=(EXP, lambda x: x.sum(min_count=1)),
        future=(FUT, lambda x: x.sum(min_count=1)),
    )


def analysis(df, measure, label, title, purpose, action, limit, field=SEG):
    objective(title, purpose)
    agg = groups(df, field).sort_values(measure, ascending=False)
    known = agg.dropna(subset=[measure])
    if known.empty:
        st.info(
            "No estimates are available. Review purchase history and coverage before ranking customers."
        )
        save("No estimates available.")
        return
    lead = known.iloc[0]
    a, b = st.columns([1.05, 1], gap="large")
    with a:
        bars(known, field, measure, label, "segments")
    with b:
        value = lead[measure]
        tied = known[measure].eq(value).sum()
        display = fmt(value)
        if measure in ("customers", "high_risk"):
            display = f"{int(value):,} customers"
        elif measure == "risk_pct":
            display += "%"
        finding = (
            f"{lead[field]} leads with {display}."
            if tied == 1
            else f"{tied} groups share the highest value of {display}."
        )
        share = value / known[measure].sum() if known[measure].sum() > 0 else None
        outcome = (
            f"The leading group accounts for {share:.1%} of the measured total."
            if share is not None and measure != "risk_pct" and tied == 1
            else f"{len(known)} of {len(agg)} groups have comparable values. Review the group sizes before choosing a target."
        )
        notes(finding, outcome, action, limit)
    with st.expander("All groups and estimate coverage"):
        table(agg, "group breakdown")


def overview(df, frames, custom):
    questions = [
        "How healthy is the customer base, and where is revenue exposed?",
        "Which customer relationships shape the business?",
        "Where should we investigate elevated churn risk?",
    ]
    st.html('<div class="story-question">'+questions[S.stage]+'</div>')
    if S.stage == 0:
        eligible = groups(df).dropna(subset=["exposure"]).sort_values("exposure", ascending=False)
        if eligible.empty:
            finding = "Revenue exposure estimates are unavailable for this snapshot."
        else:
            lead = eligible.iloc[0]
            total_known = eligible.exposure.sum()
            finding = (f"The {lead.customer_segment} segment accounts for {lead.exposure / total_known:.1%} of known revenue exposure."
                       if total_known > 0 else "Known revenue exposure is zero across the customer segments.")
    elif S.stage == 1:
        ranking = groups(df).sort_values("customers",ascending=False)
        lead = ranking.iloc[0]
        finding = f"{lead.customer_segment} is the largest segment, with {int(lead.customers):,} customers."
    else:
        finding = f"{df[RISK].ge(.5).sum():,} customers have a churn probability of at least 50%."
    st.html('<div class="story-finding">'+escape(finding)+'</div>')
    save(questions[S.stage] + " " + finding)
    total = df[EXP].sum(min_count=1)
    high = int(df[RISK].ge(0.5).sum())
    covered = df[EXP].notna().mean()
    brief = (
        f"{df[EXP].isna().sum():,} customers lack an exposure estimate. Review them separately before setting a budget."
        if df[EXP].isna().any()
        else "All customers have exposure estimates for this observation."
    )
    if S.stage == 0:
        st.warning(brief) if df[EXP].isna().any() else st.caption(brief)
    save(brief)
    metrics(
        ("Customers", f"{len(df):,}"),
        ("High risk (≥ 50%)", f"{high:,}"),
        ("Known 90-day exposure" if custom else "Known exposure (₹ · 90d)", fmt(total)),
        ("Exposure coverage", f"{covered:.1%}"),
    )
    if S.stage == 0:
        analysis(
            df,
            "exposure",
            "Known 90-day exposure by segment",
            "Where is revenue exposure concentrated?",
            "Find the customer segments that account for the most known exposure.",
            "Compare the leading segments in Retention Planning before allocating spend.",
            LIMIT,
        )
        st.html('<div class="story-bridge">Exposure tells one part of the story. Next, consider how many customers show elevated churn risk.</div>')
        objective("How many customers need closer attention?", "Compare the size of the high-risk group with the available exposure estimates.")
        high_group = df[df[RISK] >= 0.5]
        known = high_group[EXP].notna().sum()
        missing = high_group[EXP].isna().sum()
        risk_exposure = high_group[EXP].sum(min_count=1)
        metrics(("High-risk customers", f"{len(high_group):,}"), ("With estimates", f"{known:,}"), ("Missing estimates", f"{missing:,}"))
        notes(
            f"{len(high_group):,} customers have churn probability of at least 50%.",
            f"Known 90-day exposure for this group is {fmt(risk_exposure)}." if known else "Exposure is unavailable for this group.",
            "Compare risk-based and exposure-based shortlists before deciding whom to contact.",
            "The 50% risk band differs from the saved model's decision threshold. Exposure is an estimate, not expected savings.",
        )
        link("Compare retention strategies →", 3, 1, type="primary")
    elif S.stage == 1:
        analysis(
            df,
            "customers",
            "Customers by segment",
            "Which relationships shape the business?",
            "Measure the size of each recency, frequency and monetary value (RFM) group.",
            "Check whether the largest group also drives revenue exposure.",
            "Segment size alone cannot establish value or future churn.",
        )
        st.html('<div class="story-bridge">Size shows where relationships are concentrated. Segment-level risk helps decide where to investigate next.</div>')
        link("Explore customer segments →", 1, 1, type="primary")
    else:
        analysis(
            df,
            "high_risk",
            "Customers with risk ≥ 50%",
            "Where should outreach start?",
            "Locate the largest high-risk populations.",
            "Compare risk and exposure lists before choosing who to contact.",
            "50% defines the high-risk band. The model uses a separate decision threshold.",
        )
        st.html('<div class="story-bridge">A high-risk population is a starting point. Compare it with revenue exposure before selecting a strategy.</div>')
        link("Compare target lists →", 3, 1, type="primary")


def browser(df, name):
    if df.empty:
        st.info("No customers selected. Check eligibility, limits and budget.")
        return
    data = df.copy()
    if "churn_probability_pct" in data:
        data["risk_level"] = pd.cut(
            data.churn_probability_pct,
            [-1, 25, 50, 75, 101],
            right=False,
            labels=["Low", "Medium", "High", "Very High"],
        )
    a, b, c = st.columns(3)
    query = a.text_input("Find customer ID", key=name + "query")
    segment = b.multiselect("Segments", sorted(data[SEG].unique()), key=name + "seg")
    risk = c.multiselect(
        "Risk bands", ["Low", "Medium", "High", "Very High"], key=name + "band"
    )
    data = data[
        data.customer_id.astype(str).str.contains(query, case=False, regex=False)
    ]
    if segment:
        data = data[data[SEG].isin(segment)]
    if risk:
        data = data[data.risk_level.isin(risk)]
    preferred = [
        "rank",
        "customer_id",
        SEG,
        "risk_level",
        "churn_probability_pct",
        RISK,
        EXP,
        FUT,
        "retention_priority_score",
        "explanation",
    ]
    with st.popover("Choose columns", icon=":material/view_column:"):
        cols = st.multiselect(
            "Visible columns",
            data.columns.tolist(),
            default=[x for x in preferred if x in data],
            key=name + "cols",
        )
    if data.empty:
        st.info("No customers match. Clear one or more filters.")
        return
    st.caption(
        f"{len(data):,} matches · Sort by selecting a column heading. CSV uses the filtered rows in original order."
    )
    view = data[cols or ["customer_id"]]
    from ui import csv_bytes

    grid = st.dataframe(
        view,
        column_config=columns(view),
        hide_index=True,
        width="stretch",
        height=min(360, 45 + 36 * len(view)),
        on_select="rerun",
        selection_mode="single-row",
        key=name + "grid",
    )
    st.download_button(
        "Filtered customers · CSV",
        lambda: csv_bytes(view),
        name + ".csv",
        "text/csv",
        key=name + "export",
        on_click="ignore",
    )
    chosen = st.selectbox(
        "Inspect customer", data.customer_id.tolist(), index=None, key=name + "profile"
    )
    if chosen is None and grid.selection.rows and grid.selection.rows[0] < len(data):
        chosen = data.iloc[grid.selection.rows[0]].customer_id
    if chosen is not None:
        profile(chosen, name)


def history(df, field):
    return df[parse_project_dates(df[field]) <= pd.Timestamp(S.context[1])].copy()


def profile(chosen, source):
    row = S.snapshot[S.snapshot.customer_id.astype(str) == str(chosen)].iloc[0]
    st.subheader("Customer profile")
    metrics(
        ("Segment", row[SEG]),
        ("Churn probability", f"{row[RISK]:.1%}"),
        ("Estimated revenue", fmt(row[FUT])),
        ("Exposure", fmt(row[EXP])),
    )
    notes(
        f"{row.frequency:g} purchases and {row.recency:g} days of recency.",
        f"Risk band — {row.risk_level}. Retention priority — {row.retention_priority}.",
        "Review purchase timing and prior contacts before outreach.",
        "Campaign history shows sends only. Response timing may be unknown.",
    )
    frames = S.active_frames
    for frame, field, name in zip(
        frames,
        ["registration_date", "transaction_date", "campaign_date"],
        ["registration", "transactions", "campaign sends"],
    ):
        with st.expander(name.title()):
            subset = history(frame[frame.customer_id == chosen], field)
            if field == "campaign_date":
                subset = subset[
                    [
                        x
                        for x in [
                            "campaign_id",
                            "campaign_date",
                            "campaign_type",
                            "sent",
                            "campaign_cost",
                        ]
                        if x in subset
                    ]
                ]
            table(subset, name, key=source + name)


def customers(df, frames, custom):
    if S.stage != 2:
        st.html('<div class="story-question">Which customers shape the business, and where does their risk differ?</div>')
        stats = groups(df).sort_values("customers", ascending=False)
        lead = stats.iloc[0]
        st.html('<div class="story-finding">'+escape(f"{lead.customer_segment} is the largest segment, with {int(lead.customers):,} customers.")+'</div>')
        st.caption("Start with the customer mix, then compare risk across segments and investigate individual profiles.")
    if S.stage == 2:
        objective(
            "Which customer needs a closer look?",
            "Select a row to inspect a profile. An ID chosen below the table takes priority.",
        )
        save(
            f"{len(df):,} customers · {df[RISK].ge(.5).sum():,} in the highest two risk bands."
        )
        browser(
            df[
                [
                    "customer_id",
                    SEG,
                    "risk_level",
                    RISK,
                    EXP,
                    FUT,
                    "frequency",
                    "recency",
                    "monetary",
                    "retention_priority_score",
                    "rfm_score",
                    "average_bill",
                    "customer_tenure",
                ]
            ],
            "customers",
        )
    elif S.stage == 1:
        analysis(
            df,
            "risk_pct",
            "Mean churn probability (%)",
            "How does churn risk vary by segment?",
            "Compare average risk independently of group size.",
            "Check smaller segments against their total exposure.",
            "A segment average can hide substantial variation between customers.",
        )
        link("Find customers →", 1, 2)
    else:
        metrics(
            ("Median recency (days)", fmt(df.recency.median())),
            ("Median purchases", fmt(df.frequency.median())),
            ("Historical sales", fmt(df.monetary.sum(min_count=1))),
        )
        analysis(
            df,
            "customers",
            "Customers by retention priority",
            "How large is each priority group?",
            "Size the outreach workload using historical purchasing and predicted risk.",
            "Compare these groups with a budget-constrained shortlist.",
            "Priority is a ranking score, not a probability.",
            "retention_priority",
        )
        link("Simulate a budget →", 3, 2)


def economics(df, frames, custom):
    st.html('<div class="story-question">How do churn risk and customer value shape retention priorities?</div>')
    known = df[EXP].notna().sum()
    st.html('<div class="story-finding">'+escape(f"Exposure is available for {known:,} of {len(df):,} customers.")+'</div>')
    if known < len(df):
        st.warning(f"{len(df)-known:,} customers have no exposure estimate. Comparisons cover known estimates only.")
    st.caption("Compare risk first, then examine future revenue and the portion estimated to be exposed.")
    if S.stage == 0:
        metrics(
            ("Mean risk", f"{df[RISK].mean():.1%}"),
            ("Model flags", int(df.churn_prediction.sum())),
            ("Risk ≥ 50%", int(df[RISK].ge(0.5).sum())),
        )
        analysis(
            df,
            "customers",
            "Customers by probability band",
            "How widespread is elevated risk?",
            "Separate model decisions from fixed risk bands.",
            "Review false positives before broadening outreach.",
            "Risk bands start at 0%, 25%, 50% and 75%. Model flags use the saved threshold.",
            "risk_level",
        )
        link("Inspect model quality →", 5)
    else:
        future = S.stage == 1
        field = FUT if future else EXP
        metrics(
            ("Known total", fmt(df[field].sum(min_count=1))),
            ("Estimated customers", df[field].count()),
            ("Missing", df[field].isna().sum()),
        )
        analysis(
            df,
            "future" if future else "exposure",
            "Estimated 90-day revenue" if future else "Known exposure",
            (
                "Where might revenue come from?"
                if future
                else "Which segments carry economic risk?"
            ),
            (
                "Compare 90-day estimates from purchase history."
                if future
                else "Weight estimated revenue by churn probability."
            ),
            "Review customer-level estimates and missing history before planning.",
            "Historical purchase rates may change." if future else LIMIT,
        )
        detail = st.expander(
            "Customer estimates and historical costs",
            on_change="rerun",
            key="economics" + str(S.stage),
        )
        if not detail.open:
            link("Compare target lists →", 3, 1)
            return
        with detail:
            complete = df.dropna(subset=[FUT, EXP])
            if not complete.empty:
                top = complete.nlargest(10, field)
                bars(
                    top,
                    "customer_id",
                    field,
                    "Top estimates by customer",
                    "top estimates",
                )
                notes(
                    f"The displayed estimates total {fmt(top[field].sum())}.",
                    f"{len(top)} customers appear in this comparison.",
                    "Check the inputs for large individual estimates before committing spend.",
                    LIMIT,
                )
                if not future and complete[EXP].max() > 0:
                    import plotly.express as px

                    fig = px.scatter(
                        complete,
                        x=RISK,
                        y=FUT,
                        size=EXP,
                        hover_name="customer_id",
                        labels={
                            RISK: "Churn probability",
                            FUT: "Estimated 90-day revenue",
                            EXP: "Exposure",
                        },
                    )
                    fig.update_traces(marker_color="#933E23")
                    fig.update_layout(
                        font_family="Times New Roman, Times, serif",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="#faf7f0",
                        font_color="#352a25",
                        margin=dict(l=85, r=35, t=55, b=75, pad=6),
                        height=420,
                    )
                    st.plotly_chart(fig, theme=None)
                    st.write(
                        "Bubble size represents exposure. Use the table below to compare customers with similar risk but different revenue estimates."
                    )
                spend = (
                    df.groupby(SEG, as_index=False)
                    .historical_campaign_cost.sum()
                    .sort_values("historical_campaign_cost", ascending=False)
                )
                bars(
                    spend,
                    SEG,
                    "historical_campaign_cost",
                    "Historical campaign spend",
                    "spend",
                )
                notes(
                    f"Recorded spend totals {fmt(spend.historical_campaign_cost.sum())}.",
                    f"Largest recorded segment spend — {fmt(spend.historical_campaign_cost.max())}.",
                    "Compare historical allocations with current priorities.",
                    "Current segments may differ from segments at send time.",
                )

            st.write(
                "Compare the estimation window with previous spending. Historical campaign cost is reported separately from exposure."
            )
            table(
                df[
                    [
                        "customer_id",
                        SEG,
                        "future_value_method",
                        "future_value_data_status",
                        FUT,
                        RISK,
                        EXP,
                        "economic_priority_score",
                        "economic_priority_tier",
                        "historical_campaign_cost",
                    ]
                ].sort_values(field, ascending=False),
                "estimates",
            )
        link("Compare target lists →", 3, 1)
