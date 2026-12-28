"""Independent targeting and budget scenarios, persisted only for this session."""

from html import escape
import pandas as pd
import streamlit as st

from src.analytics.targeting import Selection, compare_targeting
from src.analytics.budget_simulator import BudgetScenario, simulate_retention_budget
from insights import browser, LIMIT
from ui import S, fmt, link, metrics, notes, objective, save, table

STRATEGIES = ["risk", "exposure", "retention_priority"]


def summaries(results, name):
    valid = {}
    for label, result in results.items():
        if "error" in result:
            st.error(f"{label} — {result['error']}")
        else:
            valid[label] = result["summary"]
    if not valid:
        st.info("No valid scenarios. Correct the inputs and run again.")
        return
    if len(valid) <= 3:
        for col, (label, summary) in zip(st.columns(len(valid)), valid.items()):
            with col:
                st.html("<h3>" + escape(label) + "</h3>")
                st.write(
                    f"Selected **{summary['selected_customers']:,}** of {summary['eligible_customers']:,}"
                )
                st.write(
                    "Mean risk (%) · " + fmt(summary["average_churn_probability_pct"])
                )
                st.write(
                    "Known exposure · " + fmt(summary["known_revenue_exposure_90d"])
                )
                st.write(f"Missing estimates · {summary['exposure_estimates_missing']}")
                if "spent" in summary:
                    if summary["budget"]:
                        st.progress(
                            summary["spent"] / summary["budget"],
                            text=f'{summary["spent"]/summary["budget"]:.0%} of budget used',
                        )
                    st.write(
                        f"Spent {summary['spent']:,} · Left {summary['remaining_budget']:,}"
                    )
    frame = (
        pd.DataFrame.from_dict(valid, orient="index")
        .rename_axis("alternative")
        .reset_index()
    )
    for label, row in valid.items():
        save(
            label
            + " — "
            + ", ".join(f"{k.replace('_',' ')} {v}" for k, v in row.items())
        )
    if len(valid) <= 3:
        with st.expander("Full " + name + " comparison"):
            table(frame, name + " summary")
    else:
        table(frame, name + " summary")
    detail = st.expander(
        "Inspect and export " + name + " customers",
        key=name + "inspect",
        on_change="rerun",
    )
    if not detail.open:
        return
    with detail:
        selected = st.selectbox("Alternative", list(valid), key=name + "choice")
        browser(results[selected]["customers"], name)


def targeting(df, segments, limits):
    objective(
        "Who changes when the goal changes?",
        "Compare churn probability and 90-day exposure. Percentages use each eligible pool and round half up.",
    )
    picks = []
    for col, strategy in zip(st.columns(2), STRATEGIES[:2]):
        with col:
            mode = st.selectbox(
                strategy.title() + " selection",
                ["count", "percentage"],
                key="plan_" + strategy,
            )
            size = (
                st.number_input(
                    strategy.title() + " " + mode,
                    1,
                    None,
                    None if "plan_" + strategy + mode in S else 10,
                    key="plan_" + strategy + mode,
                )
                if mode == "count"
                else st.number_input(
                    strategy.title() + " %",
                    0.01,
                    100.0,
                    None if "plan_" + strategy + mode in S else 10.0,
                    key="plan_" + strategy + mode,
                )
            )
            picks.append(Selection(mode, size, limits[strategy]))
    signature = (segments, picks)
    if st.button("Compare customers", type="primary"):
        S.pop("target_result", None)
        try:
            S.target_result = signature, compare_targeting(
                df, *picks, segments=segments
            )
        except ValueError as exc:
            st.warning(str(exc))
    if "target_result" not in S:
        return
    old, result = S.target_result
    if old != signature:
        S.pop("target_result")
        st.info("Inputs changed. Compare again to update the lists.")
        return
    overlap = result["overlap"]
    st.html(f'<div class="story-finding">{overlap["both"]:,} customers appear on both target lists.</div>')
    st.caption("These lists reflect the current selection. Continue to Budget to compare independent scenarios.")
    metrics(
        ("Both lists", overlap["both"]),
        ("Risk only", overlap["risk_only"]),
        ("Exposure only", overlap["exposure_only"]),
    )
    notes(
        f"{overlap['both']} customers appear on both lists.",
        f"{overlap['risk_only']+overlap['exposure_only']} appear on only one list.",
        "Use risk to prioritize likely departures or exposure to prioritize estimated revenue at risk. Check missing estimates first.",
        LIMIT,
    )
    summaries({k: result[k] for k in STRATEGIES[:2]}, "targeting")


def budget(df, segments, limits):
    objective(
        "How far will the budget stretch?",
        "Compare independent plans at a shared cost per contact. Leave the customer cap blank for no limit.",
    )
    cost = st.number_input(
        "Intervention cost per customer",
        0,
        None,
        None if "plan_cost" in S else 100,
        key="plan_cost",
    )
    if "proposal" not in S:
        S.proposal = pd.DataFrame(
            {
                "name": ["Risk", "Exposure", "Priority"],
                "strategy": STRATEGIES,
                "budget": [10000] * 3,
                "customer_cap": pd.Series([None] * 3, dtype="Int64"),
            }
        )
    if "editor_base" not in S:
        S.editor_base = S.proposal.copy()
    cc = st.column_config
    S.proposal = st.data_editor(
        S.editor_base,
        num_rows="dynamic",
        hide_index=True,
        key="scenario_editor",
        width="stretch",
        column_config={
            "name": cc.TextColumn("Unique scenario", required=True),
            "strategy": cc.SelectboxColumn(
                "Strategy", options=STRATEGIES, required=True
            ),
            "budget": cc.NumberColumn("Budget", min_value=0, step=1, required=True),
            "customer_cap": cc.NumberColumn("Customer cap", min_value=1, step=1),
        },
    )
    scenarios = [
        BudgetScenario(
            str(r.name).strip() if pd.notna(r.name) else "",
            r.strategy,
            r.budget,
            None if pd.isna(r.customer_cap) else int(r.customer_cap),
        )
        for r in S.proposal.itertuples()
    ]
    signature = (segments, limits, cost, scenarios)
    if st.button("Run simulation", type="primary"):
        S.pop("budget_result", None)
        try:
            S.budget_result = signature, simulate_retention_budget(
                df, scenarios, cost, thresholds=limits, segments=segments
            )
        except ValueError as exc:
            st.warning(str(exc))
    if "budget_result" in S and S.budget_result[0] != signature:
        S.pop("budget_result")
        st.info("Inputs changed. Run the simulation again before review.")
    if "budget_result" in S:
        show_budget(S.budget_result[1])


def show_budget(result):
    valid = [v["summary"] for v in result["scenarios"].values() if v["status"] == "ok"]
    if valid:
        counts = [v["selected_customers"] for v in valid]
        notes(
            f"{len(valid)} valid alternatives at {result['cost_per_customer']:,} per customer.",
            f"Reach ranges from {min(counts):,} to {max(counts):,} customers.",
            "Choose one alternative after checking coverage, unspent funds and overlap. Do not add the alternatives together.",
            LIMIT,
        )
    summaries(result["scenarios"], "budget")
    if result["overlaps"]:
        table(pd.DataFrame(result["overlaps"]), "pairwise overlap")


def retention(df, frames, custom):
    st.html('<div class="story-question">Who should we prioritize, and what can the budget cover?</div>')
    st.caption("Choose an objective, compare risk and exposure lists, then test what a budget can cover.")
    if S.stage != 2:
        S.pop("editor_base", None)
    panel = (
        st.container()
        if S.stage == 0
        else st.expander("Edit objective, segments and minimum scores")
    )
    with panel:
        goal = st.radio(
            "Planning objective",
            [
                "Reach high-risk customers",
                "Prioritize exposed revenue",
                "Balance value and risk",
            ],
            horizontal=True,
            key="plan_goal",
        )
        save(goal)
        segments = (
            st.multiselect(
                "Customer segments · blank includes all",
                sorted(df.customer_segment.unique()),
                key="plan_segments",
            )
            or None
        )
        with st.expander("Minimum scores · optional"):
            limits = {
                strategy: col.number_input(
                    label,
                    0.0,
                    None if strategy == "exposure" else 100.0,
                    None,
                    key="plan_min" + strategy,
                )
                for strategy, col, label in zip(
                    STRATEGIES,
                    st.columns(3),
                    ["Risk (%)", "Exposure", "Priority (points)"],
                )
            }
    if S.stage:
        st.caption(
            goal
            + " · "
            + (", ".join(segments) if segments else "All segments")
            + "".join(
                f" · {k.replace('_',' ')} ≥ {v:g}"
                for k, v in limits.items()
                if v is not None
            )
        )
    filters = (segments, limits)
    if S.get("filters") != filters:
        S.pop("budget_result", None)
        S.pop("target_result", None)
        S.filters = filters
    save(f"Segments {segments or 'all'} · Minimum scores {limits}")
    if S.stage == 0:
        objective(
            "What should the plan optimize?",
            "Choose a goal for the review. All strategies stay available for comparison.",
        )
        scope = df[df.customer_segment.isin(segments)] if segments else df
        notes(
            f"{len(scope):,} customers before minimum scores. {scope.revenue_exposure_90d.isna().sum():,} lack exposure estimates.",
            "Suggested strategy — "
            + {
                "Reach high-risk customers": "risk",
                "Prioritize exposed revenue": "exposure",
                "Balance value and risk": "retention priority",
            }[goal]
            + ".",
            "Compare target lists, then simulate a fixed cost per customer. Target list sizes do not cap budget scenarios.",
            LIMIT,
        )
    elif S.stage == 1:
        targeting(df, segments, limits)
    elif S.stage == 2:
        budget(df, segments, limits)
    else:
        objective(
            "Which plan should move forward?",
            goal + ". Review each alternative before exporting a shortlist.",
        )
        if "budget_result" in S:
            result = S.budget_result[1]
            preferred = {
                "Reach high-risk customers": "risk",
                "Prioritize exposed revenue": "exposure",
                "Balance value and risk": "retention_priority",
            }[goal]
            matching = [name for name, row in result["scenarios"].items()
                        if row["status"] == "ok" and row["summary"]["strategy"] == preferred]
            if matching:
                st.info("Your objective aligns with the " + preferred.replace("_", " ") + " strategy. Compare eligible scenarios and their missing estimates before choosing.")
            else:
                st.info("No valid scenario matches the selected objective. Add one in Budget to compare it with the alternatives.")
            show_budget(result)
        else:
            st.info("No current simulation. Run Budget to compare alternatives.")
        if "target_result" in S:
            result = S.target_result[1]
            st.write("Targeting overlap", result["overlap"])
            save(result["overlap"])
            summaries({k: result[k] for k in STRATEGIES[:2]}, "targeting")
    with st.container(horizontal=True):
        if S.stage:
            link("← Previous", 3, S.stage - 1)
        if S.stage < 3:
            link("Continue →", 3, S.stage + 1)
