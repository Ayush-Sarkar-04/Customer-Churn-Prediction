"""Campaign evidence, model evaluation and data management."""

import pandas as pd
import streamlit as st
from sklearn.metrics import (
    precision_score,
    recall_score,
    confusion_matrix,
    brier_score_loss,
)

from src.analytics.campaign_affinity import calculate_campaign_affinity
from src.analytics.campaign_recommendations import recommend_campaigns
from src.analytics.custom_model_evaluation import build_custom_model_evaluation
from src.analytics.data_quality import build_data_quality_report, get_quality_summary
from src.data.upload import load_uploaded_datasets
from src.data.dates import parse_project_dates
from src.ml.model_bundle import resolve_model_path, model_metadata
from ui import (
    diagnostic_plot,
    ROOT,
    S,
    bars,
    fmt,
    go_to,
    link,
    metrics,
    notes,
    objective,
    save,
    table,
)


def campaigns(df, frames, custom):
    cp = frames[2]
    st.html('<div class="story-question">What can past campaign responses tell us about a future test?</div>')
    if S.stage == 0 and not cp.empty:
        sent, delivered = cp.sent.sum(), cp.delivered.sum()
        message = f"{delivered:,.0f} of {sent:,.0f} recorded sends were delivered."
        st.html('<div class="story-finding">'+message+'</div>')
    st.caption("Review delivery and response patterns, then examine recommendations and their supporting evidence.")
    if S.stage == 2:
        recommendations(df, cp, custom)
        return
    st.caption(
        "Full campaign extract · independent of the observation date and model. Undated clicks cannot be reconstructed historically."
    )
    save("Full campaign extract. Observation date and model do not apply.")
    if cp.empty:
        st.info("No sends are available. Check the campaign file in Data Management.")
        return
    if S.stage == 0:
        objective(
            "Where does campaign engagement drop?",
            "Compare counts and recorded costs by campaign type across the full extract.",
        )
        agg = cp.groupby("campaign_type", as_index=False)[
            ["sent", "delivered", "clicked", "redeemed", "campaign_cost"]
        ].sum()
        for field, base in [
            ("delivery", "sent"),
            ("click", "delivered"),
            ("redemption", "delivered"),
        ]:
            count = {
                "delivery": "delivered",
                "click": "clicked",
                "redemption": "redeemed",
            }[field]
            agg[field + "_rate"] = agg[count].div(agg[base].replace(0, float("nan")))
        metrics(
            *[
                (k.title(), f"{cp[k].sum():,}")
                for k in ["sent", "delivered", "clicked", "redeemed"]
            ]
        )
        bars(
            agg,
            "campaign_type",
            "delivered",
            "Delivery and clicks by type",
            "campaigns",
            "clicked",
        )
        notes(
            f"{cp.sent.sum()-cp.delivered.sum():,} sends did not reach a recipient.",
            f"{cp.delivered.sum()-cp.clicked.sum():,} delivered messages show no click.",
            "Review delivery failures separately from creative performance.",
            "Redemption can occur without a click. Counts include repeated contacts.",
        )
        table(agg, "performance")
        st.html('<div class="story-bridge">Delivery and clicks describe past activity. The next step is to review segment-level response evidence before choosing a category to test.</div>')
        link("Explore campaign recommendations →", 4, 2, type="primary")
    else:
        objective(
            "Which offers attracted this customer?",
            "Compare observed clicks with delivery counts across campaign types.",
        )
        chosen = st.selectbox("Customer ID", sorted(cp.customer_id.unique()))
        agg = calculate_campaign_affinity(cp[cp.customer_id == chosen]).sort_values(
            "click_rate", ascending=False
        )
        bars(
            agg,
            "campaign_type",
            "campaigns_delivered",
            "Customer deliveries and clicks",
            "affinity",
            "campaigns_clicked",
        )
        top = agg.iloc[0]
        notes(
            f"{chosen} received {agg.campaigns_delivered.sum():,} deliveries.",
            (
                f"Highest observed click rate — {top.campaign_type}, {top.click_rate:.1%}."
                if pd.notna(top.click_rate)
                else "No delivered messages to compare."
            ),
            "Check the number of deliveries before testing a category.",
            "A high rate on a small sample is weak evidence of preference.",
        )
        table(agg, "customer affinity")
        link("Review segment recommendations →", 4, 2)


def recommendations(df, cp, custom):
    objective(
        "Which categories merit a test?",
        "Rank up to three categories per segment using completed follow-up windows.",
    )
    cutoff, delivery = (
        S.get("campaign_coverage", (None, False)) if custom else ("2026-08-31", True)
    )
    if not cutoff:
        st.info(
            "Campaign coverage is unconfirmed. Confirm the extract date in Data Management before ranking."
        )
        link("Confirm coverage →", 6, 2)
        return
    message = (
        f"Custom coverage through {cutoff}. Delivery at send date — {delivery}."
        if custom
        else "Demo assumes coverage through 31 August 2026 and delivery on the send date. Completeness is unverified."
    )
    st.write(message)
    save(message)
    a, b, c, d = st.columns(4)
    goal = a.selectbox("Response", ["purchase", "redemption", "engagement"])
    if custom and goal == "purchase":
        st.info("The current custom CSV upload does not accept purchase outcome fields. Purchase recommendations are unavailable for these uploads.")
    window = b.selectbox("Window (days)", [30, 14, 7])
    lookback = c.selectbox("Lookback (days)", [90, 30, 180, 365])
    minimum = d.number_input("Min. deliveries", 1, None, 30)
    signature = (cutoff, delivery, goal, window, lookback, minimum)
    save(
        f"{goal} · {window}-day window · {lookback}-day lookback · {minimum} minimum deliveries"
    )
    if st.button("Rank categories", type="primary"):
        S.pop("campaign_result", None)
        outcomes = (
            cp if custom else pd.read_csv(ROOT / "data/analytics/campaign_outcomes.csv")
        )
        S.campaign_result = signature, recommend_campaigns(
            df,
            outcomes,
            outcomes_as_of=cutoff,
            delivery_at_campaign_date=delivery,
            objective=goal,
            min_deliveries=minimum,
            purchase_window=window,
            lookback_days=lookback,
        )
    if "campaign_result" not in S:
        return
    old, result = S.campaign_result
    if old != signature:
        st.info("Settings changed. Rank again for current results.")
        return
    rows = result["recommendations"]
    n = rows.customer_segment.nunique()
    notes(
        f"{n} of {len(result['segments'])} segments qualify.",
        f"{len(rows)} category suggestions meet the evidence rules.",
        "Test qualifying categories against a control. For excluded groups, review completed outcomes and delivery counts.",
        "Undated historical clicks and missing purchases remain unavailable. Observed responses do not prove campaign impact.",
    )
    if not rows.empty:
        with st.container():
            segment = st.selectbox(
                "Explore recommendations by segment",
                rows.customer_segment.unique().tolist(),
            )
            best = rows[rows.customer_segment == segment].sort_values("rank").iloc[0]
            field = {
                "purchase": "purchase_rate",
                "engagement": "click_rate",
                "redemption": "redemption_rate",
            }[goal]
            rate = best[field]
            metrics(
                ("Top category", best.campaign_type),
                ("Deliveries", best.deliveries),
                ("Customers", best.unique_customers),
                (
                    field.replace("_", " ").title(),
                    f"{rate:.1%}" if pd.notna(rate) else "Unavailable",
                ),
            )
            st.caption(str(best.explanation))
        st.subheader("All qualifying segments", anchor=False)
        table(
            rows[
                [
                    "customer_segment",
                    "rank",
                    "campaign_type",
                    "deliveries",
                    "unique_customers",
                    "purchase_rate",
                    "redemption_rate",
                    "click_rate",
                    "explanation",
                ]
            ],
            "recommendations",
        )
    else:
        st.info(
            "No qualifying categories. Check the exclusion reasons below and supply dated or bounded outcomes where required."
        )
    table(result["segments"], "segment status")
    for key in ["completed", "preliminary"]:
        with st.expander(key.title() + " evidence"):
            table(result[key], key)


def scores(data, threshold):
    actual = data.churn
    pred = data.churn_probability.ge(threshold)
    tn, fp, fn, tp = confusion_matrix(actual, pred, labels=[0, 1]).ravel()
    return dict(
        customers=len(data),
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        true_negative=tn,
        precision=precision_score(actual, pred, zero_division=float("nan")),
        recall=recall_score(actual, pred, zero_division=float("nan")),
    )


def diagnostics(df, frames, custom):
    name = S.model
    models = model_metadata()["models"]
    meta = models[name]
    threshold = float(meta["validation"]["threshold"])
    st.html('<div class="story-question">How useful is this model for a retention decision?</div>')
    st.caption("Start with its observed performance, then examine threshold trade-offs, errors and segment results.")
    if S.stage == 5:
        explanation = meta["explanations"]
        objective(
            "What drives the saved model?",
            "Compare native model weights with changes in precision-recall performance after shuffling each feature.",
        )
        imp = (
            pd.DataFrame({k: explanation[k] for k in ["native", "permutation_pr_auc"]})
            .rename_axis("feature")
            .reset_index()
            .sort_values("permutation_pr_auc", ascending=False)
        )
        bars(
            imp,
            "feature",
            "permutation_pr_auc",
            "Permutation change in PR-AUC",
            "importance",
        )
        notes(
            "Native method — " + explanation["native_method"] + ".",
            f"Largest measured drop — {imp.iloc[0].feature}.",
            "Monitor the leading inputs for data drift.",
            "Saved demo explanations describe global associations, not customer-level causes or custom refits.",
        )
        table(imp, "model importance")
        return
    if custom:
        if not S.get("transaction_coverage"):
            st.info(
                "Confirm transaction coverage to construct the 90-day evaluation cohort."
            )
            link("Set coverage →", 6, 2)
            return
        if "diagnostic_result" not in S and st.button("Evaluate custom history"):
            S.diagnostic_result = build_custom_model_evaluation(
                *frames,
                model_path=resolve_model_path(name),
                coverage_end=S.transaction_coverage,
            )
        if "diagnostic_result" not in S:
            return
        data = S.diagnostic_result.copy()
    else:
        data = pd.read_csv(ROOT / "models/evaluation_predictions.csv")
        data["churn_probability"] = data["probability_" + resolve_model_path(name).stem]
    period = f"Evaluation cohort · {str(data.observation_date.iloc[0])[:10]} · {len(data):,} customers · saved threshold {threshold:.2%}. Separate from the selected snapshot."
    st.caption(period)
    save(period)
    if S.stage == 1:
        objective(
            "What changes at a different cutoff?",
            "Explore the cost of missing churners versus unnecessary outreach. The saved model stays unchanged.",
        )
        key = "sandbox_" + name
        if st.button("Reset to saved threshold"):
            S[key] = threshold
        threshold = st.slider(
            "Decision threshold",
            0.0,
            1.0,
            value=None if key in S else threshold,
            step=0.001,
            format="%.6f",
            key=key,
        )
        save(f"Sandbox threshold {threshold:.6f}")
    elif S.stage == 0:
        objective(
            "How well does the model flag churn?",
            "Assess precision and recall at the validation-selected operating point.",
        )
    elif S.stage == 2:
        objective(
            "Do probabilities match observed churn?",
            "Compare average scores with the observed rate in each occupied probability interval.",
        )
        bins = pd.cut(
            data.churn_probability, [i / 10 for i in range(11)], include_lowest=True
        )
        agg = (
            data.groupby(bins, observed=True)
            .agg(
                customers=("churn", "size"),
                predicted=("churn_probability", "mean"),
                actual=("churn", "mean"),
            )
            .reset_index(names="band")
        )
        agg["band"] = agg.band.astype(str)
        diagnostic_plot(agg)
        notes(
            f"Brier score {brier_score_loss(data.churn,data.churn_probability):.4f}. Lower is better.",
            f"Largest absolute gap {(agg.predicted-agg.actual).abs().max():.1%}.",
            "Check large gaps before using risk-weighted revenue.",
            "Sparse intervals can exaggerate differences. Empty intervals are omitted.",
        )
        table(agg, "calibration bins")
        return
    elif S.stage == 3:
        objective(
            "Which decisions were wrong?",
            "Separate missed churners from customers flagged unnecessarily.",
        )
    else:
        objective(
            "Are errors concentrated in particular segments?",
            "Compare recall and false positives alongside sample sizes.",
        )
        audit = pd.DataFrame(
            [
                dict(segment=k, **scores(g, threshold))
                for k, g in data.groupby("customer_segment")
            ]
        )
        lead = audit.loc[audit.false_negative.idxmax()]
        notes(
            f"{len(audit)} groups evaluated.",
            f"{lead.segment} accounts for {lead.false_negative} missed churners, the maximum count.",
            "Inspect high-volume groups and compare their recall.",
            "Small samples are unstable. Undefined metrics are blank.",
        )
        table(audit, "segment audit")
        return
    m = scores(data, threshold)
    metrics(
        ("Precision (%)", fmt(m["precision"] * 100)),
        ("Recall (%)", fmt(m["recall"] * 100)),
        ("False alarms", m["false_positive"]),
        ("Missed churn", m["false_negative"]),
    )
    notes(
        f"{m['true_positive']} churners identified and {m['true_negative']} non-churners correctly excluded.",
        f"{m['true_positive']+m['false_positive']} customers would be flagged.",
        "Compare the contact workload with available capacity and the cost of missed churn.",
        "This cohort may differ from the current population. Flags do not establish response to outreach.",
    )
    if S.stage == 0:
        st.html('<div class="story-bridge">The summary shows overall performance. Inspect the errors to understand the workload behind those metrics.</div>')
        link("Explore prediction errors →", 5, 3)
    if S.stage == 1:
        thresholds = sorted(set([i / 10 for i in range(11)] + [threshold]))
        curve = pd.DataFrame(
            [dict(cutoff=f"{t:.6f}", **scores(data, t)) for t in thresholds]
        )
        diagnostic_plot(curve, threshold)
        table(curve, "threshold comparison")
    elif S.stage == 0 and not custom:
        table(
            pd.DataFrame(
                [
                    dict(
                        model=k,
                        **{
                            f: v["test"][f]
                            for f in [
                                "threshold",
                                "precision",
                                "recall",
                                "f1_score",
                                "roc_auc",
                                "pr_auc",
                                "brier_score",
                                "accuracy",
                            ]
                        },
                    )
                    for k, v in models.items()
                ]
            ),
            "saved model comparison",
        )
    elif S.stage == 3:
        st.html(
            f"""<table class="matrix"><caption>Classification results at {threshold:.2%}</caption>
        <thead><tr><th scope="col">Observed outcome</th><th scope="col">Predicted active</th><th scope="col">Predicted churn</th></tr></thead>
        <tbody><tr><th scope="row">Active</th><td>{m['true_negative']} correct</td><td class="miss">{m['false_positive']} false alarms</td></tr>
        <tr><th scope="row">Churned</th><td class="miss">{m['false_negative']} missed</td><td>{m['true_positive']} correct</td></tr></tbody></table>"""
        )
        pred = data.churn_probability.ge(threshold)
        bad = data[pred.ne(data.churn)].copy()
        bad["error"] = bad.churn.map({0: "False positive", 1: "False negative"})
        kind = st.selectbox("Error type", ["Both", "False positive", "False negative"])
        table(bad if kind == "Both" else bad[bad.error == kind], "errors")
    else:
        table(pd.DataFrame([m]), "decision counts")


def activate():
    S.custom = S.pop("candidate")
    for frame in S.custom:
        frame["customer_id"] = frame["customer_id"].astype("string").str.strip()
    S.revision = S.get("revision", 0) + 1
    S.dataset = "Custom"
    for k in list(S):
        if k.startswith("plan_") or k in [
            "transaction_coverage",
            "campaign_coverage",
            "diagnostic_result",
            "campaign_result",
        ]:
            S.pop(k, None)
    go_to(0)


def clear_custom_data():
    """Remove uploaded data and derived results from this session."""
    revision = S.get("revision", 0) + 1
    for key in list(S):
        del S[key]
    S.revision = revision
    S.dataset = "Demo"
    go_to(6)


def management(frames, raw, custom):
    names = ["customers", "transactions", "campaigns"]
    st.html('<div class="story-question">Is the active data ready to support decisions?</div>')
    st.caption(("Custom dataset active" if custom and frames else "Demo dataset active" if not custom else "Custom dataset not yet active")
               + " · Review quality and confirm source coverage before interpreting results.")
    if S.stage == 0:
        st.warning("Public demo: upload synthetic or non-sensitive data only. Do not upload real customer or confidential information.")
        st.button("Clear uploaded data from this session", on_click=clear_custom_data,
                  help="Removes the active custom dataset and analysis results from this session.")
        st.header("Validate a custom dataset")
        st.caption(
            "1   Upload three files     ·     2   Validate and review     ·     3   Activate"
        )
        st.write(
            "Upload three CSV files. Each file can contain up to 500,000 rows and 50 MB. Use ISO or DD-MM-YYYY dates. Uploads are processed on the server during this session. This demo is not intended for confidential data."
        )
        files = {}
        for col, name, frame in zip(st.columns(3), names, raw):
            with col:
                files[name] = st.file_uploader(
                    name.title(), type="csv", key=f"upload_{name}_{S.get('revision', 0)}",
                    on_change=lambda: S.pop("candidate", None)
                )
                st.download_button(
                    "Template · " + name,
                    frame.head(0).to_csv(index=False),
                    name + ".csv",
                    "text/csv",
                    on_click="ignore",
                )
        if st.button("Validate files", disabled=not all(files.values())):
            S.pop("candidate", None)
            result = load_uploaded_datasets(files)
            if result["valid"]:
                S.candidate = [result["data"][k] for k in names]
            else:
                st.error("Validation failed. Correct these fields and upload again.")
                st.write(result["errors"])
        if "candidate" in S:
            st.subheader("Review before activation")
            for name, frame in zip(names, S.candidate):
                with st.expander(f"{name.title()} · {len(frame):,} rows"):
                    st.dataframe(frame.head(), hide_index=True)
            st.button("Activate custom data", type="primary", on_click=activate)
        return
    if not frames:
        st.info("Upload and activate a dataset first.")
        link("Go to upload →", 6)
        return
    st.caption(
        "Full source files · model and dashboard observation date do not filter these checks."
    )
    if S.stage == 1:
        objective(
            "Can these files be analyzed together?",
            "Check source schemas, field values and customer references.",
        )
        report = get_quality_summary(build_data_quality_report(*frames))
        notes(
            f"{report['passed_checks']} of {report['total_checks']} checks passed.",
            report["overall_status"],
            "Review any failed checks before planning.",
            "Passing validation cannot confirm that the extracts are complete.",
        )
        table(report["summary"], "quality checks")
    elif S.stage == 2:
        objective(
            "How far does the evidence extend?",
            "Separate observed event dates from verified extract coverage.",
        )
        dates = [
            parse_project_dates(frame[k])
            for frame, k in zip(frames[1:], ["transaction_date", "campaign_date"])
        ]
        table(
            pd.DataFrame(
                [
                    dict(source=n, first=d.min(), last=d.max(), events=d.count())
                    for n, d in zip(names[1:], dates)
                ]
            ),
            "observed dates",
        )
        notes(
            "The last recorded activity can precede the extract cutoff.",
            "Historical comparisons require complete follow-up.",
            "Use source export records to verify dates.",
            "Demo coverage is assumed. No custom coverage is inferred.",
        )
        if custom:
            for index, label in enumerate(["transaction", "campaign"]):
                with st.form(label + str(S.revision)):
                    date = st.date_input(
                        label.title() + " coverage through", value=None
                    )
                    if label == "campaign":
                        delivery = st.checkbox(
                            "Source confirms delivery status belongs to the campaign date"
                        )
                    if st.form_submit_button("Confirm " + label + " coverage"):
                        if not date or pd.Timestamp(date) < dates[index].max():
                            st.warning(
                                "Enter a verified date on or after the last event."
                            )
                        elif index == 0:
                            S.transaction_coverage = str(date)
                            S.pop("diagnostic_result", None)
                        else:
                            S.campaign_coverage = (str(date), delivery)
                            S.pop("campaign_result", None)
                st.write("Confirmed", S.get(label + "_coverage", "Pending"))
    else:
        name = st.selectbox("Source", names)
        table(frames[names.index(name)], name)
