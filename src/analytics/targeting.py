"""Compare risk and 90-day revenue exposure targeting for one observation date.

Probabilities are fractions in input data. Risk thresholds and output averages
are percentages from 0 to 100. Exposure values and thresholds use the data's
currency. Exposure is an uncalibrated prioritization proxy, not recovered revenue.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Literal

import numpy as np
import pandas as pd

from src.analytics.economic_value import calculate_economic_value_at_risk
from src.analytics.future_value import estimate_future_customer_value
from src.analytics.revenue_evaluation import selected_revenue_estimator
from src.data.dates import parse_project_dates, parse_project_date


class NoEligibleCustomers(ValueError):
    """One or both strategies have no customers after filtering."""


@dataclass(frozen=True)
class Selection:
    mode: Literal["count", "percentage"]
    value: int | float
    minimum: float | None = None


def _number(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric.")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"{label} must be numeric.") from None
    if not number.is_finite():
        raise ValueError(f"{label} must be finite.")
    return number


def _check_selection(selection, strategy):
    if not isinstance(selection, Selection):
        raise TypeError(f"{strategy} selection must be a Selection.")
    if selection.mode not in {"count", "percentage"}:
        raise ValueError(f"{strategy} selection mode must be count or percentage.")
    value = _number(selection.value, f"{strategy} selection value")
    if value <= 0:
        raise ValueError(f"{strategy} selection value must be greater than zero.")
    if selection.mode == "count" and value != value.to_integral_value():
        raise ValueError(f"{strategy} count must be a whole number.")
    if selection.mode == "percentage" and value > 100:
        raise ValueError(f"{strategy} percentage cannot exceed 100.")
    minimum = None
    if selection.minimum is not None:
        minimum = _number(selection.minimum, f"{strategy} minimum")
        if minimum < 0 or (strategy == "risk" and minimum > 100):
            raise ValueError(f"{strategy} minimum is outside the permitted range.")
    return value, minimum


def _select_customer_snapshot(observations, observation_date, segments):
    if not isinstance(observations, pd.DataFrame):
        raise TypeError("observations must be a pandas DataFrame.")
    required = {"customer_id", "observation_date", "customer_segment"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    if observations.empty:
        raise ValueError("No customer observations are available.")
    df = observations.copy()
    dates = parse_project_dates(df["observation_date"])
    if dates.isna().any():
        raise ValueError("Observation dates must be valid.")
    chosen = dates.max() if observation_date is None else parse_project_date(observation_date)
    if pd.isna(chosen):
        raise ValueError("Observation date must be a valid YYYY-MM-DD or DD-MM-YYYY date.")
    df = df.loc[dates == chosen].copy()
    if df.empty:
        raise ValueError("No customer observations exist on the selected date.")
    df["observation_date"] = chosen
    if df["customer_id"].isna().any():
        raise ValueError("customer_id cannot be missing.")
    df["customer_id"] = df["customer_id"].astype("string").str.strip()
    if df["customer_id"].eq("").any():
        raise ValueError("customer_id cannot be blank.")
    if df["customer_id"].duplicated().any():
        raise ValueError("A customer has multiple observations on the selected date.")
    segment = df["customer_segment"].astype("string").str.strip()
    df["customer_segment"] = segment.mask(segment.isna() | segment.eq(""), "Unknown")
    if segments is not None:
        if isinstance(segments, str) or not isinstance(segments, (list, tuple, set, frozenset)):
            raise ValueError("segments must be a collection of segment names or None for all.")
        if not segments or any(not isinstance(item, str) or not item.strip() for item in segments):
            raise ValueError("Select at least one nonblank segment, or use None for all.")
        df = df[df["customer_segment"].isin([item.strip() for item in segments])].copy()

    return df, chosen


def _normalise_observations(observations, observation_date, segments):
    if not isinstance(observations, pd.DataFrame):
        raise TypeError("observations must be a pandas DataFrame.")
    required = {"customer_id", "observation_date", "churn_probability",
                "revenue_exposure_90d", "customer_segment"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    df, chosen = _select_customer_snapshot(observations, observation_date, segments)
    probability = pd.to_numeric(df["churn_probability"], errors="coerce")
    exposure = pd.to_numeric(df["revenue_exposure_90d"], errors="coerce")
    invalid_probability = probability.isna() | ~np.isfinite(probability) | ~probability.between(0, 1)
    raw_exposure = df["revenue_exposure_90d"]
    invalid_exposure = raw_exposure.notna() & (
        exposure.isna() | ~np.isfinite(exposure) | (exposure < 0)
    )
    if invalid_probability.any():
        raise ValueError("Churn probabilities must be finite values between 0 and 1.")
    if invalid_exposure.any():
        raise ValueError("Known exposure estimates must be finite and nonnegative.")
    df["churn_probability"] = probability
    df["revenue_exposure_90d"] = exposure
    return df, chosen


# Shared strategy metadata for targeting and budget scenarios.
STRATEGY_SCORES = {
    "risk": ("churn_probability", "percent", "churn probability"),
    "exposure": ("revenue_exposure_90d", "currency", "90-day revenue exposure"),
    "retention_priority": ("retention_priority_score", "points", "retention priority"),
}


def _rank_eligible(df, strategy, minimum):
    score_column, _, _ = STRATEGY_SCORES[strategy]
    score = df[score_column]
    mask = score.notna() & (score > 0)
    if minimum is not None:
        # Compare fractions for risk so 29% matches a stored 0.29 exactly.
        mask &= score >= float(minimum / 100 if strategy == "risk" else minimum)
    eligible = df.loc[mask].sort_values(
        [score_column, "customer_id"], ascending=[False, True], kind="stable")
    if eligible.empty:
        raise NoEligibleCustomers(f"No eligible customers for {strategy} targeting.")
    return eligible


def _annotate_selection(selected, strategy, minimum):
    selected = selected.copy()
    score_column, unit, _ = STRATEGY_SCORES[strategy]
    selected["strategy"] = strategy
    selected["rank"] = range(1, len(selected) + 1)
    selected["churn_probability_pct"] = selected["churn_probability"] * 100
    selected["threshold"] = float(minimum) if minimum is not None else None
    selected["threshold_unit"] = unit
    selected["selection_score"] = (
        selected["churn_probability_pct"] if strategy == "risk" else selected[score_column]
    )
    return selected


def _select(df, strategy, selection, value, minimum):
    eligible = _rank_eligible(df, strategy, minimum)
    if selection.mode == "percentage":
        requested = int((Decimal(len(eligible)) * value / Decimal(100)).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP))
    else:
        requested = int(value)
    selected = _annotate_selection(eligible.head(requested), strategy, minimum)
    return selected, len(eligible), requested


def _selection_metrics(selected):
    known = selected["revenue_exposure_90d"].notna()
    count = len(selected)
    return {
        "selected_customers": count,
        "average_churn_probability_pct": (
            float(selected["churn_probability"].mean() * 100) if count else None
        ),
        "known_revenue_exposure_90d": (
            float(selected.loc[known, "revenue_exposure_90d"].sum()) if known.any() else None
        ),
        "exposure_estimates_available": int(known.sum()),
        "exposure_estimates_missing": int((~known).sum()),
    }


def _summary(selected, eligible, requested, selection):
    return {
        "selection_mode": selection.mode,
        "selection_value": selection.value,
        "eligible_customers": eligible,
        "requested_customers": requested,
        "shortfall": max(requested - len(selected), 0),
        **_selection_metrics(selected),
    }


def compare_targeting(observations, risk: Selection, exposure: Selection,
                      observation_date=None, segments=None):
    """Compare selected customers from an existing observation-level table.

    None date selects the latest dataset date. None segments means all
    segments; missing segments are named Unknown. Percentage sizes apply after
    positive-score and minimum-threshold filters, rounding half up.
    Zero-sized results from percentage rounding are valid; zero eligible
    customers raises NoEligibleCustomers for the affected strategy.
    """
    rv, rm = _check_selection(risk, "risk")
    ev, em = _check_selection(exposure, "exposure")
    df, chosen = _normalise_observations(observations, observation_date, segments)
    risk_df, risk_eligible, risk_requested = _select(df, "risk", risk, rv, rm)
    exp_df, exp_eligible, exp_requested = _select(df, "exposure", exposure, ev, em)
    risk_ids, exp_ids = set(risk_df["customer_id"]), set(exp_df["customer_id"])

    columns = ["customer_id", "observation_date", "customer_segment", "strategy", "rank",
               "churn_probability_pct", "revenue_exposure_90d", "selection_score",
               "threshold", "threshold_unit", "selected_by_other_strategy", "explanation"]
    for frame, other, label in ((risk_df, exp_ids, "churn probability"),
                                (exp_df, risk_ids, "90-day revenue exposure")):
        frame["selected_by_other_strategy"] = frame["customer_id"].isin(other)
        frame["explanation"] = [
            f"Rank {rank} by {label}; score {score:.2f} "
            f"({'%' if unit == 'percent' else 'currency'}), minimum "
            f"{minimum if minimum is not None else 'none'}; "
            f"{'also selected' if overlap else 'not selected'} by the other strategy."
            for rank, score, unit, minimum, overlap in zip(
                frame["rank"], frame["selection_score"], frame["threshold_unit"],
                frame["threshold"], frame["selected_by_other_strategy"])
        ]

    return {
        "observation_date": chosen.date().isoformat(),
        "population_customers": len(df),
        "risk": {"summary": _summary(risk_df, risk_eligible, risk_requested, risk),
                 "customers": risk_df[columns].reset_index(drop=True)},
        "exposure": {"summary": _summary(exp_df, exp_eligible, exp_requested, exposure),
                     "customers": exp_df[columns].reset_index(drop=True)},
        "overlap": {"both": len(risk_ids & exp_ids), "risk_only": len(risk_ids - exp_ids),
                    "exposure_only": len(exp_ids - risk_ids)},
        "limitations": [
            "Revenue exposure is a prioritization proxy, not estimated savings or intervention impact.",
            "The churn model's probabilities may be uncalibrated.",
            "Historical snapshots scored with a later-trained model are retrospective, not genuine historical forecasts.",
        ],
    }


def _observations_with_exposure(observations, transactions, observation_date, segments, estimator=None):
    """Build exposure on one already-scored snapshot, never from future transactions."""
    if not isinstance(observations, pd.DataFrame):
        raise TypeError("observations must be a pandas DataFrame.")
    if "revenue_exposure_90d" in observations.columns:
        raise ValueError("Pass observations without precomputed revenue_exposure_90d.")
    temporary = observations.assign(revenue_exposure_90d=np.nan)
    cohort, chosen = _normalise_observations(temporary, observation_date, segments)
    if cohort.empty:
        return cohort, chosen
    estimates = estimate_future_customer_value(cohort.drop(columns="revenue_exposure_90d"), transactions,
                                               estimator=estimator or selected_revenue_estimator())
    return calculate_economic_value_at_risk(estimates), chosen


def compare_targeting_with_transactions(observations, transactions, risk: Selection,
                                        exposure: Selection, observation_date=None, segments=None, *, estimator=None):
    """Add as-of 90-day spend estimates to existing scored customer observations."""
    scored, chosen = _observations_with_exposure(observations, transactions, observation_date, segments, estimator)
    if scored.empty:
        raise NoEligibleCustomers("No eligible customers for risk targeting.")
    return compare_targeting(scored, risk, exposure, chosen, segments)
