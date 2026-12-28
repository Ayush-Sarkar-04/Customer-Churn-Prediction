"""Compare independent retention budgets using one scored customer snapshot."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd

from src.analytics.targeting import (
    STRATEGY_SCORES,
    _annotate_selection,
    _normalise_observations,
    _number,
    _observations_with_exposure,
    _rank_eligible,
    _selection_metrics,
)


@dataclass(frozen=True)
class BudgetScenario:
    name: str
    strategy: Literal["risk", "exposure", "retention_priority"]
    budget: int
    customer_cap: int | None = None


def _whole_number(value, label, minimum=0):
    number = _number(value, label)
    if number < minimum or number != number.to_integral_value():
        raise ValueError(f"{label} must be a whole number greater than or equal to {minimum}.")
    return int(number)


def _thresholds(thresholds):
    if thresholds is None:
        return {}
    if not isinstance(thresholds, dict) or thresholds.keys() - STRATEGY_SCORES.keys():
        raise ValueError("thresholds must map supported strategy names to minimum scores.")
    result = {}
    for strategy, value in thresholds.items():
        if value is None:
            continue
        minimum = _number(value, f"{strategy} minimum")
        if minimum < 0 or (strategy != "exposure" and minimum > 100):
            raise ValueError(f"{strategy} minimum is outside the permitted range.")
        result[strategy] = minimum
    return result


def _simulate_one(df, scenario, cost, thresholds):
    strategy = scenario.strategy
    if not isinstance(strategy, str) or strategy not in STRATEGY_SCORES:
        raise ValueError("Unknown strategy. Use risk, exposure or retention_priority.")
    budget = _whole_number(scenario.budget, "Budget")
    cap = (None if scenario.customer_cap is None else
           _whole_number(scenario.customer_cap, "Customer cap", minimum=1))
    if cost and budget < cost:
        raise ValueError("Budget cannot cover even one customer.")

    if strategy == "retention_priority":
        if "retention_priority_score" not in df:
            raise ValueError("Snapshot requires retention_priority_score for this strategy.")
        score = pd.to_numeric(df["retention_priority_score"], errors="coerce")
        if score.isna().any() or not np.isfinite(score).all() or not score.between(0, 100).all():
            raise ValueError("Retention priority scores must be finite values from 0 to 100.")
        # Use the existing cohort-relative priority score; do not recalculate
        # percentiles after segment or threshold filtering.
        df = df.assign(retention_priority_score=score)

    minimum = thresholds.get(strategy)
    eligible = _rank_eligible(df, strategy, minimum)
    affordable = budget // cost if cost else len(eligible)
    count = min(len(eligible), affordable, cap if cap is not None else len(eligible))
    spent = count * cost
    reasons = []
    if count == len(eligible):
        reasons.append("all_eligible_selected")
    else:
        if cost and count == affordable:
            reasons.append("budget_limit")
        if cap is not None and count == cap:
            reasons.append("customer_cap")

    selected = _annotate_selection(eligible.head(count), strategy, minimum)
    _, unit, label = STRATEGY_SCORES[strategy]
    selected["scenario"] = scenario.name.strip()
    selected["intervention_cost"] = cost
    selected["explanation"] = [
        f"Rank {rank} by {label}; score {score:.2f} ({unit}), "
        f"minimum {minimum if minimum is not None else 'none'}; "
        f"selected within budget {budget} at cost {cost} per customer"
        f"{f' and customer cap {cap}' if cap is not None else ''}."
        for rank, score in zip(selected["rank"], selected["selection_score"])
    ]
    columns = [
        "customer_id", "observation_date", "customer_segment", "scenario", "strategy",
        "rank", "churn_probability_pct", "revenue_exposure_90d", "selection_score",
        "threshold", "threshold_unit", "intervention_cost", "explanation",
    ]
    return {
        "status": "ok",
        "summary": {
            "strategy": strategy,
            "budget": budget,
            "cost_per_customer": cost,
            "customer_cap": cap,
            "threshold": float(minimum) if minimum is not None else None,
            "threshold_unit": unit,
            "eligible_customers": len(eligible),
            "unselected_eligible_customers": len(eligible) - count,
            "spent": spent,
            "remaining_budget": budget - spent,
            "stop_reasons": reasons,
            **_selection_metrics(selected),
        },
        "customers": selected[columns].reset_index(drop=True),
    }


def _compare(df, chosen, scenarios, cost_per_customer, thresholds):
    cost = _whole_number(cost_per_customer, "Cost per customer")
    minimums = _thresholds(thresholds)
    if not isinstance(scenarios, (list, tuple)) or not scenarios:
        raise ValueError("Supply at least one BudgetScenario.")
    if any(not isinstance(s, BudgetScenario) or not isinstance(s.name, str)
           or not s.name.strip() for s in scenarios):
        raise ValueError("Each scenario must be a BudgetScenario with a nonblank name.")
    names = [s.name.strip() for s in scenarios]
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Scenario names must be unique (ignoring case and surrounding whitespace).")

    results = {}
    for name, scenario in zip(names, scenarios):
        try:
            results[name] = _simulate_one(df, scenario, cost, minimums)
        except ValueError as exc:
            results[name] = {"status": "error", "error": str(exc)}

    ids = {name: set(result["customers"]["customer_id"])
           for name, result in results.items() if result["status"] == "ok"}
    overlap = [
        {"scenario_a": a, "scenario_b": b, "both": len(ids[a] & ids[b]),
         "a_only": len(ids[a] - ids[b]), "b_only": len(ids[b] - ids[a])}
        for a, b in combinations(ids, 2)
    ]
    return {
        "observation_date": chosen.date().isoformat(),
        "population_customers": len(df),
        "cost_per_customer": cost,
        "scenarios": results,
        "overlaps": overlap,
        "limitations": [
            "Scenarios are independent alternatives, not a combined campaign allocation.",
            "Budget uses a fixed assumed cost, not historical campaign costs.",
            "Exposure represents a prioritization proxy, not recovered revenue, ROI or intervention impact.",
            "The churn probabilities may be uncalibrated.",
            "Retrospectively scored historical snapshots are not genuine historical forecasts.",
        ],
    }


def simulate_retention_budget(observations, scenarios, cost_per_customer, *,
                              thresholds=None, observation_date=None, segments=None):
    """Compare budgets using precomputed exposure and scores.

    Each scenario has an independent nonnegative whole-unit budget and optional
    positive whole-number customer cap. The common intervention cost can be zero.
    Risk thresholds use percent, exposure thresholds use currency, and priority
    thresholds use points. All thresholds are inclusive and scores must be positive.
    Shared input/identity errors raise; individual scenario errors are returned
    without preventing other scenarios from running.
    """
    df, chosen = _normalise_observations(observations, observation_date, segments)
    return _compare(df, chosen, scenarios, cost_per_customer, thresholds)


def simulate_retention_budget_with_transactions(observations, transactions, scenarios,
                                                cost_per_customer, *, thresholds=None,
                                                observation_date=None, segments=None, estimator=None):
    """Build exposure from as-of transactions for demo or custom scored snapshots."""
    df, chosen = _observations_with_exposure(observations, transactions, observation_date, segments, estimator)
    return _compare(df, chosen, scenarios, cost_per_customer, thresholds)
