import numpy as np
import pandas as pd
import pytest

from src.analytics.economic_value import (
    calculate_economic_value_at_risk,
    calculate_economic_value_summary,
    rank_customers_by_economic_value,
)


def sample():
    return pd.DataFrame({
        "customer_id": ["A", "B", "C"],
        "churn_probability": [.5, 1, .2],
        "future_value_estimate_90d": [200, 80, None],
        "historical_campaign_cost": [1000, 5, 10],
    })


def test_exposure_uses_90_day_value_and_keeps_cost_separate():
    df = sample()
    original = df.copy(deep=True)
    result = calculate_economic_value_at_risk(df)
    assert result["revenue_exposure_90d"].iloc[:2].tolist() == [100, 80]
    assert pd.isna(result.loc[2, "revenue_exposure_90d"])
    assert result["historical_campaign_cost"].tolist() == [1000, 5, 10]
    assert "net_value_at_risk" not in result
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("probability", [-.1, 1.1, None, float("inf")])
def test_invalid_probability_rejected(probability):
    df = sample()
    df.loc[0, "churn_probability"] = probability
    with pytest.raises(ValueError):
        calculate_economic_value_at_risk(df)


@pytest.mark.parametrize("value", [-1, float("inf"), -float("inf")])
def test_invalid_spend_estimate_rejected(value):
    df = sample()
    df.loc[0, "future_value_estimate_90d"] = value
    with pytest.raises(ValueError):
        calculate_economic_value_at_risk(df)


def test_missing_required_columns_rejected():
    with pytest.raises(ValueError, match="Missing"):
        calculate_economic_value_at_risk(sample().drop(columns="future_value_estimate_90d"))


def test_ranking_keeps_unknown_unranked_and_top_n_excludes_it():
    df = calculate_economic_value_at_risk(sample())
    ranked = rank_customers_by_economic_value(df)
    assert ranked.customer_id.tolist() == ["A", "B", "C"]
    assert pd.isna(ranked.loc[2, "economic_priority_rank"])
    assert len(rank_customers_by_economic_value(df, top_n=10)) == 2
    with pytest.raises(ValueError):
        rank_customers_by_economic_value(df, top_n=0)


def test_summary_reports_cost_and_unknowns_separately():
    result = calculate_economic_value_summary(calculate_economic_value_at_risk(sample()))
    assert result["total_revenue_exposure_90d"] == 180
    assert result["historical_campaign_cost"] == 1015
    assert result["customers_without_exposure"] == 1


def test_summary_no_history_has_no_exposure_total():
    df = pd.DataFrame({"revenue_exposure_90d": [np.nan], "historical_campaign_cost": [5]})
    assert calculate_economic_value_summary(df)["total_revenue_exposure_90d"] is None
