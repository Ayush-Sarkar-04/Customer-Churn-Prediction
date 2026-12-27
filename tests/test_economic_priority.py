import pandas as pd
import pytest

from src.analytics.economic_priority import (
    calculate_economic_priority,
    rank_economic_priority,
    summarize_economic_priority,
)


def test_priority_ranks_exposure_and_marks_missing_unavailable():
    df = pd.DataFrame({"customer_id": ["A", "B", "C"],
                       "revenue_exposure_90d": [100, 200, None],
                       "historical_campaign_cost": [1000, 0, 10]})
    result = calculate_economic_priority(df)
    assert result.loc[1, "economic_priority_score"] > result.loc[0, "economic_priority_score"]
    assert result.loc[2, "economic_priority_tier"] == "Unavailable"
    assert pd.isna(result.loc[2, "economic_priority_score"])
    assert rank_economic_priority(result, top_n=10).customer_id.tolist() == ["B", "A"]
    summary = summarize_economic_priority(result)
    assert summary["unavailable_customers"] == 1
    assert summary["total_revenue_exposure_90d"] == 300


def test_priority_percentiles_do_not_mix_observation_dates():
    df = pd.DataFrame({"customer_id": ["A", "B", "C"],
                       "observation_date": ["2025-01-01", "2025-01-01", "2025-04-01"],
                       "revenue_exposure_90d": [10, 20, 1000]})
    assert calculate_economic_priority(df).economic_priority_score.tolist() == [50, 100, 100]


@pytest.mark.parametrize("value", [-1, float("inf")])
def test_invalid_exposure_rejected(value):
    with pytest.raises(ValueError):
        calculate_economic_priority(pd.DataFrame({"customer_id": ["A"], "revenue_exposure_90d": [value]}))


def test_missing_columns_rejected():
    with pytest.raises(ValueError, match="Missing"):
        calculate_economic_priority(pd.DataFrame({"customer_id": ["A"]}))


def test_empty_summary_preserves_unavailability():
    df = pd.DataFrame(columns=["customer_id", "economic_priority_tier", "revenue_exposure_90d"])
    assert summarize_economic_priority(df)["total_revenue_exposure_90d"] is None


def test_tied_exposures_get_same_score():
    df = pd.DataFrame({"customer_id": ["A", "B"], "revenue_exposure_90d": [100, 100]})
    assert calculate_economic_priority(df).economic_priority_score.nunique() == 1
