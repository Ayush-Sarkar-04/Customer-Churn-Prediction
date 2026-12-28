import pandas as pd
import pytest

from src.analytics.economic_dashboard import build_economic_data
from src.analytics.retention import calculate_retention_priority
from src.analytics.segmentation import assign_customer_segments


def test_economics_uses_only_information_by_each_observation_date():
    obs = pd.DataFrame({
        "customer_id": ["A", "A", "B"],
        "observation_date": ["2025-03-31", "2025-06-30", "2025-03-31"],
        "churn_probability": [0.5, 0.5, 0.8],
    })
    tx = pd.DataFrame({"customer_id": ["A", "A", "A", "B"],
                       "transaction_date": ["2025-03-01", "2025-03-20", "2025-06-01", "2025-04-01"],
                       "bill_amount": [100, 200, 900, 500]})
    cp = pd.DataFrame({"customer_id": ["A", "A"], "campaign_date": ["2025-03-01", "2025-06-01"],
                       "campaign_cost": [10, 100]})
    result = build_economic_data(obs, tx, cp, estimator="adaptive")
    assert result.loc[0, "future_value_estimate_90d"] == 300
    assert result.loc[0, "revenue_exposure_90d"] == 150
    assert result.loc[0, "historical_campaign_cost"] == 10
    assert result.loc[0, "historical_revenue"] == 300
    assert result.loc[1, "historical_campaign_cost"] == 110
    assert result.loc[1, "historical_revenue"] == 1200
    assert pd.isna(result.loc[2, "revenue_exposure_90d"])
    assert result.loc[2, "future_value_data_status"] == "no_transaction_history"
    assert "net_value_at_risk" not in result


def test_exposure_does_not_change_when_past_campaign_cost_changes():
    obs = pd.DataFrame({"customer_id": ["A"], "observation_date": ["2025-03-31"],
                        "churn_probability": [.5]})
    tx = pd.DataFrame({"customer_id": ["A", "A"], "transaction_date": ["2025-03-01", "2025-03-02"],
                       "bill_amount": [100, 200]})
    cp = pd.DataFrame({"customer_id": ["A"], "campaign_date": ["2025-03-01"], "campaign_cost": [10]})
    first = build_economic_data(obs, tx, cp, estimator="adaptive")
    cp.loc[0, "campaign_cost"] = 1000
    second = build_economic_data(obs, tx, cp, estimator="adaptive")
    assert first.loc[0, "revenue_exposure_90d"] == second.loc[0, "revenue_exposure_90d"]


def test_tied_rfm_scores_do_not_depend_on_order_or_small_cohort():
    df = pd.DataFrame({"customer_id": ["A", "B", "C"],
                       "recency": [10, 10, 10], "frequency": [1, 1, 1], "monetary": [100, 100, 100]})
    a = assign_customer_segments(df).set_index("customer_id").sort_index()
    b = assign_customer_segments(df.iloc[::-1]).set_index("customer_id").sort_index()
    pd.testing.assert_frame_equal(a, b)
    assert a.rfm_score.nunique() == 1
    assert a.customer_segment.nunique() == 1


def test_retention_percentiles_use_only_same_observation_date():
    df = pd.DataFrame({"observation_date": ["2025-01-01", "2025-01-01", "2025-04-01"],
                       "monetary": [10, 20, 1000], "churn_probability": [.5, .5, .5]})
    result = calculate_retention_priority(df)
    assert result.customer_value_percentile.tolist() == [.5, 1., 1.]
    assert "expected_revenue_at_risk" not in result


def test_small_cohorts_share_segmentation_implementation():
    from src.data.custom_pipeline import _assign_segments
    df = pd.DataFrame({"customer_id": ["A", "B"], "recency": [10, 20],
                       "frequency": [3, 4], "monetary": [3, 4]})
    pd.testing.assert_frame_equal(_assign_segments(df), assign_customer_segments(df))


def test_invalid_probability_rejected():
    obs = pd.DataFrame({"customer_id": ["A"], "observation_date": ["2025-03-31"],
                        "churn_probability": [1.1]})
    with pytest.raises(ValueError, match="probability"):
        build_economic_data(obs, pd.DataFrame(), pd.DataFrame())
