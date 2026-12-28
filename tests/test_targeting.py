import numpy as np
import pandas as pd
import pytest

from src.analytics.targeting import (
    NoEligibleCustomers,
    Selection,
    compare_targeting,
    compare_targeting_with_transactions,
)


@pytest.fixture
def snapshots():
    return pd.DataFrame({
        "customer_id": ["B", "A", "C", "D", "E", "A"],
        "observation_date": ["2026-06-30"] * 5 + ["2026-03-31"],
        "customer_segment": ["At Risk", "At Risk", None, "Lost", "Lost", "Lost"],
        "churn_probability": [.5, .5, .9, 0., .1, .6],
        "revenue_exposure_90d": [300., 100., np.nan, 400., 0., 70.],
    })


def test_different_sizes_ties_zero_exclusion_and_coverage(snapshots):
    result = compare_targeting(snapshots, Selection("count", 10), Selection("count", 2))
    risk, exp = result["risk"], result["exposure"]
    assert risk["customers"].customer_id.tolist() == ["C", "A", "B", "E"]
    assert exp["customers"].customer_id.tolist() == ["D", "B"]
    assert risk["summary"]["eligible_customers"] == 4
    assert risk["summary"]["shortfall"] == 6
    assert risk["summary"]["exposure_estimates_missing"] == 1
    assert risk["summary"]["known_revenue_exposure_90d"] == 400
    assert risk["summary"]["average_churn_probability_pct"] == pytest.approx(50)
    assert result["overlap"] == {"both": 1, "risk_only": 3, "exposure_only": 1}
    assert bool(risk["customers"].set_index("customer_id").loc["B", "selected_by_other_strategy"])
    assert "Rank 1" in risk["customers"].loc[0, "explanation"]


def test_threshold_is_inclusive_and_percentage_uses_eligible_denominator(snapshots):
    result = compare_targeting(snapshots, Selection("percentage", 50, 50),
                               Selection("count", 10, 300))
    assert result["risk"]["summary"]["eligible_customers"] == 3
    assert result["risk"]["summary"]["requested_customers"] == 2
    assert result["risk"]["customers"].customer_id.tolist() == ["C", "A"]
    assert result["exposure"]["customers"].customer_id.tolist() == ["D", "B"]


def test_threshold_decimal_boundary():
    df = pd.DataFrame({"customer_id": ["A"], "observation_date": ["2026-01-01"],
                       "customer_segment": ["At Risk"], "churn_probability": [.29],
                       "revenue_exposure_90d": [1.]})
    result = compare_targeting(df, Selection("count", 1, 29), Selection("count", 1))
    assert result["risk"]["summary"]["selected_customers"] == 1


def test_historical_exact_date_only(snapshots):
    result = compare_targeting(snapshots, Selection("count", 1), Selection("count", 1),
                               observation_date="31-03-2026")
    assert result["observation_date"] == "2026-03-31"
    assert result["risk"]["customers"].customer_id.tolist() == ["A"]
    with pytest.raises(ValueError, match="No customer observations"):
        compare_targeting(snapshots, Selection("count", 1), Selection("count", 1),
                          observation_date="2026-04-01")


def test_segments_multiple_unknown_and_no_eligible(snapshots):
    result = compare_targeting(snapshots, Selection("count", 5), Selection("count", 1),
                               segments=["Unknown", "At Risk"])
    assert result["risk"]["customers"].customer_id.tolist() == ["C", "A", "B"]
    assert result["population_customers"] == 3
    with pytest.raises(NoEligibleCustomers, match="exposure"):
        compare_targeting(snapshots, Selection("count", 1), Selection("count", 1),
                          segments=["Unknown"])


def test_rounding_half_up_and_less_than_half():
    df = pd.DataFrame({"customer_id": [str(x) for x in range(25)],
                       "observation_date": ["2026-01-01"] * 25,
                       "customer_segment": ["Regular Customers"] * 25,
                       "churn_probability": [.5] * 25,
                       "revenue_exposure_90d": [100.] * 25})
    result = compare_targeting(df, Selection("percentage", 10), Selection("percentage", 1))
    assert result["risk"]["summary"]["requested_customers"] == 3
    assert result["exposure"]["summary"]["requested_customers"] == 0
    assert result["exposure"]["summary"]["average_churn_probability_pct"] is None


@pytest.mark.parametrize("selection", [
    Selection("count", 0), Selection("count", -1), Selection("count", 1.5),
    Selection("percentage", 101), Selection("percentage", float("nan")),
    Selection("bad", 5), Selection("count", True), Selection("count", 2, 101),
])
def test_invalid_risk_selections(snapshots, selection):
    with pytest.raises(ValueError):
        compare_targeting(snapshots, selection, Selection("count", 1))


def test_invalid_observations_and_duplicates(snapshots):
    duplicated = pd.concat([snapshots, snapshots.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="multiple observations"):
        compare_targeting(duplicated, Selection("count", 1), Selection("count", 1))
    bad = snapshots.copy()
    bad["revenue_exposure_90d"] = bad["revenue_exposure_90d"].astype(object)
    bad.loc[0, "revenue_exposure_90d"] = "bad"
    with pytest.raises(ValueError, match="finite and nonnegative"):
        compare_targeting(bad, Selection("count", 1), Selection("count", 1))


def test_transactions_are_filtered_as_of_snapshot():
    obs = pd.DataFrame({"customer_id": ["A", "B"], "observation_date": ["2025-03-31"] * 2,
                        "customer_segment": ["Lost"] * 2, "churn_probability": [.5, .9]})
    tx = pd.DataFrame({"customer_id": ["A", "A", "A"],
                       "transaction_date": ["2025-03-01", "2025-03-15", "2025-04-02"],
                       "bill_amount": [100, 200, 9000]})
    original = obs.copy(deep=True)
    result = compare_targeting_with_transactions(obs, tx, Selection("count", 2), Selection("count", 2), estimator="adaptive")
    assert result["risk"]["summary"]["known_revenue_exposure_90d"] == 150
    assert result["risk"]["summary"]["exposure_estimates_missing"] == 1
    assert result["exposure"]["customers"].customer_id.tolist() == ["A"]
    pd.testing.assert_frame_equal(obs, original)


def test_dataframe_unchanged(snapshots):
    original = snapshots.copy(deep=True)
    compare_targeting(snapshots, Selection("count", 2), Selection("count", 2))
    pd.testing.assert_frame_equal(snapshots, original)


def test_demo_snapshot_integration_with_actual_model_and_transactions():
    from pathlib import Path
    from src.analytics.customer import build_customer_analytics
    from src.ml.prepare_dataset import load_ml_dataset

    root = Path(__file__).resolve().parents[1]
    features = load_ml_dataset(root / "data/training/customer_features_asof.csv")
    # Use five customers over multiple recorded dates to exercise exact-date selection.
    selected_ids = features.customer_id.drop_duplicates().head(5)
    features = features[features.customer_id.isin(selected_ids)].copy()
    analytics = build_customer_analytics(features, model_path=root / "models/random_forest.joblib")
    transactions = pd.read_csv(root / "data/training/transactions.csv")
    result = compare_targeting_with_transactions(
        analytics, transactions, Selection("count", 2), Selection("count", 2))
    assert result["observation_date"] == pd.to_datetime(features.observation_date).max().date().isoformat()
    assert result["risk"]["summary"]["selected_customers"] == 2
    assert result["exposure"]["summary"]["selected_customers"] == 2


def test_custom_snapshot_integration_and_historical_date_requires_snapshot():
    from pathlib import Path
    from src.data.custom_pipeline import build_custom_customer_analytics

    root = Path(__file__).resolve().parents[1]
    frames = {key: pd.read_csv(root / f"data/training/{key}.csv")
              for key in ("customers", "transactions", "campaigns")}
    ids = frames["customers"].customer_id.head(12)
    for key in frames:
        frames[key] = frames[key][frames[key].customer_id.isin(ids)].copy()
    analytics = build_custom_customer_analytics(frames, model_path=root / "models/random_forest.joblib")
    result = compare_targeting_with_transactions(
        analytics, frames["transactions"], Selection("count", 3), Selection("count", 2))
    assert result["risk"]["summary"]["selected_customers"] == 3
    assert result["exposure"]["summary"]["selected_customers"] == 2
    with pytest.raises(ValueError, match="No customer observations"):
        compare_targeting_with_transactions(
            analytics, frames["transactions"], Selection("count", 1), Selection("count", 1),
            observation_date="2000-01-01")


def test_no_eligible_risk_stops_whole_comparison(snapshots):
    with pytest.raises(NoEligibleCustomers, match="risk"):
        compare_targeting(snapshots, Selection("count", 1, 100), Selection("count", 1))


def test_known_exposure_total_is_unavailable_if_all_risk_selections_are_missing(snapshots):
    result = compare_targeting(snapshots, Selection("count", 1), Selection("count", 1))
    assert result["risk"]["summary"]["known_revenue_exposure_90d"] is None
    assert result["risk"]["summary"]["exposure_estimates_missing"] == 1


def test_exposure_threshold_zero_and_positive_score_rule(snapshots):
    result = compare_targeting(snapshots, Selection("count", 1), Selection("count", 10, 0))
    assert result["exposure"]["customers"].customer_id.tolist() == ["D", "B", "A"]
    assert result["exposure"]["summary"]["shortfall"] == 7
