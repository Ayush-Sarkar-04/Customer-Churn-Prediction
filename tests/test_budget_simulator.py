import numpy as np
import pandas as pd
import pytest

from src.analytics.budget_simulator import (
    BudgetScenario,
    simulate_retention_budget,
    simulate_retention_budget_with_transactions,
)


@pytest.fixture
def snapshots():
    return pd.DataFrame({
        "customer_id": ["B", "A", "C", "D", "E", "A"],
        "observation_date": ["2026-06-30"] * 5 + ["2026-03-31"],
        "customer_segment": ["At Risk", "At Risk", None, "Lost", "Lost", "Lost"],
        "churn_probability": [.5, .5, .9, 0., .29, .6],
        "revenue_exposure_90d": [300., 100., np.nan, 0., 0., 70.],
        "retention_priority_score": [70., 70., 80., 0., 20., 50.],
    })


def test_strategies_balances_ties_and_overlaps(snapshots):
    original = snapshots.copy(deep=True)
    result = simulate_retention_budget(snapshots, [
        BudgetScenario("Risk", "risk", 25),
        BudgetScenario("Exposure", "exposure", 35),
        BudgetScenario("Priority", "retention_priority", 100, 3),
    ], 10)
    risk, exposure, priority = (result["scenarios"][name] for name in ("Risk", "Exposure", "Priority"))
    assert result["observation_date"] == "2026-06-30"
    assert risk["customers"].customer_id.tolist() == ["C", "A"]
    assert exposure["customers"].customer_id.tolist() == ["B", "A"]
    assert priority["customers"].customer_id.tolist() == ["C", "A", "B"]
    assert risk["summary"]["spent"] == 20
    assert risk["summary"]["remaining_budget"] == 5
    assert risk["summary"]["eligible_customers"] == 4
    assert risk["summary"]["average_churn_probability_pct"] == pytest.approx(70)
    assert risk["summary"]["known_revenue_exposure_90d"] == 100
    assert risk["summary"]["exposure_estimates_available"] == 1
    assert risk["summary"]["exposure_estimates_missing"] == 1
    assert risk["summary"]["stop_reasons"] == ["budget_limit"]
    assert exposure["summary"]["stop_reasons"] == ["all_eligible_selected"]
    assert priority["summary"]["stop_reasons"] == ["customer_cap"]
    assert result["overlaps"] == [
        {"scenario_a": "Risk", "scenario_b": "Exposure", "both": 1, "a_only": 1, "b_only": 1},
        {"scenario_a": "Risk", "scenario_b": "Priority", "both": 2, "a_only": 0, "b_only": 1},
        {"scenario_a": "Exposure", "scenario_b": "Priority", "both": 2, "a_only": 0, "b_only": 1},
    ]
    assert risk["customers"]["rank"].tolist() == [1, 2]
    assert risk["customers"].intervention_cost.tolist() == [10, 10]
    assert "Rank 1" in risk["customers"].iloc[0].explanation
    pd.testing.assert_frame_equal(snapshots, original)


def test_shared_thresholds_repeated_strategy_and_double_limit(snapshots):
    result = simulate_retention_budget(snapshots, [
        BudgetScenario("Both", "risk", 30, 3),
        BudgetScenario("More", "risk", 100),
        BudgetScenario("Exposure", "exposure", 20),
        BudgetScenario("Priority", "retention_priority", 20),
    ], 10, thresholds={"risk": 29, "exposure": 300, "retention_priority": 70})
    scenarios = result["scenarios"]
    assert scenarios["Both"]["summary"]["stop_reasons"] == ["budget_limit", "customer_cap"]
    assert scenarios["More"]["customers"].customer_id.tolist() == ["C", "A", "B", "E"]
    assert scenarios["Exposure"]["customers"].customer_id.tolist() == ["B"]
    assert scenarios["Priority"]["customers"].customer_id.tolist() == ["C", "A"]
    assert scenarios["Priority"]["customers"].threshold_unit.eq("points").all()


def test_zero_cost_and_zero_budget(snapshots):
    result = simulate_retention_budget(snapshots, [
        BudgetScenario("Free", "risk", 0),
        BudgetScenario("Capped", "risk", 20, 1),
    ], 0)
    free, capped = (result["scenarios"][name]["summary"] for name in ("Free", "Capped"))
    assert free["selected_customers"] == 4
    assert free["spent"] == free["remaining_budget"] == 0
    assert capped["selected_customers"] == 1
    assert capped["spent"] == 0
    assert capped["remaining_budget"] == 20
    assert capped["stop_reasons"] == ["customer_cap"]
    assert capped["known_revenue_exposure_90d"] is None


def test_individual_errors_do_not_prevent_other_scenarios(snapshots):
    result = simulate_retention_budget(snapshots, [
        BudgetScenario("Too little", "risk", 9),
        BudgetScenario("Negative", "risk", -1),
        BudgetScenario("Fraction", "risk", 20.5),
        BudgetScenario("Bad cap", "risk", 30, 0),
        BudgetScenario("Unknown", "bad", 30),
        BudgetScenario("No exposure", "exposure", 30),
        BudgetScenario("Works", "risk", 30),
        BudgetScenario("Priority", "retention_priority", 30),
    ], 10, segments=["Unknown"])
    scenarios = result["scenarios"]
    for name in ("Too little", "Negative", "Fraction", "Bad cap", "Unknown", "No exposure"):
        assert scenarios[name]["status"] == "error"
        assert scenarios[name]["error"]
    assert scenarios["Works"]["customers"].customer_id.tolist() == ["C"]
    assert scenarios["Priority"]["customers"].customer_id.tolist() == ["C"]
    assert result["overlaps"] == [
        {"scenario_a": "Works", "scenario_b": "Priority", "both": 1, "a_only": 0, "b_only": 0}
    ]


@pytest.mark.parametrize("cost", [-1, 0.5, True, float("nan"), float("inf")])
def test_bad_shared_cost(snapshots, cost):
    with pytest.raises(ValueError):
        simulate_retention_budget(snapshots, [BudgetScenario("Risk", "risk", 20)], cost)


@pytest.mark.parametrize("thresholds", [{"risk": 101}, {"risk": -1}, {"retention_priority": 101},
                                         {"exposure": float("inf")}, {"invalid": 0}])
def test_bad_shared_threshold(snapshots, thresholds):
    with pytest.raises(ValueError):
        simulate_retention_budget(snapshots, [BudgetScenario("Risk", "risk", 20)], 10,
                                  thresholds=thresholds)


def test_shared_scenario_identity(snapshots):
    with pytest.raises(ValueError, match="unique"):
        simulate_retention_budget(snapshots, [BudgetScenario("Plan", "risk", 20),
                                             BudgetScenario(" plan ", "risk", 20)], 10)
    with pytest.raises(ValueError, match="at least one"):
        simulate_retention_budget(snapshots, [], 10)
    with pytest.raises(ValueError, match="nonblank"):
        simulate_retention_budget(snapshots, [BudgetScenario(" ", "risk", 20)], 10)


def test_saved_snapshot_dates_and_multiple_segments(snapshots):
    plans = [BudgetScenario("Plan", "risk", 100)]
    result = simulate_retention_budget(snapshots, plans, 10, segments=["At Risk", "Unknown"])
    assert result["population_customers"] == 3
    assert result["scenarios"]["Plan"]["customers"].customer_id.tolist() == ["C", "A", "B"]
    historical = simulate_retention_budget(snapshots, plans, 10, observation_date="31-03-2026")
    assert historical["scenarios"]["Plan"]["customers"].customer_id.tolist() == ["A"]
    with pytest.raises(ValueError, match="No customer observations"):
        simulate_retention_budget(snapshots, plans, 10, observation_date="2026-04-01")
    with pytest.raises(ValueError, match="multiple observations"):
        simulate_retention_budget(pd.concat([snapshots, snapshots.iloc[[0]]]), plans, 10)


def test_priority_missing_score_isolated(snapshots):
    result = simulate_retention_budget(snapshots.drop(columns="retention_priority_score"), [
        BudgetScenario("Priority", "retention_priority", 10),
        BudgetScenario("Risk", "risk", 10),
    ], 10)
    assert result["scenarios"]["Priority"]["status"] == "error"
    assert result["scenarios"]["Risk"]["status"] == "ok"


def test_transactions_as_of_and_empty_segment():
    obs = pd.DataFrame({"customer_id": ["A", "B"], "observation_date": ["2025-03-31"] * 2,
                        "customer_segment": ["Lost"] * 2, "churn_probability": [.5, .9],
                        "retention_priority_score": [70, 80]})
    tx = pd.DataFrame({"customer_id": ["A", "A", "A"],
                       "transaction_date": ["2025-03-01", "2025-03-15", "2025-04-02"],
                       "bill_amount": [100, 200, 9000]})
    plans = [BudgetScenario("Risk", "risk", 20), BudgetScenario("Priority", "retention_priority", 20)]
    originals = (obs.copy(deep=True), tx.copy(deep=True))
    result = simulate_retention_budget_with_transactions(obs, tx, plans, 10, estimator="adaptive")
    for name in ("Risk", "Priority"):
        assert result["scenarios"][name]["summary"]["known_revenue_exposure_90d"] == 150
        assert result["scenarios"][name]["summary"]["exposure_estimates_missing"] == 1
    empty = simulate_retention_budget_with_transactions(obs, tx, plans, 10, segments=["Unknown"])
    assert empty["population_customers"] == 0
    assert not empty["overlaps"]
    assert all(s["status"] == "error" for s in empty["scenarios"].values())
    pd.testing.assert_frame_equal(obs, originals[0])
    pd.testing.assert_frame_equal(tx, originals[1])


@pytest.mark.parametrize("custom", [False, True])
def test_real_model_demo_and_custom_integration(custom):
    from pathlib import Path
    from src.analytics.customer import build_customer_analytics
    from src.data.custom_pipeline import build_custom_customer_analytics
    from src.ml.prepare_dataset import load_ml_dataset

    root = Path(__file__).resolve().parents[1]
    model = root / "models/random_forest.joblib"
    data = root / "data/training"
    transactions = pd.read_csv(data / "transactions.csv")
    if custom:
        frames = {key: pd.read_csv(data / f"{key}.csv")
                  for key in ("customers", "transactions", "campaigns")}
        ids = frames["customers"].customer_id.head(12)
        frames = {key: frame[frame.customer_id.isin(ids)].copy() for key, frame in frames.items()}
        analytics = build_custom_customer_analytics(frames, model_path=model)
        transactions = frames["transactions"]
    else:
        features = load_ml_dataset(data / "customer_features_asof.csv")
        ids = features.customer_id.drop_duplicates().head(12)
        analytics = build_customer_analytics(features[features.customer_id.isin(ids)], model_path=model)

    plans = [BudgetScenario(name, name, 25) for name in ("risk", "exposure", "retention_priority")]
    result = simulate_retention_budget_with_transactions(analytics, transactions, plans, 10)
    assert result["observation_date"] == pd.to_datetime(analytics.observation_date).max().date().isoformat()
    for name, scenario in result["scenarios"].items():
        assert scenario["status"] == "ok", scenario
        assert scenario["summary"]["selected_customers"] == 2
        assert scenario["summary"]["spent"] == 20
        assert scenario["summary"]["remaining_budget"] == 5
    if custom:
        with pytest.raises(ValueError, match="No customer observations"):
            simulate_retention_budget_with_transactions(analytics, transactions, plans, 10,
                                                        observation_date="2000-01-01")
