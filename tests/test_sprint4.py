import json
from pathlib import Path

import pandas as pd
import pytest

from src.analytics.pipeline import build_analytics_snapshot, plan_snapshot
from src.analytics.targeting import Selection
from src.analytics.budget_simulator import BudgetScenario
from src.analytics.custom_model_evaluation import build_custom_model_evaluation
from src.data.campaign_integrity import reconcile_campaign_outcomes, verify_purchase_windows
from src.ml.model_bundle import MODEL_FILES, resolve_model_path
from src.ml.predict import load_model
from src.ml.prepare_dataset import load_ml_dataset, prepare_ml_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo():
    frames = [pd.read_csv(ROOT / "data/training" / f"{name}.csv")
              for name in ("customers", "transactions", "campaigns")]
    features = load_ml_dataset(ROOT / "data/training/customer_features_asof.csv")
    return frames, features


def test_artifacts_temporal_and_selection_metadata(demo):
    metadata = json.loads((ROOT / "models/evaluation_metrics.json").read_text())
    test_date = metadata["partitions"]["test"]["dates"][0]
    assert all(f["train_label_end"] <= f["validation_date"] < test_date for f in metadata["folds"])
    assert metadata["train_label_end"] <= test_date
    assert metadata["trials_per_model"] == 25
    assert set(metadata["models"]) == set(MODEL_FILES)
    predictions = pd.read_csv(ROOT / "models/evaluation_predictions.csv")
    features = demo[1]
    X, _ = prepare_ml_dataset(features[features.observation_date.astype(str).eq(test_date)])
    for name, file in MODEL_FILES.items():
        model = load_model(resolve_model_path(name))
        p = model.predict_proba(X)[:, 1]
        assert (abs(predictions[f"probability_{Path(file).stem}"] - p) < 1e-12).all()
        assert (model.predict(X) == (p >= model.threshold)).all()
        assert metadata["models"][name]["validation"]["recall"] >= .8
    assert resolve_model_path() == resolve_model_path(metadata["selected_model"])


def test_shared_planning_snapshot_and_missing_optional(demo):
    frames, features = demo
    snapshot = build_analytics_snapshot(*frames, features=features)
    result = plan_snapshot(snapshot, risk=Selection("count", 10), exposure=Selection("count", 10),
                           scenarios=[BudgetScenario("Risk", "risk", 100)], cost_per_customer=10)
    assert result["targeting"]["status"] == result["budget"]["status"] == "ok"
    risk = result["targeting"]["data"]["risk"]["customers"]
    budget = result["budget"]["data"]["scenarios"]["Risk"]["customers"]
    assert risk.customer_id.tolist() == budget.customer_id.tolist()
    assert result["campaign"]["status"] == "unavailable"
    with pytest.raises(ValueError, match="No saved snapshot"):
        build_analytics_snapshot(*frames, features=features, observation_date="2026-06-29")


def test_verified_campaign_join_and_mature_flags(demo):
    _, tx, campaign = demo[0]
    outcomes = pd.read_csv(ROOT / "data/analytics/campaign_outcomes.csv")
    result = reconcile_campaign_outcomes(outcomes, campaign)
    assert result.redemption_date.notna().sum() == 701
    report = verify_purchase_windows(result, tx, coverage_end="2026-08-27")
    assert all(v["mismatches"] == 0 for v in report.values())
    assert report["30"]["incomplete"] == 970
    changed = campaign.copy()
    changed.loc[0, "customer_id"] = "different"
    with pytest.raises(ValueError, match="disagree"):
        reconcile_campaign_outcomes(outcomes, changed)


def test_custom_coverage_is_not_inferred(demo):
    with pytest.raises(ValueError, match="Confirm"):
        build_custom_model_evaluation(*demo[0])


def test_invalid_core_data_rejected(demo):
    frames, features = demo
    invalid = frames[0].drop(columns="customer_id")
    with pytest.raises(ValueError, match="Invalid core data"):
        build_analytics_snapshot(invalid, *frames[1:], features=features)


def test_small_temporal_search_exercises_training_and_explanation(demo):
    from src.ml.optimization import optimize_models, explanation, metrics
    mature = demo[1].dropna(subset=["churn"])
    models, default, reports, dev, test, folds = optimize_models(mature, trials=1)
    assert default in models and len(models) == 4
    assert all(v["trials"] == 1 for v in reports.values())
    X, y = prepare_ml_dataset(test)
    for name, model in models.items():
        scores = metrics(y, model.predict_proba(X)[:, 1], model.threshold)
        assert 0 <= scores["pr_auc"] <= 1
        assert set(explanation(model, X, y)["permutation_pr_auc"]) == set(X.columns)


def test_revenue_estimator_report_and_temporal_separation(demo):
    from src.analytics.revenue_evaluation import evaluate_revenue_estimators
    report = evaluate_revenue_estimators(demo[1], demo[0][1], "2026-08-27")
    assert report["selected"] == "180d"
    assert report["coverage_verified"] is False
    assert report["test"]["180d"]["rows"] == 821
    assert report["validation"]["180d"]["mae"] < report["validation"]["adaptive"]["mae"]


def test_optional_campaign_outcomes_do_not_block_budget(demo):
    frames, features = demo
    snapshot = build_analytics_snapshot(*frames, features=features)
    outcomes = pd.read_csv(ROOT / "data/analytics/campaign_outcomes.csv")
    result = plan_snapshot(snapshot, scenarios=[BudgetScenario("Risk", "risk", 100)],
                           cost_per_customer=10, campaign_outcomes=outcomes,
                           confirmed_campaign_coverage="2026-08-31",
                           delivery_at_campaign_date=True)
    assert result["budget"]["status"] == result["campaign"]["status"] == "ok"
    result = plan_snapshot(snapshot, campaign_outcomes=outcomes.drop(columns="campaign_id"),
                           confirmed_campaign_coverage="2026-08-31")
    assert result["campaign"]["status"] == "invalid"
