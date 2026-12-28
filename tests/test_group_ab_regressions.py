import json

import joblib
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.analytics.custom_model_evaluation import _calculate_future_90d_outcomes
from src.data.dates import parse_project_dates
from src.data.validator import validate_uploaded_datasets, validate_dataset
from src.data.schema import CAMPAIGN_COLUMNS
from src.features.feature_engineering import build_customer_features
from src.ml.prepare_dataset import FEATURE_COLUMNS, prepare_features
from src.ml.predict import predict_customers
from src.ml.train import temporal_split


def test_dates_do_not_swap_iso_month_and_day():
    dates = parse_project_dates(pd.Series(["03-04-2025", "2025-03-04", "bad"]))
    assert dates.iloc[0] == pd.Timestamp("2025-04-03")
    assert dates.iloc[1] == pd.Timestamp("2025-03-04")
    assert pd.isna(dates.iloc[2])


def test_features_only_use_known_purchases_and_redemptions():
    customers = pd.DataFrame({"customer_id": ["A"], "registration_date": ["01-01-2024"]})
    tx = pd.DataFrame({"customer_id": ["A", "A"], "transaction_id": ["1", "2"],
                       "transaction_date": ["01-01-2025", "15-02-2025"], "bill_amount": [10, 100]})
    cp = pd.DataFrame({"customer_id": ["A"], "campaign_date": ["10-01-2025"],
                       "sent": [1], "delivered": [1], "clicked": [1], "redeemed": [1],
                       "redemption_date": ["15-02-2025"]})
    features = build_customer_features(customers, tx, cp, pd.Timestamp("2025-01-31")).iloc[0]
    assert features["frequency"] == 1
    assert features["previous_redemptions"] == 0
    assert features["campaigns_redeemed"] == 0
    assert features["campaigns_since_last_purchase"] == 1
    assert "clicked" not in FEATURE_COLUMNS


def test_inference_needs_no_target_and_rejects_invalid_rows():
    frame = pd.DataFrame({col: [1, 2] for col in FEATURE_COLUMNS}, index=[9, 20])
    assert prepare_features(frame).index.tolist() == [9, 20]
    frame.loc[9, "recency"] = None
    with pytest.raises(ValueError, match="non-finite"):
        predict_customers(frame.assign(customer_id=["A", "B"]))


def test_prediction_keeps_customer_order_without_target():
    frame = pd.DataFrame({col: [1, 2] for col in FEATURE_COLUMNS}, index=[9, 20])
    result = predict_customers(frame.assign(customer_id=["A", "B"]))
    assert result.customer_id.tolist() == ["A", "B"]


def test_numeric_ids_match_future_purchases():
    tx = pd.DataFrame({"customer_id": [1], "transaction_date": ["01-05-2025"]})
    result = _calculate_future_90d_outcomes([1], pd.Timestamp("2025-04-01"), tx)
    assert result.loc[0, "churn"] == 0


def test_missing_id_returns_validation_errors():
    result = validate_uploaded_datasets(pd.DataFrame({"age": [30]}),
                                        pd.DataFrame({"customer_id": [1]}),
                                        pd.DataFrame({"customer_id": [1]}))
    assert not result["valid"]


def test_invalid_campaign_flags_are_rejected():
    row = {col: [1] for col in CAMPAIGN_COLUMNS}
    row.update(campaign_date=["01-01-2025"], redemption_date=["02-01-2025"],
               campaign_id=["C"], customer_id=["A"], campaign_type=["x"], reward_type=["x"], clicked=[5])
    assert not validate_dataset(pd.DataFrame(row), "campaign", CAMPAIGN_COLUMNS, "campaign_id")["valid"]


def test_temporal_split_embargoes_labels():
    frame = pd.DataFrame({"observation_date": pd.to_datetime(
        ["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"]).repeat(2),
        "churn": [0, 1] * 4})
    train, val, test = temporal_split(frame)
    assert train.observation_date.max() + pd.Timedelta(days=90) <= val.observation_date.min()
    assert val.observation_date.max() + pd.Timedelta(days=90) <= test.observation_date.min()


def test_saved_evaluation_matches_report_and_mature_boundary():
    report = json.load(open("models/evaluation_metrics.json", encoding="utf-8"))
    evaluation = pd.read_csv("models/evaluation_predictions.csv")
    assert roc_auc_score(evaluation.churn, evaluation.churn_probability) == pytest.approx(report["test"]["roc_auc"])
    date = pd.to_datetime(evaluation.observation_date).max()
    assert date + pd.Timedelta(days=90) <= pd.Timestamp(report["coverage_end"])
    assert list(joblib.load("models/random_forest.joblib").feature_names_in_) == FEATURE_COLUMNS


def test_custom_evaluation_excludes_future_registrations(tmp_path, monkeypatch):
    import numpy as np
    from src.analytics.custom_model_evaluation import build_custom_model_evaluation

    class Model:
        def predict_proba(self, X):
            return np.tile([0.6, 0.4], (len(X), 1))

    model_path = tmp_path / "model.joblib"
    model_path.touch()
    monkeypatch.setattr("src.ml.predict.joblib.load", lambda _: Model())
    customers = pd.DataFrame({"customer_id": [1, 2],
                              "registration_date": ["01-01-2024", "01-02-2026"]})
    tx = pd.DataFrame({"customer_id": [1, 2], "transaction_id": [1, 2],
                       "transaction_date": ["01-01-2026", "01-05-2026"], "bill_amount": [10, 20]})
    campaigns = pd.DataFrame({"customer_id": [1], "campaign_date": ["01-01-2026"],
                              "sent": [1], "delivered": [1], "clicked": [0], "redeemed": [0],
                              "redemption_date": [None]})
    result = build_custom_model_evaluation(customers, tx, campaigns, model_path=model_path, coverage_end="2026-05-01")
    assert result.customer_id.tolist() == ["1"]


def test_custom_evaluation_rejects_pretraining_cutoff(tmp_path):
    from src.analytics.custom_model_evaluation import build_custom_model_evaluation
    (tmp_path / "evaluation_metrics.json").write_text(
        '{"train_label_end": "2025-12-29"}', encoding="utf-8"
    )
    customers = pd.DataFrame({"customer_id": ["A"], "registration_date": ["01-01-2024"]})
    tx = pd.DataFrame({"customer_id": ["A", "A"], "transaction_date": ["01-01-2024", "01-06-2025"]})
    with pytest.raises(ValueError, match="training-label cutoff"):
        build_custom_model_evaluation(customers, tx, pd.DataFrame(), model_path=tmp_path / "model.joblib", coverage_end="2025-06-01")
