"""Rebuild as-of cohorts and train with temporally separated, mature labels."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data.dates import parse_project_dates
from src.features.churn_label import calculate_churn_label
from src.features.feature_engineering import build_customer_features
from src.ml.optimization import MODEL_FILES, optimize_models, metrics, explanation
from src.ml.prepare_dataset import DATASET_COLUMNS, load_ml_dataset, prepare_ml_dataset

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "training"


def split_dataset(X, y, test_size=0.2, random_state=42):
    """Random baseline for experiments only. The training entry point uses temporal_split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def temporal_split(frame):
    """Use the latest mature date for test and embargo labels before each boundary."""
    dates = parse_project_dates(frame["observation_date"])
    if dates.isna().any() or frame["churn"].isna().any():
        raise ValueError("Temporal split requires valid dates and mature labels.")
    test_date = dates.max()
    candidates = dates[dates + pd.Timedelta(days=90) <= test_date]
    if candidates.empty:
        raise ValueError("Not enough history for a validation cohort.")
    validation_date = candidates.max()
    train = frame.loc[dates + pd.Timedelta(days=90) <= validation_date].copy()
    validation = frame.loc[dates == validation_date].copy()
    test = frame.loc[dates == test_date].copy()
    if train.empty or any(part["churn"].nunique() < 2 for part in (train, validation, test)):
        raise ValueError("Each temporal partition needs both classes and sufficient history.")
    return train, validation, test


def create_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }


def train_models(X_train, y_train):
    return {name: model.fit(X_train, y_train) for name, model in create_models().items()}


def save_models(trained_models):
    paths = MODEL_FILES
    (ROOT / "models").mkdir(exist_ok=True)
    for name, model in trained_models.items():
        joblib.dump(model, ROOT / "models" / paths[name])


def build_cohorts(coverage_end):
    # Preserve the original quarterly observation schedule. The legacy table
    # supplies dates only; its feature values and labels are never reused.
    schedule = parse_project_dates(load_ml_dataset(DATA / "customer_features.csv")["observation_date"])
    if schedule.isna().any():
        raise ValueError("Invalid observation dates in the schedule.")
    customers = pd.read_csv(DATA / "customers.csv", dtype={"customer_id": "string"})
    transactions = pd.read_csv(DATA / "transactions.csv", dtype={"customer_id": "string"})
    campaigns = pd.read_csv(DATA / "campaigns.csv", dtype={"customer_id": "string"})
    registered = parse_project_dates(customers["registration_date"])
    if registered.isna().any():
        raise ValueError("Invalid registration dates.")
    tx_dates = parse_project_dates(transactions["transaction_date"])
    if tx_dates.isna().any() or tx_dates.max() > coverage_end:
        raise ValueError("Invalid transaction dates or transactions beyond declared coverage.")
    cohorts = []
    for date in sorted(schedule.unique()):
        date = pd.Timestamp(date)
        if date > coverage_end:
            continue
        eligible = customers.loc[registered <= date]
        features = build_customer_features(eligible, transactions, campaigns, date)
        if date + pd.Timedelta(days=90) <= coverage_end:
            labels = calculate_churn_label(eligible, transactions, date)
            labels = labels.rename(columns={"future_90_day_purchases": "future_90d_purchases"})
            features = features.merge(labels, on="customer_id", validate="one_to_one")
        else:
            features["future_90d_purchases"] = pd.NA
            features["churn"] = pd.NA
        cohorts.append(features[DATASET_COLUMNS])
    if not cohorts:
        raise ValueError("No observations before the declared coverage end.")
    return pd.concat(cohorts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coverage-end", required=True, help="Declared complete transaction coverage end, YYYY-MM-DD")
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--min-recall", type=float, default=.8)
    args = parser.parse_args()
    coverage_end = pd.Timestamp(args.coverage_end)
    frame = build_cohorts(coverage_end)
    mature = frame.loc[frame["churn"].notna()].copy()
    models, selected, reports, dev, test, folds = optimize_models(mature, args.trials, args.min_recall)
    X_test, y_test = prepare_ml_dataset(test)
    from src.analytics.segmentation import assign_customer_segments
    evaluation = assign_customer_segments(test[["customer_id", "recency", "frequency", "monetary"]])
    evaluation["observation_date"] = test["observation_date"].values
    evaluation["churn"] = y_test.to_numpy()
    from src.analytics.segment_model_audit import calculate_segment_model_audit
    for name, model in models.items():
        probabilities = model.predict_proba(X_test)[:, 1]
        reports[name]["test"] = metrics(y_test, probabilities, model.threshold)
        reports[name]["explanations"] = explanation(model, X_test, y_test)
        audit = calculate_segment_model_audit(y_test, model.predict(X_test), evaluation["customer_segment"], probabilities)
        # Audit returns a dataframe in the existing backend.
        if isinstance(audit, pd.DataFrame):
            audit = audit.copy()
            audit["reliability_warning"] = ((audit["sample_count"] < 30) |
                                            (audit["actual_churn_rate"] * audit["sample_count"] < 10) |
                                            (audit["recall"] < args.min_recall) |
                                            (audit["false_positive_rate"] > .5) |
                                            ((1 - audit["actual_churn_rate"]) * audit["sample_count"] < 10))
            reports[name]["segment_audit"] = json.loads(audit.to_json(orient="records"))
        else:
            reports[name]["segment_audit"] = audit
        evaluation[f"probability_{MODEL_FILES[name].removesuffix('.joblib')}"] = probabilities
        if name == selected:
            evaluation["churn_probability"] = probabilities
            evaluation["churn_prediction"] = model.predict(X_test)
    save_models(models)
    frame.to_csv(DATA / "customer_features_asof.csv", index=False)
    evaluation.to_csv(ROOT / "models" / "evaluation_predictions.csv", index=False)
    metadata = {
        "coverage_end": str(coverage_end.date()),
        "coverage_assumption": "Declared demo transaction cutoff; source completeness unverified.",
        "train_label_end": str((parse_project_dates(dev["observation_date"]).max()
                                + pd.Timedelta(days=90)).date()),
        "selected_model": selected,
        "model_files": MODEL_FILES,
        "threshold": models[selected].threshold,
        "minimum_validation_recall": args.min_recall,
        "trials_per_model": args.trials,
        "sklearn_version": sklearn.__version__,
        "feature_columns": list(X_test.columns),
        "source_sha256": {name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
                          for name in ("customers.csv", "transactions.csv", "campaigns.csv", "customer_features.csv")},
        "partitions": {name: {"rows": len(part), "dates": sorted(part["observation_date"].astype(str).unique().tolist())}
                       for name, part in (("development", dev), ("test", test))},
        "folds": [{"train_rows": len(t), "train_label_end": str((parse_project_dates(t["observation_date"]).max()
                   + pd.Timedelta(days=90)).date()), "validation_date": str(parse_project_dates(v["observation_date"]).max().date()),
                   "validation_rows": len(v)} for t, v in folds],
        "validation": {name: report["validation"] for name, report in reports.items()},
        "test": reports[selected]["test"],
        "models": reports,
        "evaluation_limitations": [
            "Latest mature cohort excluded from this run's tuning, calibration and model selection.",
            "The same holdout was reported in older project versions; independent future data is still needed.",
            "Repeated customers across dates are permitted for temporal deployment evaluation.",
            "PR-AUC is average precision; test segment results are descriptive."
        ],
    }
    (ROOT / "models" / "evaluation_metrics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"selected_model": selected, "test": metadata["test"]}, indent=2))


if __name__ == "__main__":
    main()
