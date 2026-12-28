"""Persist the selected feature subset, calibration and operating threshold."""
import json

import numpy as np
from config import MODEL_DIR

from src.ml.prepare_dataset import FEATURE_COLUMNS


MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting.joblib",
}


def model_metadata():
    path = MODEL_DIR / "evaluation_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def resolve_model_path(name=None):
    if name is None:
        name = model_metadata().get("selected_model", "Random Forest")
        if name == "Random Forest (preselected dashboard model)":
            name = "Random Forest"
    if name not in MODEL_FILES:
        raise ValueError(f"Unknown churn model: {name}")
    return MODEL_DIR / MODEL_FILES[name]


class ChurnModel:
    def __init__(self, estimator, features, calibrator, threshold):
        self.estimator = estimator
        self.features = list(features)
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.feature_names_in_ = np.array(FEATURE_COLUMNS, dtype=object)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = self.estimator.predict_proba(X[self.features])[:, 1]
        if self.calibrator is not None:
            if hasattr(self.calibrator, "predict_proba"):
                p = self.calibrator.predict_proba(p.reshape(-1, 1))[:, 1]
            else:
                p = self.calibrator.predict(p)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    @property
    def feature_importances_(self):
        """Compatibility table: normalized absolute native signal, zero for excluded inputs."""
        model = self.estimator
        if hasattr(model, "named_steps"):
            model = model[-1]
        values = (model.feature_importances_ if hasattr(model, "feature_importances_")
                  else np.abs(model.coef_[0]))
        total = values.sum()
        scores = dict(zip(self.features, values / total if total else values))
        return np.array([scores.get(name, 0.) for name in FEATURE_COLUMNS])
