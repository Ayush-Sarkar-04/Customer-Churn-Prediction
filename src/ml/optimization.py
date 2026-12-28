"""Chronological model search, calibration and threshold selection."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.ml.model_bundle import ChurnModel, MODEL_FILES
from src.ml.prepare_dataset import FEATURE_COLUMNS, prepare_ml_dataset

SEED = 42
SUBSETS = [
    FEATURE_COLUMNS,
    [c for c in FEATURE_COLUMNS if c not in {"average_bill", "campaigns_since_last_purchase"}],
    ["customer_tenure", "recency", "frequency", "monetary", "average_purchase_gap"],
]
SPACES = {
    "Logistic Regression": {"C": [.01, .05, .2, 1, 5, 20]},
    "Decision Tree": {"max_depth": [2, 3, 5, 8, None], "min_samples_leaf": [5, 15, 30, 60]},
    "Random Forest": {"n_estimators": [40, 80, 120], "max_depth": [3, 6, 10, None],
                      "min_samples_leaf": [3, 10, 25], "max_features": ["sqrt", .8]},
    "Gradient Boosting": {"n_estimators": [40, 80, 120], "learning_rate": [.03, .07, .15],
                          "max_depth": [1, 2, 3], "min_samples_leaf": [10, 25]},
}


def expanding_partitions(frame):
    dates = pd.to_datetime(frame["observation_date"])
    if dates.isna().any() or not frame["churn"].isin([0, 1]).all():
        raise ValueError("Temporal optimization needs valid dates and mature binary labels.")
    test_date = dates.max()
    dev = frame.loc[dates + pd.Timedelta(days=90) <= test_date].copy()
    test = frame.loc[dates == test_date].copy()
    d = pd.to_datetime(dev["observation_date"])
    folds = []
    for date in sorted(d.unique()):
        train = dev.loc[d + pd.Timedelta(days=90) <= date]
        val = dev.loc[d == date]
        if train["churn"].nunique() == 2 and val["churn"].nunique() == 2:
            folds.append((train, val))
    if len(folds) < 2 or test["churn"].nunique() != 2:
        raise ValueError("Need at least two mature expanding validation folds and a two-class final test.")
    return dev, test, folds


def operating_threshold(y, p, min_recall=.8):
    if not 0 < min_recall <= 1:
        raise ValueError("Minimum recall must be in (0, 1].")
    precision, recall, thresholds = precision_recall_curve(y, p)
    eligible = np.flatnonzero(recall[:-1] >= min_recall)
    if not len(eligible):
        raise ValueError("No threshold meets the recall requirement.")
    i = max(eligible, key=lambda j: (precision[j], recall[j], thresholds[j]))
    return float(thresholds[i])


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)), "f1_score": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "threshold": float(threshold), "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def _fit(name, X, y, settings):
    config = dict(settings)
    features = config.pop("features")
    balance = config.pop("balance")
    if name == "Logistic Regression":
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED, **config))
    elif name == "Decision Tree":
        estimator = DecisionTreeClassifier(random_state=SEED, **config)
    elif name == "Random Forest":
        estimator = RandomForestClassifier(random_state=SEED, n_jobs=1, **config)
    else:
        estimator = GradientBoostingClassifier(random_state=SEED, **config)
    X = X[features]
    kwargs = {}
    if balance == "weighted":
        key = "logisticregression__sample_weight" if name == "Logistic Regression" else "sample_weight"
        kwargs[key] = compute_sample_weight("balanced", y)
    elif balance == "resampled":
        rng = np.random.default_rng(SEED)
        y_array = np.asarray(y)
        groups = [np.flatnonzero(y_array == cls) for cls in (0, 1)]
        size = max(map(len, groups))
        ix = np.concatenate([np.r_[g, rng.choice(g, size=size-len(g), replace=True)] for g in groups])
        X, y = X.iloc[ix], y.iloc[ix]
    estimator.fit(X, y, **kwargs)
    return estimator


def _calibrate(method, p, y):
    if method == "sigmoid":
        return LogisticRegression(C=1e3, max_iter=1000).fit(p.reshape(-1, 1), y)
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(p, y)
    return None


def _apply(calibrator, p):
    if calibrator is None:
        return p
    if hasattr(calibrator, "predict_proba"):
        return calibrator.predict_proba(p.reshape(-1, 1))[:, 1]
    return calibrator.predict(p)


def _rank(records):
    ranks = pd.DataFrame(records)[["pr_auc", "brier_score", "precision"]].rank(
        ascending=False, method="average")
    ranks["brier_score"] = pd.DataFrame(records)["brier_score"].rank(ascending=True, method="average")
    return ranks.mean(axis=1).to_numpy()


def optimize_models(frame, trials=25, min_recall=.8):
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
        raise ValueError("trials must be a positive integer.")
    dev, test, folds = expanding_partitions(frame)
    prepared = [(prepare_ml_dataset(train), prepare_ml_dataset(val)) for train, val in folds]
    y_all = np.concatenate([np.asarray(y) for _, (_, y) in prepared])
    fold_dates = np.concatenate([pd.to_datetime(v["observation_date"]).to_numpy() for _, v in folds])
    x_dev, y_dev = prepare_ml_dataset(dev)
    models, reports = {}, {}
    for name, space in SPACES.items():
        configs = list(ParameterSampler({**space, "features": SUBSETS,
                                        "balance": ["unweighted", "weighted", "resampled"]},
                                       n_iter=trials, random_state=SEED))
        scores, predictions = [], []
        for config in configs:
            probs = []
            for (X, y), (Xv, _) in prepared:
                model = _fit(name, X, y, config)
                probs.append(model.predict_proba(Xv[config["features"]])[:, 1])
            p = np.concatenate(probs)
            predictions.append(p)
            scores.append(metrics(y_all, p, operating_threshold(y_all, p, min_recall)))
        ranks = _rank(scores)
        # Equal rank: prefer fewer features, then deterministic trial order.
        chosen = min(range(len(configs)), key=lambda i: (ranks[i], len(configs[i]["features"]), i))
        config, raw = configs[chosen], predictions[chosen]
        calibration_results = {}
        # Calibration is fitted only on earlier OOF labels mature at each evaluation fold.
        unique = sorted(set(fold_dates))
        eval_indices = []
        for date in unique:
            past = fold_dates + np.timedelta64(90, "D") <= date
            if len(np.unique(y_all[past])) == 2:
                eval_indices.append((past, fold_dates == date))
        if not eval_indices:
            raise ValueError("Not enough earlier mature OOF labels for calibration validation.")
        actual = np.concatenate([y_all[now] for _, now in eval_indices])
        for method in ("none", "sigmoid", "isotonic"):
            p = np.concatenate([_apply(_calibrate(method, raw[past], y_all[past]), raw[now])
                                for past, now in eval_indices])
            calibration_results[method] = metrics(actual, p, operating_threshold(actual, p, min_recall))
        base = calibration_results["none"]
        choices = [m for m, v in calibration_results.items()
                   if v["brier_score"] <= base["brier_score"] and v["log_loss"] <= base["log_loss"]]
        method = min(choices, key=lambda m: calibration_results[m]["brier_score"])
        val = calibration_results[method]
        fitted = _fit(name, x_dev, y_dev, config)
        bundle = ChurnModel(fitted, config["features"], _calibrate(method, raw, y_all), val["threshold"])
        models[name] = bundle
        reports[name] = {"settings": config, "trials": len(configs), "validation": val,
                         "calibration": method, "calibration_comparison": calibration_results,
                         "search_validation": scores[chosen], "search_trials": [
                             {"settings": c, "metrics": s} for c, s in zip(configs, scores)]}
        print(f"{name}: {len(configs)} trials; {method}; validation PR-AUC {val['pr_auc']:.3f}", flush=True)
    names = list(models)
    ranks = _rank([reports[n]["validation"] for n in names])
    selected = min(range(len(names)), key=lambda i: (ranks[i], len(models[names[i]].features), i))
    for i, name in enumerate(names):
        reports[name]["selection_rank"] = float(ranks[i])
    return models, names[selected], reports, dev, test, folds


def explanation(model, X, y):
    native = model.estimator
    if hasattr(native, "named_steps"):
        native = native[-1]
    coefficients = getattr(native, "coef_", None)
    scores = native.feature_importances_ if coefficients is None else coefficients[0]
    # Same fixed test cohort; descriptive reporting only, never a selection input.
    rng = np.random.default_rng(SEED)
    baseline = average_precision_score(y, model.predict_proba(X)[:, 1])
    drops = {}
    for column in X:
        shuffled = X.copy()
        values = X[column].to_numpy()
        drops[column] = []
        for _ in range(5):
            shuffled[column] = rng.permutation(values)
            drops[column].append(baseline - average_precision_score(y, model.predict_proba(shuffled)[:, 1]))
    return {
        "native_method": "standardized signed coefficients" if coefficients is not None else "impurity importance",
        "native": dict(zip(model.features, map(float, scores))),
        "permutation_pr_auc": {k: float(np.mean(v)) for k, v in drops.items()},
        "permutation_std": {k: float(np.std(v)) for k, v in drops.items()},
    }
