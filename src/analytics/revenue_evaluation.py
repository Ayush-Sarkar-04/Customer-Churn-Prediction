"""Evaluate simple spend-rate estimates on chronological, mature observations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import MODEL_DIR
from src.analytics.future_value import estimate_future_customer_value, _prepare_transactions
from src.analytics.segmentation import assign_customer_segments

ESTIMATORS = ("adaptive", "90d", "180d", "365d", "weighted")


def selected_revenue_estimator():
    path = MODEL_DIR / "revenue_evaluation.json"
    return json.loads(path.read_text(encoding="utf-8"))["selected"] if path.exists() else "adaptive"


def evaluate_revenue_estimators(observations, transactions, coverage_end):
    tx = _prepare_transactions(transactions)
    cutoff = pd.Timestamp(coverage_end)
    if (tx.transaction_date > cutoff).any():
        raise ValueError("Transactions extend beyond declared coverage.")
    obs = observations.copy().reset_index(drop=True)
    obs["observation_date"] = pd.to_datetime(obs["observation_date"])
    obs = obs.loc[obs.observation_date + pd.Timedelta(days=90) <= cutoff].copy()
    test_date = obs.observation_date.max()
    validation = obs.observation_date + pd.Timedelta(days=90) <= test_date
    test = obs.observation_date.eq(test_date)
    if not validation.any() or not test.any():
        raise ValueError("Need separate mature validation and test periods.")
    obs["actual"] = 0.
    obs["customer_segment"] = ""
    for date, group in obs.groupby("observation_date"):
        future = tx.loc[(tx.transaction_date > date) & (tx.transaction_date <= date + pd.Timedelta(days=90))]
        obs.loc[group.index, "actual"] = group.customer_id.astype(str).map(
            future.groupby("customer_id").bill_amount.sum()).fillna(0)
        segments = assign_customer_segments(group[["customer_id", "recency", "frequency", "monetary"]])
        obs.loc[group.index, "customer_segment"] = segments["customer_segment"].to_numpy()
    base = estimate_future_customer_value(obs, tx)
    predictions = {
        "adaptive": base.future_value_estimate_90d,
        **{f"{n}d": base[f"revenue_rate_90d_{n}d"] for n in (90, 180, 365)},
        "weighted": (.5 * base.revenue_rate_90d_90d + .3 * base.revenue_rate_90d_180d
                     + .2 * base.revenue_rate_90d_365d),
    }
    known = base.transaction_count_365d.gt(0)

    def stats(pred, mask):
        errors = pred[mask] - base.loc[mask, "actual"]
        return {"rows": int(mask.sum()), "mae": float(errors.abs().mean()),
                "rmse": float(np.sqrt((errors ** 2).mean())), "bias": float(errors.mean())} if len(errors) else None

    validation_metrics = {name: stats(pred, validation & known) for name, pred in predictions.items()}
    rank = pd.DataFrame(validation_metrics).T
    rank["absolute_bias"] = rank.bias.abs()
    score = rank[["mae", "rmse", "absolute_bias"]].rank().mean(axis=1)
    selected = str(score.idxmin())
    return {"selected": selected, "coverage_end": str(cutoff.date()), "coverage_verified": False,
            "validation": validation_metrics, "test": {name: stats(pred, test & known) for name, pred in predictions.items()},
            "validation_rows_without_history": int((validation & ~known).sum()),
            "test_rows_without_history": int((test & ~known).sum()),
            "test_date": str(test_date.date()),
            "segment_validation": {name: {str(segment): stats(pred, validation & known & base.customer_segment.eq(segment))
                                    for segment in base.customer_segment.unique()} for name, pred in predictions.items()},
            "segment_test": {str(segment): stats(predictions[selected], test & known & base.customer_segment.eq(segment))
                             for segment in base.customer_segment.unique()},
            "limitations": "Observed spend extrapolation; exposure remains a ranking proxy, not expected causal value lost."}


if __name__ == "__main__":
    from config import TRAINING_DATA_DIR
    report = evaluate_revenue_estimators(pd.read_csv(TRAINING_DATA_DIR / "customer_features_asof.csv"),
                                         pd.read_csv(TRAINING_DATA_DIR / "transactions.csv"),
                                         "2026-08-27")
    (MODEL_DIR / "revenue_evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"selected": report["selected"], "validation": report["validation"]}, indent=2))
