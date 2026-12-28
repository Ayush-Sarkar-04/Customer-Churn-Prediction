"""Shared validated analytics snapshot for dashboard and planning consumers."""
import pandas as pd

from src.analytics.customer import build_customer_analytics
from src.analytics.economic_dashboard import build_economic_data
from src.analytics.targeting import compare_targeting, NoEligibleCustomers
from src.analytics.budget_simulator import simulate_retention_budget
from src.analytics.campaign_recommendations import recommend_campaigns
from src.data.custom_pipeline import build_custom_customer_analytics
from src.data.dates import parse_project_dates, parse_project_date
from src.data.validator import validate_uploaded_datasets
from src.ml.model_bundle import resolve_model_path


def build_analytics_snapshot(customers, transactions, campaigns, *, features=None,
                             observation_date=None, model_name=None, estimator=None):
    """Build and score a single saved observation; custom data supports latest only."""
    validation = validate_uploaded_datasets(customers, transactions, campaigns)
    if not validation["valid"]:
        raise ValueError(f"Invalid core data: {validation['errors']}")
    model_path = resolve_model_path(model_name)
    if features is None:
        scored = build_custom_customer_analytics(customers, transactions, campaigns,
                                                model_path=model_path)
    else:
        dates = parse_project_dates(features["observation_date"])
        chosen = dates.max() if observation_date is None else parse_project_date(observation_date)
        if pd.isna(chosen) or dates.isna().any() or not dates.eq(chosen).any():
            raise ValueError("No saved snapshot for the observation date.")
        selected = features.loc[dates.eq(chosen)]
        if selected.customer_id.duplicated().any():
            raise ValueError("Duplicate customer observations.")
        scored = build_customer_analytics(selected, model_path=model_path)
    dates = parse_project_dates(scored["observation_date"])
    if observation_date is not None and not dates.eq(parse_project_date(observation_date)).all():
        raise ValueError("No saved snapshot for the observation date.")
    return build_economic_data(scored, transactions, campaigns, estimator=estimator)


def plan_snapshot(snapshot, *, risk=None, exposure=None, scenarios=None,
                  cost_per_customer=None, thresholds=None, campaign_outcomes=None,
                  confirmed_campaign_coverage=None, delivery_at_campaign_date=False,
                  campaign_objective="purchase"):
    """Reuse exactly the same economic snapshot; missing optional history stays unavailable."""
    results = {}
    if risk is not None or exposure is not None:
        if risk is None or exposure is None:
            raise ValueError("Both targeting strategies are required.")
        try:
            results["targeting"] = {"status": "ok", "data": compare_targeting(snapshot, risk, exposure)}
        except NoEligibleCustomers as exc:
            results["targeting"] = {"status": "unavailable", "reason": str(exc)}
    if scenarios is not None:
        results["budget"] = {"status": "ok", "data": simulate_retention_budget(
            snapshot, scenarios, cost_per_customer, thresholds=thresholds)}
    if campaign_outcomes is None or confirmed_campaign_coverage is None:
        results["campaign"] = {"status": "unavailable",
                               "reason": "Campaign outcomes and confirmed coverage are required."}
    else:
        try:
            results["campaign"] = {"status": "ok", "data": recommend_campaigns(
                snapshot, campaign_outcomes, outcomes_as_of=confirmed_campaign_coverage,
                delivery_at_campaign_date=delivery_at_campaign_date, objective=campaign_objective)}
        except ValueError as exc:
            results["campaign"] = {"status": "invalid", "reason": str(exc)}
    return results
