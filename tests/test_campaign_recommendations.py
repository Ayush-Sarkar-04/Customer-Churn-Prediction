import pandas as pd
import pytest

from src.analytics.campaign_recommendations import recommend_campaigns


DATE = "2026-06-30"


def cohort():
    return pd.DataFrame({
        "customer_id": ["A", "B", "C", "A"],
        "observation_date": [DATE, DATE, DATE, "2026-03-31"],
        "customer_segment": ["At Risk", "At Risk", None, "Champions"],
    })


def campaigns(specs):
    """Generate one row per exposure; each spec is category, customer, flags."""
    return pd.DataFrame([
        dict(campaign_id=f"ID{i}", customer_id=customer, campaign_type=category,
             campaign_date="2026-05-31", delivered=1, clicked=click,
             redeemed=redeem, purchase_30d=purchase)
        for i, (category, customer, purchase, redeem, click) in enumerate(specs)
    ])


def run(data, **kwargs):
    options = dict(outcomes_as_of=DATE, min_deliveries=1)
    options.update(kwargs)
    return recommend_campaigns(cohort(), data, **options)


def test_three_objectives_and_top_three():
    data = campaigns([
        ("Discount", "A", 1, 0, 1), ("Discount", "B", 1, 1, 1),
        ("Loyalty", "A", 1, 1, 0), ("Loyalty", "B", 1, 1, 0),
        ("Birthday", "A", 0, 1, 1), ("Birthday", "B", 0, 0, 1),
        ("Other", "A", 0, 0, 0),
    ])
    for objective, expected in (
        ("purchase", ["Loyalty", "Discount", "Birthday"]),
        ("redemption", ["Loyalty", "Discount", "Birthday"]),
        ("engagement", ["Discount", "Birthday", "Loyalty"]),
    ):
        selected = run(data, objective=objective)["recommendations"]
        assert selected.campaign_type.tolist() == expected
        assert selected["rank"].tolist() == [1, 2, 3]
        assert selected.iloc[0].explanation.startswith("Rank 1")


def test_sample_size_then_alphabetical_and_repeated_customers():
    data = campaigns([("Z", "A", 1, 1, 1), ("Z", "A", 1, 1, 1),
                      ("B", "A", 1, 1, 1), ("B", "B", 1, 1, 1),
                      ("A", "A", 1, 1, 1)])
    result = run(data, min_deliveries=2)
    assert result["recommendations"].campaign_type.tolist() == ["B", "Z"]
    row = result["recommendations"].iloc[1]
    assert row.deliveries == 2 and row.unique_customers == 1


def test_missing_partial_primary_and_secondary():
    data = campaigns([("A", "A", 1, None, 1), ("A", "B", 1, 1, 1),
                      ("B", "A", 1, 0, None), ("B", "B", None, 0, 1),
                      ("C", "A", 1, 0, None)])
    result = run(data)
    assert result["recommendations"].campaign_type.tolist() == ["C", "A"]
    table = result["completed"].set_index("campaign_type")
    assert pd.isna(table.loc["A", "redemption_rate"])
    assert table.loc["A", "redemption_known_outcomes"] == 1
    assert pd.isna(table.loc["B", "purchase_rate"])
    assert not table.loc["B", "eligible"]
    assert pd.isna(table.loc["C", "click_rate"])


def test_unknown_segment_no_fallback_and_zero_eligible():
    data = campaigns([("A", "A", 1, 1, 1), ("A", "A", 1, 1, 1),
                      ("B", "C", 1, 1, 1), ("X", "outside", 1, 1, 1)])
    result = run(data, min_deliveries=2)
    assert result["recommendations"].customer_segment.tolist() == ["At Risk"]
    statuses = result["segments"].set_index("customer_segment")
    assert statuses.loc["Unknown", "status"] == "Insufficient historical data"
    result = run(data)
    assert result["recommendations"].query("customer_segment == 'Unknown'").campaign_type.tolist() == ["B"]
    assert "X" not in result["completed"].campaign_type.tolist()


def test_windows_lookback_maturity_and_preliminary_only_asof():
    data = campaigns([("Boundary", "A", 1, 1, 1), ("Immature", "A", 1, 1, 1),
                      ("Old", "A", 1, 1, 1), ("Lookback", "A", 1, 1, 1)])
    data["campaign_date"] = ["2026-05-31", "2026-06-01", "2026-03-31", "2026-04-01"]
    data["purchase_7d"] = [0, 1, 1, 1]
    data["purchase_to_date"] = [1, 0, 1, 1]
    result = run(data)
    assert set(result["completed"].campaign_type) == {"Boundary", "Lookback"}
    assert result["preliminary"].campaign_type.tolist() == ["Immature"]
    assert result["preliminary"].iloc[0].purchase_rate == 0
    shorter = run(data, purchase_window=7)
    assert shorter["recommendations"].iloc[0].campaign_type == "Immature"
    history = run(data, outcomes_as_of="2026-07-31", delivery_at_campaign_date=True)
    assert pd.isna(history["preliminary"].iloc[0].purchase_rate)


def test_historical_dated_and_undated_metrics():
    data = campaigns([("A", "A", 1, 1, 1), ("A", "B", 0, 1, 1)])
    data["delivery_date"] = ["2026-05-31", "2026-05-31"]
    data["redemption_date"] = ["2026-06-15", "2026-07-01"]
    data["click_date"] = ["2026-07-01", "2026-06-02"]
    result = run(data, outcomes_as_of="2026-07-31")
    row = result["completed"].iloc[0]
    assert row.purchase_rate == row.redemption_rate == row.click_rate == .5
    undated = run(data.drop(columns=["click_date", "redemption_date", "delivery_date"]),
                  outcomes_as_of="2026-07-31", delivery_at_campaign_date=True)
    row = undated["completed"].iloc[0]
    assert row.purchase_rate == .5
    assert pd.isna(row.redemption_rate) and pd.isna(row.click_rate)
    no_delivery_evidence = run(data.drop(columns="delivery_date"), outcomes_as_of="2026-07-31")
    assert no_delivery_evidence["recommendations"].empty
    assert no_delivery_evidence["completed"].iloc[0].unknown_delivery_records == 2


def test_historical_future_campaigns_do_not_enter_cohort():
    data = campaigns([("A", "A", 1, 1, 1), ("Future", "A", 1, 1, 1)])
    data["campaign_date"] = ["2026-03-01", "2026-05-01"]
    result = run(data, observation_date="2026-03-31", delivery_at_campaign_date=True)
    assert result["recommendations"].customer_segment.tolist() == ["Champions"]
    assert result["recommendations"].campaign_type.tolist() == ["A"]
    with pytest.raises(ValueError, match="No customer observations"):
        run(data, observation_date="2026-03-30")


def test_explicit_link_not_division_of_aggregates():
    data = campaigns([("A", "A", 1, 1, 1), ("A", "B", 1, 1, 0)])
    row = run(data)["completed"].iloc[0]
    assert row.purchase_rate == 1 and row.click_rate == .5
    assert pd.isna(row.purchase_after_click_rate)
    assert pd.isna(row.redemption_after_click_rate)
    data["purchase_after_click_30d"] = [1, 0]
    data["redeemed_after_click"] = [0, 0]
    row = run(data)["completed"].iloc[0]
    assert row.purchase_after_click_rate == 1
    assert row.redemption_after_click_rate == 0


def test_undelivered_purchases_are_not_campaign_responses():
    data = campaigns([("A", "A", 1, 0, 0), ("A", "B", 0, 0, 0)])
    data.loc[0, "delivered"] = 0
    row = run(data)["completed"].iloc[0]
    assert row.deliveries == 1 and row.purchase_rate == 0


@pytest.mark.parametrize("column,value", [("clicked", -1), ("redeemed", 2),
                                          ("purchase_30d", "bad"), ("delivered", .5)])
def test_invalid_flags(column, value):
    data = campaigns([("A", "A", 1, 1, 1)])
    data[column] = value
    with pytest.raises(ValueError, match="only 0, 1"):
        run(data)


def test_invalid_relationships_duplicates_and_cutoff():
    data = campaigns([("A", "A", 1, 1, 1)])
    with pytest.raises(ValueError, match="cannot exceed delivered"):
        run(data.assign(delivered=0))
    with pytest.raises(ValueError, match="unique"):
        run(pd.concat([data, data]))
    with pytest.raises(ValueError, match="must cover"):
        run(data, outcomes_as_of="2026-06-29")
    with pytest.raises(ValueError, match="not after"):
        run(data.assign(campaign_date="2026-07-01"))
    with pytest.raises(ValueError, match="cumulative"):
        run(data.assign(purchase_7d=1, purchase_30d=0))
    with pytest.raises(ValueError, match="inconsistent"):
        run(data.assign(click_date="2026-05-30"))


@pytest.mark.parametrize("kwargs", [{"objective": "value"}, {"min_deliveries": 0},
                                    {"min_deliveries": True}, {"lookback_days": 60},
                                    {"purchase_window": 15}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        run(campaigns([("A", "A", 1, 1, 1)]), **kwargs)


def test_uploaded_missing_purchase_and_no_mutation():
    data = campaigns([("A", "A", 1, 1, 1)]).drop(columns="purchase_30d")
    before = data.copy(deep=True)
    assert run(data)["recommendations"].empty
    assert run(data, objective="engagement")["recommendations"].campaign_type.tolist() == ["A"]
    pd.testing.assert_frame_equal(data, before)


def test_empty_campaigns_have_segment_statuses():
    data = campaigns([("A", "A", 1, 1, 1)]).iloc[:0]
    result = run(data)
    assert result["recommendations"].empty
    assert result["completed"].empty
    assert result["preliminary"].empty
    assert result["segments"].status.eq("Insufficient historical data").all()


def test_demo_model_and_outcomes():
    from pathlib import Path
    from src.analytics.customer import build_customer_analytics
    from src.ml.prepare_dataset import load_ml_dataset

    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / "data/analytics/campaign_outcomes.csv")
    analytics = build_customer_analytics(load_ml_dataset(root / "data/training/customer_features_asof.csv"),
                                         model_path=root / "models/random_forest.joblib")
    result = recommend_campaigns(analytics, data, outcomes_as_of="2026-08-31",
                                 delivery_at_campaign_date=True)
    assert result["observation_date"] == DATE
    assert not result["recommendations"].empty
    assert result["recommendations"].deliveries.ge(30).all()
    assert result["recommendations"].groupby("customer_segment").size().le(3).all()
    assert result["recommendations"].click_rate.isna().all()
    assert result["recommendations"].redemption_rate.notna().all()


def test_real_custom_pipeline_uses_supplied_outcomes_only():
    from pathlib import Path
    from src.data.custom_pipeline import build_custom_customer_analytics

    root = Path(__file__).resolve().parents[1]
    frames = {key: pd.read_csv(root / "data/training" / f"{key}.csv")
              for key in ("customers", "transactions", "campaigns")}
    analytics = build_custom_customer_analytics(
        frames, model_path=root / "models/random_forest.joblib")
    cutoff = pd.to_datetime(analytics["observation_date"]).max().date().isoformat()
    # In this test the full demo campaign export stands in for a verified
    # custom snapshot on the chosen coverage date.
    purchase = recommend_campaigns(analytics, frames["campaigns"], outcomes_as_of=cutoff)
    assert purchase["recommendations"].empty
    for objective in ("engagement", "redemption"):
        result = recommend_campaigns(analytics, frames["campaigns"], outcomes_as_of=cutoff,
                                     objective=objective)
        assert not result["recommendations"].empty
        assert result["recommendations"]["purchase_rate"].isna().all()
        assert result["recommendations"]["deliveries"].ge(30).all()
