"""Segment-level recommendations from observed campaign outcomes.

One row per campaign/customer exposure. Rates are fractions, not causal effects.
The caller must identify the campaign extract's verified coverage date.
"""
from numbers import Integral

import pandas as pd

from src.analytics.targeting import _select_customer_snapshot
from src.data.dates import parse_project_date, parse_project_dates


ORDERS = {
    "purchase": ["purchase_rate", "redemption_rate", "click_rate"],
    "redemption": ["redemption_rate", "purchase_rate", "click_rate"],
    "engagement": ["click_rate", "purchase_rate", "redemption_rate"],
}
WINDOWS = (7, 14, 30)


def _date(value):
    date = parse_project_date(value)
    if pd.isna(date):
        raise ValueError("outcomes_as_of must be a valid coverage date.")
    return date.normalize()


def _binary(frame, column):
    if column not in frame:
        return pd.Series(float("nan"), index=frame.index)
    raw = frame[column]
    value = pd.to_numeric(raw, errors="coerce")
    if (raw.notna() & ~value.isin([0, 1])).any():
        raise ValueError(f"{column} must contain only 0, 1 or missing values.")
    return value.astype(float)


def _prepare(campaigns, cutoff):
    required = {"campaign_id", "customer_id", "campaign_type", "campaign_date", "delivered"}
    if not isinstance(campaigns, pd.DataFrame):
        raise TypeError("campaigns must be a pandas DataFrame.")
    missing = required - set(campaigns.columns)
    if missing:
        raise ValueError(f"Missing required campaign columns: {sorted(missing)}")
    df = campaigns.copy().reset_index(drop=True)
    for col in ("campaign_id", "customer_id", "campaign_type"):
        df[col] = df[col].astype("string").str.strip()
        if df[col].isna().any() or df[col].eq("").any():
            raise ValueError(f"{col} cannot be missing or blank.")
    if df["campaign_id"].duplicated().any():
        raise ValueError("campaign_id must be unique per campaign/customer exposure.")
    df["campaign_date"] = parse_project_dates(df["campaign_date"]).dt.normalize()
    if df["campaign_date"].isna().any() or (df["campaign_date"] > cutoff).any():
        raise ValueError("Campaign dates must be valid and not after outcomes_as_of.")
    flags = ["sent", "delivered", "clicked", "redeemed", "purchase_to_date", "redeemed_after_click"]
    flags += [f"{prefix}_{w}d" for prefix in ("purchase", "purchase_after_click") for w in WINDOWS]
    for column in flags:
        df[column] = _binary(df, column)
    for response, limit in (("delivered", "sent"), ("clicked", "delivered"), ("redeemed", "delivered"),
                            ("redeemed_after_click", "clicked"), ("redeemed_after_click", "redeemed")):
        if (df[response] > df[limit]).any():
            raise ValueError(f"{response} cannot exceed {limit}.")
    for window in WINDOWS:
        link = df[f"purchase_after_click_{window}d"]
        if ((link > df["clicked"]) | (link > df[f"purchase_{window}d"])).any():
            raise ValueError("Linked purchases cannot exceed clicks or purchases.")
    for prefix in ("purchase", "purchase_after_click"):
        for short, long in ((7, 14), (7, 30), (14, 30)):
            if (df[f"{prefix}_{short}d"] > df[f"{prefix}_{long}d"]).any():
                raise ValueError(f"{prefix} windows must be cumulative.")
    for metric, column in (("delivered", "delivery_date"), ("clicked", "click_date"),
                           ("redeemed", "redemption_date")):
        if column not in df:
            continue
        raw = df[column]
        dates = parse_project_dates(raw).dt.normalize()
        invalid = raw.notna() & (dates.isna() | (dates < df["campaign_date"])
                                | (dates > cutoff) | df[metric].ne(1))
        if invalid.any():
            raise ValueError(f"Invalid or inconsistent {column}.")
        df[column] = dates
    return df


def _as_of_flag(df, metric, date_column, chosen, snapshot):
    value = df[metric]
    if snapshot:
        return value.copy()
    if date_column not in df:
        return value * float("nan")
    dates = df[date_column]
    # A known non-event in a complete later extract was also a non-event
    # on the earlier date. Undated positive flags cannot be placed in time.
    result = value.where(value.eq(0))
    known = value.eq(1) & dates.notna()
    result.loc[known] = dates.loc[known].le(chosen).astype(float)
    return result


def _rate(values):
    return float(values.mean()) if len(values) and values.notna().all() else None


def _summarize(frame, purchase_col):
    rows = []
    for (segment, category), group in frame.groupby(["customer_segment", "campaign_type"], sort=True):
        delivered = group[group["delivered"].eq(1)]
        clicked = delivered[delivered["clicked"].eq(1)]
        unknown_delivery = int(group["delivered"].isna().sum())
        row = {
            "customer_segment": segment,
            "campaign_type": category,
            "campaign_records": len(group),
            "deliveries": len(delivered),
            "unique_customers": delivered["customer_id"].nunique(),
            "unknown_delivery_records": unknown_delivery,
        }
        for name, metric in (("purchase", purchase_col), ("redemption", "redeemed"), ("click", "clicked")):
            row[f"{name}_known_outcomes"] = int(delivered[metric].notna().sum())
            row[f"{name}_rate"] = None if unknown_delivery else _rate(delivered[metric])
        # An aggregate click rate cannot identify who subsequently purchased.
        # Only explicit, linked per-delivery indicators can supply this rate.
        for name, metric, response in (
            ("purchase_after_click_rate", "linked_purchase", "purchase_rate"),
            ("redemption_after_click_rate", "linked_redemption", "redemption_rate"),
        ):
            row[name] = (_rate(clicked[metric]) if row["click_rate"] is not None
                         and row[response] is not None else None)
        rows.append(row)
    columns = ["customer_segment", "campaign_type", "campaign_records", "deliveries",
               "unique_customers", "unknown_delivery_records", "purchase_known_outcomes",
               "purchase_rate", "redemption_known_outcomes", "redemption_rate",
               "click_known_outcomes", "click_rate", "purchase_after_click_rate",
               "redemption_after_click_rate"]
    result = pd.DataFrame(rows, columns=columns)
    response_rates = ["purchase_rate", "redemption_rate", "click_rate"]
    result["unavailable_metrics"] = [", ".join(name for name, value in zip(response_rates, row)
                                                if pd.isna(value))
                                     for row in result[response_rates].itertuples(index=False, name=None)]
    return result


def recommend_campaigns(observations, campaigns, *, outcomes_as_of, objective="purchase",
                        min_deliveries=30, lookback_days=90, purchase_window=30,
                        observation_date=None, delivery_at_campaign_date=False):
    """Rank up to three campaigns per segment using completed follow-up windows.

    outcomes_as_of is a verified extract coverage date, not inferred from the
    last campaign date. For retrospective extracts, undated outcomes are
    unavailable except supplied, completed, bounded purchase windows. Setting
    delivery_at_campaign_date asserts a documented source convention.
    """
    if not isinstance(objective, str) or objective not in ORDERS:
        raise ValueError("objective must be purchase, redemption or engagement.")
    if not isinstance(min_deliveries, Integral) or isinstance(min_deliveries, bool) or min_deliveries < 1:
        raise ValueError("min_deliveries must be a positive integer.")
    if (not isinstance(lookback_days, Integral) or lookback_days not in (30, 90, 180, 365)
            or not isinstance(purchase_window, Integral) or purchase_window not in WINDOWS):
        raise ValueError("Use a 30/90/180/365-day lookback and 7/14/30-day purchase window.")
    if not isinstance(delivery_at_campaign_date, bool):
        raise ValueError("delivery_at_campaign_date must be boolean.")
    cohort, chosen = _select_customer_snapshot(observations, observation_date, None)
    chosen = chosen.normalize()
    cutoff = _date(outcomes_as_of)
    if cutoff < chosen:
        raise ValueError("Campaign extract must cover the selected observation date.")
    df = _prepare(campaigns, cutoff)
    df = df[df["campaign_date"].between(chosen - pd.Timedelta(days=int(lookback_days)), chosen)]
    df = df.merge(cohort[["customer_id", "customer_segment"]], on="customer_id", how="inner",
                  validate="many_to_one")
    snapshot = chosen == cutoff
    if delivery_at_campaign_date and "delivery_date" in df:
        if (df["delivery_date"].notna() & df["delivery_date"].ne(df["campaign_date"])).any():
            raise ValueError("delivery_date contradicts delivery_at_campaign_date.")
    df["delivered"] = _as_of_flag(df, "delivered", "delivery_date", chosen,
                                  snapshot or delivery_at_campaign_date)
    df["clicked"] = _as_of_flag(df, "clicked", "click_date", chosen, snapshot)
    df["redeemed"] = _as_of_flag(df, "redeemed", "redemption_date", chosen, snapshot)

    purchase_col = f"purchase_{purchase_window}d"
    mature = df["campaign_date"] + pd.Timedelta(days=int(purchase_window)) <= chosen
    df["linked_purchase"] = df[f"purchase_after_click_{purchase_window}d"]
    df["linked_redemption"] = df["redeemed_after_click"].where(df["redeemed"].eq(1))
    known_link = df["redeemed_after_click"].notna() & df["redeemed"].eq(0)
    df.loc[known_link, "linked_redemption"] = 0
    completed = _summarize(df.loc[mature], purchase_col)
    # Never display a completed-window flag from a future horizon as preliminary.
    # Only explicit as-of partial purchase outcomes are valid for immature rows.
    immature = df.loc[~mature].copy()
    if not snapshot:
        immature["purchase_to_date"] = float("nan")
    immature["linked_purchase"] = float("nan")
    preliminary = _summarize(immature, "purchase_to_date")

    order = ORDERS[objective]
    completed["eligible"] = (completed["deliveries"].ge(min_deliveries)
                             & completed["unknown_delivery_records"].eq(0)
                             & completed[order[0]].notna())
    completed["exclusion_reason"] = ""
    completed.loc[completed["deliveries"].lt(min_deliveries), "exclusion_reason"] = "Insufficient deliveries"
    completed.loc[completed[order[0]].isna(), "exclusion_reason"] = "Primary response rate unavailable"
    completed.loc[completed["unknown_delivery_records"].gt(0), "exclusion_reason"] = "Delivery status unavailable"
    recommendations = completed[completed["eligible"]].sort_values(
        ["customer_segment", *order, "deliveries", "campaign_type"],
        ascending=[True, False, False, False, False, True], na_position="last",
    ).groupby("customer_segment", sort=False).head(3).copy()
    recommendations["rank"] = recommendations.groupby("customer_segment").cumcount() + 1
    recommendations["explanation"] = [
        f"Rank {rank} by {objective}: {rate:.2%} across {count} deliveries "
        f"to {unique} unique customers. Unavailable metrics: {missing or 'none'}. "
        "Historical association only."
        for rank, rate, count, unique, missing in zip(
            recommendations["rank"], recommendations[order[0]], recommendations["deliveries"],
            recommendations["unique_customers"], recommendations["unavailable_metrics"])
    ]
    statuses = cohort.groupby("customer_segment").size().rename("customers").reset_index()
    counts = recommendations.groupby("customer_segment").size()
    statuses["recommendations"] = statuses["customer_segment"].map(counts).fillna(0).astype(int)
    statuses["status"] = statuses["recommendations"].map(
        lambda count: "ok" if count else "Insufficient historical data")
    return {
        "observation_date": chosen.date().isoformat(),
        "outcomes_as_of": cutoff.date().isoformat(),
        "objective": objective,
        "ranking_order": [*order, "deliveries", "campaign_type"],
        "lookback_days": int(lookback_days),
        "purchase_window": int(purchase_window),
        "min_deliveries": int(min_deliveries),
        "segments": statuses,
        "recommendations": recommendations.reset_index(drop=True),
        "completed": completed.reset_index(drop=True),
        "preliminary": preliminary.reset_index(drop=True),
        "limitations": [
            "Response rates are observational and do not establish campaign impact or eligibility.",
            "Repeated deliveries count separately; unique customers are reported for context.",
            "Undated historical response flags are unavailable; missing outcomes are not imputed.",
            "Delivery on campaign date is caller-attested." if delivery_at_campaign_date
            else "Historical delivery status requires dated evidence or an exact-date extract.",
        ],
    }
