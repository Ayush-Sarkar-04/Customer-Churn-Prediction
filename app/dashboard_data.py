"""Shared customer dataset preparation."""
from src.data.dates import parse_project_dates


def prepare_customer_search_data(customer_analytics, customers=None):
    """
    Keep only the latest observation for each customer and, when
    available, attach raw customer profile fields used by Customer Search.
    """

    result = customer_analytics.copy()

    if customers is not None and "customer_id" in customers.columns and "customer_id" in result.columns:
        profile_columns = [
            column
            for column in ["gender", "age", "city", "registration_date"]
            if column in customers.columns
        ]
        if profile_columns:
            profile = customers[["customer_id"] + profile_columns].copy()
            profile["customer_id"] = profile["customer_id"].astype(str).str.strip()
            result["customer_id"] = result["customer_id"].astype(str).str.strip()
            result = result.drop(
                columns=[column for column in profile_columns if column in result.columns],
                errors="ignore",
            ).merge(profile, on="customer_id", how="left")


    # Demo analytics use observation_date. Custom prediction analytics
    # use the prediction observation date if needed.
    if "observation_date" not in result.columns:
        if "prediction_observation_date" in result.columns:
            result["observation_date"] = result[
                "prediction_observation_date"
            ]
        else:
            raise ValueError(
                "Customer analytics must contain observation_date"
            )

    result["observation_date"] = parse_project_dates(result["observation_date"])

    if result["observation_date"].isna().all():
        raise ValueError(
            "No valid observation dates found"
        )

    latest_date = result["observation_date"].max()

    result = result[
        result["observation_date"] == latest_date
    ].copy()

    result = (
        result
        .drop_duplicates(
            subset=["customer_id"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    return result
