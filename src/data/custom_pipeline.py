import pandas as pd

from src.analytics.retention import calculate_retention_priority
from src.analytics.segmentation import assign_customer_segments
from src.features.feature_engineering import build_customer_features
from src.data.dates import parse_project_dates
from src.ml.predict import MODEL_PATH, predict_customers




def _get_observation_date(transactions, campaigns):
    """Return the latest date available in the uploaded data."""

    dates = []

    if "transaction_date" in transactions.columns:
        transaction_dates = parse_project_dates(transactions["transaction_date"])

        if transaction_dates.notna().any():
            dates.append(transaction_dates.max())

    if "campaign_date" in campaigns.columns:
        campaign_dates = parse_project_dates(campaigns["campaign_date"])

        if campaign_dates.notna().any():
            dates.append(campaign_dates.max())

    if not dates:
        raise ValueError(
            "Unable to determine observation date from uploaded data."
        )

    return max(dates)


def _prepare_custom_features(
    customers,
    transactions,
    campaigns,
):
    """Build customer-level features using the existing feature pipeline."""

    observation_date = _get_observation_date(
        transactions,
        campaigns,
    )

    registration = parse_project_dates(customers["registration_date"])
    if registration.isna().any():
        raise ValueError("Invalid customer registration date.")
    customers = customers.loc[registration <= observation_date]
    features = build_customer_features(
        customers.copy(),
        transactions.copy(),
        campaigns.copy(),
        observation_date,
    )

    return features, observation_date


def _assign_segments(features):
    return assign_customer_segments(features)


def _unpack_custom_data(
    custom_data,
    transactions=None,
    campaigns=None,
):
    """
    Accept either:

    1. A dictionary containing:
       customers, transactions, campaigns

    2. Three separate DataFrames.
    """

    if isinstance(custom_data, dict):
        required_keys = {
            "customers",
            "transactions",
            "campaigns",
        }

        missing_keys = required_keys - set(custom_data.keys())

        if missing_keys:
            raise ValueError(
                "Custom data is missing required datasets: "
                + ", ".join(sorted(missing_keys))
            )

        customers = custom_data["customers"]
        transactions = custom_data["transactions"]
        campaigns = custom_data["campaigns"]

    else:
        customers = custom_data

        if transactions is None or campaigns is None:
            raise ValueError(
                "Provide either a custom data dictionary or "
                "customers, transactions and campaigns separately."
            )

    if not isinstance(customers, pd.DataFrame):
        raise TypeError(
            "customers must be a pandas DataFrame."
        )

    if not isinstance(transactions, pd.DataFrame):
        raise TypeError(
            "transactions must be a pandas DataFrame."
        )

    if not isinstance(campaigns, pd.DataFrame):
        raise TypeError(
            "campaigns must be a pandas DataFrame."
        )

    frames = [frame.copy() for frame in (customers, transactions, campaigns)]
    for frame in frames:
        frame["customer_id"] = frame["customer_id"].astype("string").str.strip()
    return tuple(frames)


def build_custom_customer_analytics(
    custom_data,
    transactions=None,
    campaigns=None,
    model_path=MODEL_PATH,
):
    """
    Run the complete custom-data analytics pipeline.

    Pipeline:

        Customers
             +
        Transactions
             +
        Campaigns
             ↓
        Feature Engineering
             ↓
        Selected Model Prediction
             ↓
        Churn Probability
             ↓
        Risk Level
             ↓
        Customer Segment
             ↓
        Retention Priority
             ↓
        Retention Analytics

    Custom data produces predicted churn. A true historical churn
    label requires a future 90-day outcome window and is therefore
    not created here.
    """

    # ---------------------------------------------------------
    # 1. Get uploaded datasets
    # ---------------------------------------------------------

    customers, transactions, campaigns = _unpack_custom_data(
        custom_data,
        transactions=transactions,
        campaigns=campaigns,
    )

    # ---------------------------------------------------------
    # 2. Build customer features
    # ---------------------------------------------------------

    features, observation_date = _prepare_custom_features(
        customers,
        transactions,
        campaigns,
    )

    predictions_df = features.reset_index(drop=True).copy()
    if predictions_df.empty:
        raise ValueError("No registered customers available at the observation date.")
    prediction = predict_customers(predictions_df, model_path=model_path)
    for column in ("churn_prediction", "churn_probability", "risk_level"):
        predictions_df[column] = prediction[column].to_numpy()
    predictions_df = calculate_retention_priority(_assign_segments(predictions_df))
    predictions_df["predicted_churn"] = predictions_df["churn_prediction"]
    predictions_df["data_mode"] = "Custom Data"
    predictions_df["prediction_observation_date"] = observation_date

    return predictions_df