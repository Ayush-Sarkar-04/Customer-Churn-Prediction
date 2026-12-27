"""Parse the two supported project date formats without guessing day and month."""
import pandas as pd


def parse_project_dates(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    values = series.astype("string").str.strip()
    parsed = pd.to_datetime(values, format="%d-%m-%Y", errors="coerce")
    missing = parsed.isna() & values.notna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            values.loc[missing], format="ISO8601", errors="coerce"
        )
    return parsed


def parse_project_date(value):
    return parse_project_dates(pd.Series([value])).iloc[0]
