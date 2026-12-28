"""Verified cross-file joins and reproducible campaign outcome checks."""
import pandas as pd

from src.data.dates import parse_project_date, parse_project_dates


def reconcile_campaign_outcomes(outcomes, campaigns):
    """Recover redemption dates only when all shared exposure facts agree."""
    keys = ["campaign_id", "customer_id", "campaign_type", "campaign_date",
            "delivered", "clicked", "redeemed"]
    a, b = outcomes.copy(), campaigns.copy()
    for df in (a, b):
        for key in ("campaign_id", "customer_id", "campaign_type"):
            df[key] = df[key].astype("string").str.strip()
            if df[key].isna().any() or df[key].eq("").any():
                raise ValueError(f"Missing {key}.")
        df["campaign_date"] = parse_project_dates(df["campaign_date"])
        if df["campaign_date"].isna().any():
            raise ValueError("Invalid campaign date.")
    if a.campaign_id.duplicated().any() or b.campaign_id.duplicated().any():
        raise ValueError("Duplicate campaign IDs.")
    if set(a.campaign_id) != set(b.campaign_id):
        raise ValueError("Campaign identifiers differ between the two files.")
    raw = b["redemption_date"]
    b["redemption_date"] = parse_project_dates(raw)
    if (raw.notna() & raw.astype(str).str.strip().ne("") & b.redemption_date.isna()).any():
        raise ValueError("Invalid redemption date.")
    if ((b.redemption_date.notna() != b.redeemed.eq(1)) |
            (b.redemption_date < b.campaign_date)).any():
        raise ValueError("Redemption dates contradict recorded redemption flags.")
    joined = a.drop(columns="redemption_date", errors="ignore").merge(
        b[keys + ["redemption_date"]], on=keys, how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Shared campaign fields disagree.")
    return joined.drop(columns="_merge")


def verify_purchase_windows(outcomes, transactions, *, coverage_end):
    """Compare supplied flags to strictly subsequent transactions on mature windows.

    Coverage is supplied by the caller, never inferred from the last event.
    """
    cutoff = parse_project_date(coverage_end)
    if pd.isna(cutoff):
        raise ValueError("A valid declared transaction coverage date is required.")
    a = outcomes.copy()
    b = transactions[["customer_id", "transaction_date"]].copy()
    for df in (a, b):
        df["customer_id"] = df["customer_id"].astype("string").str.strip()
        if df.customer_id.isna().any() or df.customer_id.eq("").any():
            raise ValueError("Missing customer ID.")
    a["campaign_date"] = parse_project_dates(a["campaign_date"])
    b["transaction_date"] = parse_project_dates(b["transaction_date"])
    if a.campaign_date.isna().any() or b.transaction_date.isna().any() or (b.transaction_date > cutoff).any():
        raise ValueError("Invalid dates or transactions beyond declared coverage.")
    joined = pd.merge_asof(a.sort_values("campaign_date"), b.sort_values("transaction_date"),
                           by="customer_id", left_on="campaign_date", right_on="transaction_date",
                           direction="forward", allow_exact_matches=False)
    days = (joined.transaction_date - joined.campaign_date).dt.days
    report = {}
    for window in (7, 14, 30):
        mature = joined.campaign_date + pd.Timedelta(days=window) <= cutoff
        flag = joined[f"purchase_{window}d"]
        expected = days.le(window).astype(int)
        mismatches = mature & ~flag.eq(expected).fillna(False)
        report[str(window)] = {"checked": int(mature.sum()), "mismatches": int(mismatches.sum()),
                               "incomplete": int((~mature).sum())}
    return report
