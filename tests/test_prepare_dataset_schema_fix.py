import pandas as pd
import pytest

from src.ml.prepare_dataset import (
    DATASET_COLUMNS,
    FEATURE_COLUMNS,
    LEGACY_HEADER_WITH_MISSING_CAMPAIGNS_REDEEMED,
    load_ml_dataset,
    prepare_ml_dataset,
)


def test_load_known_missing_header_without_changing_source(tmp_path):
    path = tmp_path / "customer_features.csv"
    header = ",".join(LEGACY_HEADER_WITH_MISSING_CAMPAIGNS_REDEEMED)
    # 19 data fields, including campaigns_redeemed between clicked and
    # previous_redemptions. The file header intentionally has 18 labels.
    row = [
        "C1", "31-03-2024", "154", "49", "2", "1219.7", "609.85", "32",
        "0", "0", "0", "0", "0", "0", "0", "0", "0", "1", "0",
    ]
    original = (header + "\n" + ",".join(row) + "\n").encode()
    path.write_bytes(original)

    df = load_ml_dataset(path)

    assert list(df.columns) == DATASET_COLUMNS
    assert df.loc[0, "campaigns_redeemed"] == 0
    assert df.loc[0, "future_90d_purchases"] == 1
    assert df.loc[0, "churn"] == 0
    assert path.read_bytes() == original


def test_load_rejects_unexpected_header(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected ML dataset header"):
        load_ml_dataset(path)


def test_load_rejects_wrong_row_width(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(",".join(LEGACY_HEADER_WITH_MISSING_CAMPAIGNS_REDEEMED)
                    + "\nC1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fields; expected 19"):
        load_ml_dataset(path)


def test_prepare_selects_current_canonical_features_and_binary_target():
    row = {column: [1] for column in FEATURE_COLUMNS}
    row["churn"] = [1]
    X, y = prepare_ml_dataset(pd.DataFrame(row))
    assert X.shape == (1, len(FEATURE_COLUMNS))
    assert y.tolist() == [1]


def test_prepare_rejects_non_binary_target():
    row = {column: [1] for column in FEATURE_COLUMNS}
    row["churn"] = [2]
    with pytest.raises(ValueError, match="binary"):
        prepare_ml_dataset(pd.DataFrame(row))
