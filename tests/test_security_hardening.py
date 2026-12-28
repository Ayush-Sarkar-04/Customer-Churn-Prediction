from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.data import upload


def test_upload_row_limit_stops_at_first_excess(monkeypatch):
    monkeypatch.setattr(upload, "MAX_ROWS", 2)
    frame, errors = upload._read_csv("customers", b"customer_id\nA\nB\nC\nD\n")
    assert frame is None
    assert "more than 2 rows" in errors[0]


def test_upload_accepts_exact_limit_and_preserves_ids(monkeypatch):
    monkeypatch.setattr(upload, "MAX_ROWS", 2)
    frame, errors = upload._read_csv("customers", b"customer_id\n0001\n0002\n")
    assert not errors
    assert frame.customer_id.tolist() == ["0001", "0002"]


def test_upload_rejects_excessive_columns_and_fields():
    frame, errors = upload._read_csv("customers", (",".join(f"c{i}" for i in range(65)) + "\n").encode())
    assert frame is None and "columns" in errors[0]
    frame, errors = upload._read_csv("customers", ("customer_id\n" + "x" * 65537 + "\n").encode())
    assert frame is None and "field" in errors[0]


def test_upload_error_does_not_echo_input():
    frame, errors = upload._read_csv("customers", b'customer_id\n"private-record')
    assert frame is None
    assert errors and "private-record" not in str(errors)


def test_clear_session_removes_uploaded_and_derived_data():
    path = Path(__file__).resolve().parents[1] / "app" / "app.py"
    app = AppTest.from_file(str(path), default_timeout=60).run()
    app.button(key="nav6").click().run()
    app.session_state["custom"] = [pd.DataFrame({"customer_id": ["PRIVATE-ID"]})]
    app.session_state["candidate"] = ["PRIVATE-CANDIDATE"]
    app.session_state["transaction_coverage"] = "2026-01-01"
    next(b for b in app.button if b.label == "Clear uploaded data from this session").click().run()
    assert not app.exception
    assert "custom" not in app.session_state
    assert "candidate" not in app.session_state
    assert "transaction_coverage" not in app.session_state
    assert app.selectbox(key="dataset").value == "Demo"
