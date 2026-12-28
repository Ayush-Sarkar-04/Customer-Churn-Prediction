from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


def test_targeting_finding_does_not_survive_filter_change():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.button(key="nav3").click().run()
    app.button(key="tab3_1").click().run()
    next(b for b in app.button if b.label == "Compare customers").click().run()
    assert "target_result" in app.session_state
    assert any("customers appear on both target lists" in item.value for item in app.get("html"))
    app.multiselect(key="plan_segments").set_value(["Champions"]).run()
    assert "target_result" not in app.session_state
    assert not any("customers appear on both target lists" in item.value for item in app.get("html"))
    assert not app.exception


def test_overview_explains_risk_and_exposure():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert any("How many customers need closer attention?" in item.value for item in app.header)
    assert any("Compare retention strategies" in item.label for item in app.button)
