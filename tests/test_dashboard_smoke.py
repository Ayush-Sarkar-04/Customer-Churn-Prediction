from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_navigation_and_extracted_pages():
    path = Path(__file__).resolve().parents[1] / "app" / "app.py"
    app = AppTest.from_file(str(path), default_timeout=60).run()
    assert not app.exception
    for key in ("sidebar_campaign_performance", "sidebar_campaign_affinity",
                "sidebar_economic_intelligence", "sidebar_retention"):
        app.button(key=key).click().run()
        assert not app.exception
