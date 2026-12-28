from pathlib import Path

from streamlit.testing.v1 import AppTest


def check(app):
    app.run()
    assert not app.exception
    assert not app.error, [msg.value for msg in app.error]


def test_dashboard_navigation_and_extracted_pages():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app/app.py"), default_timeout=60
    )
    check(app)
    for i, count in enumerate([3, 3, 3, 4, 3, 6, 4]):
        app.button(key=f"nav{i}").click()
        check(app)
        for j in range(1, count):
            app.button(key=f"tab{i}_{j}").click()
            check(app)
            for button in app.button:
                if button.label in [
                    "Compare customers",
                    "Run simulation",
                    "Rank categories",
                ]:
                    button.click()
                    check(app)
                    assert not app.warning
                    break
            if (i, j) == (3, 3):
                assert "budget_result" in app.session_state
                assert "target_result" in app.session_state


def dashboard():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app/app.py"), default_timeout=60
    )
    check(app)
    return app


def test_planner_preserves_inputs_and_invalidates_stale_results():
    app = dashboard()
    app.button(key="nav3").click().run()
    app.button(key="tab3_2").click().run()
    app.number_input(key="plan_cost").set_value(125).run()
    next(b for b in app.button if b.label == "Run simulation").click()
    check(app)
    assert app.session_state["budget_result"][1]["cost_per_customer"] == 125
    app.button(key="tab3_3").click().run()
    app.button(key="tab3_2").click()
    check(app)
    assert app.number_input(key="plan_cost").value == 125
    app.number_input(key="plan_cost").set_value(150).run()
    assert "budget_result" not in app.session_state


def test_observation_date_model_and_threshold_sandbox():
    app = dashboard()
    app.selectbox(key="date_demo").select_index(1).run()
    app.selectbox(key="model").select("Logistic Regression")
    check(app)
    df = app.session_state["snapshot"]
    assert (
        str(df.observation_date.iloc[0].date()) == app.selectbox(key="date_demo").value
    )
    app.button(key="nav5").click().run()
    app.button(key="tab5_1").click().run()
    value = app.slider[0].value
    app.slider[0].set_value(0.75).run()
    next(b for b in app.button if b.label == "Reset to saved threshold").click()
    check(app)
    assert abs(app.slider[0].value - value) < 1e-6
    assert app.session_state["snapshot"].equals(df)


def test_custom_data_requires_coverage_and_does_not_reuse_demo():
    app = dashboard()
    app.selectbox(key="dataset").select("Custom")
    check(app)
    assert "snapshot" not in app.session_state
    assert len(app.get("file_uploader")) == 3
    app.selectbox(key="dataset").select("Demo").run()
    app.session_state["custom"] = app.session_state["active_frames"]
    app.selectbox(key="dataset").select("Custom").run()
    app.button(key="nav5").click()
    check(app)
    assert "coverage" in app.info[0].value
    app.button(key="nav4").click().run()
    app.button(key="tab4_2").click()
    check(app)
    assert "unconfirmed" in app.info[0].value


def test_customer_profile_and_csv_safety():
    import pandas as pd

    app = dashboard()
    app.button(key="nav1").click().run()
    app.button(key="tab1_2").click().run()
    app.selectbox(key="customersprofile").select_index(0)
    check(app)
    assert any(title.value == "Customer profile" for title in app.subheader)
    from ui import csv_bytes

    assert "'=1+1" in csv_bytes(pd.DataFrame({"id": ["=1+1"]})).decode("utf-8-sig")
