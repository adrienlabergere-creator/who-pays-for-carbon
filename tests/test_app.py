"""The app loads the versioned results, refuses invalid ones, and its navigation, filters and PDF page work."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import results as R
from app.theme import SECTOR_COLORS, pct
from src.visualization import SECTOR_STYLE

APP = str(R.ROOT / "app" / "streamlit_app.py")


@pytest.mark.parametrize("name", list(R.SPECS))
def test_versioned_tables_load(name):
    df = R.read_table(name)
    assert not df.empty


def test_summary_loads():
    assert "theta" in R.read_summary()


def test_stage1_has_one_row_per_company_and_scenario():
    s = R.read_table("stage1")
    uni = R.read_table("universe")
    assert not s.duplicated(["scenario", "company"]).any()
    assert set(s["company"]) == set(uni["company"])
    assert len(s) == s["scenario"].nunique() * len(uni)


def test_missing_and_invalid_files_raise(tmp_path, monkeypatch):
    monkeypatch.setitem(R.SPECS, "coverage", R.TableSpec(tmp_path / "nope.csv", ("sector",)))
    with pytest.raises(R.ResultError, match="missing file"):
        R.read_table("coverage")
    f = tmp_path / "cov.csv"
    pd.DataFrame({"sector": ["cement"], "coverage": ["abc"], "eu_total_t": [1], "universe_t": [1]}).to_csv(f)
    monkeypatch.setitem(R.SPECS, "coverage", R.TableSpec(f, ("sector", "coverage"), ("coverage",)))
    with pytest.raises(R.ResultError, match="non-numeric"):
        R.read_table("coverage")
    pd.DataFrame({"sector": ["cement"]}).to_csv(f)
    with pytest.raises(R.ResultError, match="missing columns"):
        R.read_table("coverage")


def test_scenario_labels_and_order_come_from_the_names():
    names = ["High (150 EUR/t in 2030)", "Market", "Low (50 EUR/t in 2030)", "Central (100 EUR/t in 2030)"]
    assert R.scenario_order(names) == [
        "Market",
        "Low (50 EUR/t in 2030)",
        "Central (100 EUR/t in 2030)",
        "High (150 EUR/t in 2030)",
    ]
    assert R.scenario_label("High (150 EUR/t in 2030)") == "High: 150 EUR/t in 2030"
    assert R.scenario_label("Something else") == "Something else"


def test_filter_refuses_scenarios_that_were_not_computed():
    s = R.read_table("stage1")
    out = R.filter_exposure(s, ["cement"], None, "Market")
    assert set(out["sector"]) == {"cement"} and set(out["scenario"]) == {"Market"}
    with pytest.raises(R.ResultError):
        R.filter_exposure(s, None, None, "Central (120 EUR/t in 2030)")


def test_sector_colours_match_the_paper_figures():
    assert {s: c for s, (c, _) in SECTOR_STYLE.items()} == SECTOR_COLORS


def test_number_format():
    assert pct(0.1327) == "13.3%"
    assert pct(float("nan")) == "n/a"


def _run(step=None):
    at = AppTest.from_file(APP, default_timeout=60)
    if step:
        at.query_params["page"] = str(step)
    return at.run()


def test_app_navigation_through_all_pages():
    from app.steps import STEPS

    at = _run()
    assert not at.exception and at.title[0].value == "Who pays for carbon?"
    titles = [at.title[0].value]
    for _ in range(len(STEPS) - 1):
        at.button(key="next").click().run()
        assert not at.exception, at.exception
        assert not at.error, [e.value for e in at.error]
        titles.append(at.title[0].value)
    assert titles[-1] == "Read the paper"
    assert len(set(titles)) == len(STEPS)
    at.button(key="prev").click().run()
    assert at.title[0].value == titles[-2]


def test_app_filters_update_indicators():
    at = _run(4)
    assert at.title[0].value == "Exposure by company and scenario"
    at.multiselect(key="f_sectors").set_value(["cement"]).run()
    n_cement = len(R.read_table("universe").query("sector == 'cement'"))
    assert at.metric[0].value == str(n_cement)
    at.multiselect(key="f_companies").set_value(["Buzzi"]).run()
    assert at.metric[0].value == "1"
    scen = at.selectbox(key="f_scenario")
    assert set(scen.options) == {R.scenario_label(s) for s in R.read_table("stage1")["scenario"].unique()}
    scen.set_value("High (150 EUR/t in 2030)").run()
    buzzi = R.read_table("stage1").query("company == 'Buzzi' and scenario == 'High (150 EUR/t in 2030)'")
    assert at.metric[1].value == pct(float(buzzi["cvar_p50"].iat[0]))
    assert not at.exception


def test_excluded_firms_are_not_offered():
    at = _run(4)
    assert "Jet2" not in at.multiselect(key="f_companies").options


def test_app_report_page_offers_the_pdf():
    at = _run(7)
    assert not at.exception
    assert at.title[0].value == "Read the paper"
    assert len(at.get("download_button")) == 1


def test_interpretation_is_conditional():
    from app.steps import _reading

    pt = R.read_table("pass_through")
    summ = R.read_summary()
    assert _reading(pt, summ) is not None  # supported by the versioned results
    low = pt.assign(ci90_low=0.2)
    assert _reading(low, summ) is None  # no claim once a sector's implied pass-through is low
    assert _reading(pt, {**summ, "kappa_p_vs_1": 0.5}) is None
