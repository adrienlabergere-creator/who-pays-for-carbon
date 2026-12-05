"""Invariants of the carbon-price and carbon-cost simulations, and reproducibility with a fixed seed."""

import numpy as np
import pandas as pd
import pytest

from src import carbon_price as cp
from src import config as C
from src import exposure
from tests.synthetic import calibration, company_row


def paths(scenario="Market", n=4000, seed=C.SEED, **kw):
    return cp.simulate_paths(scenario, n, np.random.default_rng(seed), calibration(), **kw)


def test_price_paths_shape_and_positivity():
    years, p = paths()
    assert list(years) == list(range(C.FIRST_YEAR, C.LAST_YEAR + 1))
    assert p.shape == (4000, len(years)) and np.all(p > 0)


def test_price_median_follows_the_scenario_centre():
    years, p = paths(n=20000)
    centre = cp.futures_curve(years)
    assert np.allclose(np.median(p, axis=0), centre, rtol=0.03)
    _, p150 = paths("High (150 EUR/t in 2030)", n=20000)
    k = list(years).index(C.KEY_YEAR)
    assert np.median(p150[:, k]) == pytest.approx(C.PRICE_SCENARIOS["High (150 EUR/t in 2030)"], rel=0.03)


def test_price_spread_widens_with_horizon():
    _, p = paths()
    spread = np.log(p).std(axis=0)
    assert np.all(np.diff(spread) > 0)


def test_same_seed_same_paths_other_seed_other_paths():
    assert np.array_equal(paths()[1], paths()[1])
    assert not np.array_equal(paths()[1], paths(seed=C.SEED + 1)[1])
    assert np.array_equal(paths(shocks="student")[1], paths(shocks="student")[1])


def test_unknown_shock_distribution_is_refused():
    with pytest.raises(ValueError):
        paths(shocks="cauchy")


@pytest.mark.parametrize(
    "row",
    [
        company_row(),
        company_row(company="TestCement2", free_alloc_ratio_2025=0.8, uk_e2025_t=1e6, uk_free_alloc_ratio_2025=0.5),
        company_row(company="Ryanair", sector="aviation", uk_e2025_t=2e6),
        company_row(company="Maersk", sector="shipping"),
    ],
)
def test_cost_invariants(row):
    years, p = paths(n=2000)
    net, gross, pv, pv_gross, pv_allow, pv_other, pv_paid, pv_opp = exposure.simulate_ets_firm(
        row, years, p, np.random.default_rng(1)
    )
    assert net.shape == gross.shape == p.shape
    assert np.all(gross >= 0)
    assert np.all(net <= gross + 1e-6)  # pass-through can only lower the bill
    assert np.allclose(pv, pv_allow + pv_other)  # net = allowance part + other regulation part
    assert np.all(pv_paid <= pv_opp + 1e-6)  # allowances bought <= allowances used
    if row["sector"] == "shipping":
        assert np.allclose(pv_paid, pv_opp)  # no free allocation in shipping


def test_run_is_reproducible_and_monotonic_in_price():
    comps = pd.DataFrame([company_row(), company_row(company="Maersk", sector="shipping")])
    a, draws_a, _ = exposure.run(comps, n=1500, cal=calibration())
    b, draws_b, _ = exposure.run(comps, n=1500, cal=calibration())
    pd.testing.assert_frame_equal(a, b)
    assert np.array_equal(draws_a["Maersk"]["cvar"], draws_b["Maersk"]["cvar"])
    cem = a[a["company"] == "TestCement"].set_index("scenario")["cvar_p50"]
    # no free allocation and pass-through < 1: the cement bill rises with the carbon price
    assert cem["Low (50 EUR/t in 2030)"] < cem["Central (100 EUR/t in 2030)"] < cem["High (150 EUR/t in 2030)"]
    assert (a["cvar_p5"] <= a["cvar_p50"]).all() and (a["cvar_p50"] <= a["cvar_p95"]).all()


def test_explicit_options_do_not_touch_the_configuration():
    comps = pd.DataFrame([company_row(tpi_decline=0.05)])
    exposure.run(comps, scenarios=["Market"], n=300, cal=calibration(), price_shocks="student", tpi_decline=True)
    assert C.PRICE_SHOCKS == "normal" and C.TPI_DECLINE is False


def test_tpi_decline_changes_only_when_asked():
    comps = pd.DataFrame([company_row(tpi_decline=0.10)])
    base, _, _ = exposure.run(comps, scenarios=["Market"], n=500, cal=calibration())
    tpi, _, _ = exposure.run(comps, scenarios=["Market"], n=500, cal=calibration(), tpi_decline=True)
    assert tpi["cvar_p50"].iat[0] < base["cvar_p50"].iat[0]  # a 10%/yr decline beats the sector distribution
