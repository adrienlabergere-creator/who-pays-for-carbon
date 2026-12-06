"""Firm-level pass-through: inverse-variance average of firm estimates, leave-one-out, run-time overrides."""

import numpy as np
import pandas as pd

from src import config as C
from src import exposure, robustness


def test_firm_level_estimates_reproduce_sector_pooling():
    betas = pd.DataFrame(
        {"company": ["a", "b"], "sector": ["x", "x"], "carbon_beta": [0.0, 0.1], "carbon_beta_se": [0.05, 0.05]}
    )
    s1 = pd.DataFrame(
        {
            "scenario": "Market",
            "company": ["a", "b"],
            "pv_paid_meur_p50": [1.0, 1.0],
            "pv_opp_meur_p50": [1.0, 1.0],
            "mcap_meur": [2.0, 2.0],
        }
    )
    f = robustness.firm_pass_through(betas, s1)
    assert np.allclose(f["pi"], [1.0, 1.2])  # (c + 0.5) / 0.5
    est = robustness.sector_estimates(f).iloc[0]
    assert abs(est["pi"] - 1.1) < 1e-9 and est["firms"] == 2


def test_leave_one_out_drops_the_named_firm():
    f = pd.DataFrame(
        {
            "company": ["a", "b", "c"],
            "sector": "x",
            "pi": [1.0, 2.0, 3.0],
            "pi_se": [1, 1, 1.0],
            "precision": [1, 1, 1.0],
            "weight_in_sector": [1 / 3] * 3,
        }
    )
    loo = robustness.leave_one_out(f).set_index("dropped")
    assert abs(loo.loc["a", "pi"] - 2.5) < 1e-9 and abs(loo.loc["c", "pi"] - 1.5) < 1e-9


def test_pass_through_override_does_not_touch_the_configuration():
    row = pd.Series({"company": "TestCement", "sector": "cement"})
    before = dict(C.PASS_THROUGH)
    assert exposure.pass_through_range(row, {"cement": (0.7, 0.8)}) == (0.7, 0.8)
    assert exposure.pass_through_range(row) == C.PASS_THROUGH["cement"]
    assert before == C.PASS_THROUGH
