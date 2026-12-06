"""Failed re-estimations are counted and an insufficient number of valid draws stops the run."""

import numpy as np
import pandas as pd
import pytest

from src import valuation


def sample_data(n_per_sector=8, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in ["aviation", "cement", "shipping"]:
        for i in range(n_per_sector):
            rows.append(
                {
                    "company": f"{s}{i}",
                    "sector": s,
                    "lev": rng.normal(1, 1),
                    "growth": rng.normal(0.05, 0.03),
                    "europe_hq": int(rng.random() < 0.7),
                    "z": np.log(1 - rng.uniform(0, 0.3)),
                }
            )
    d = pd.DataFrame(rows)
    d["y"] = 1.5 + 0.8 * d["z"] + 0.1 * d["lev"] + rng.normal(0, 0.1, len(d))
    return d


def test_bootstrap_reports_valid_draws_and_is_reproducible():
    diag = {}
    a = valuation.bootstrap_theta(sample_data(), n_boot=60, diagnostics=diag)
    b = valuation.bootstrap_theta(sample_data(), n_boot=60)
    assert len(a) == 60 and diag["valid"] == 60 and diag["requested"] == 60
    assert np.array_equal(a, b)


def test_failed_fits_are_counted_not_hidden(monkeypatch):
    calls = {"n": 0}
    real = valuation._theta

    def flaky(data):
        calls["n"] += 1
        if calls["n"] % 10 == 0:
            raise np.linalg.LinAlgError("singular")
        return real(data)

    monkeypatch.setattr(valuation, "_theta", flaky)
    diag = {}
    out = valuation.bootstrap_theta(sample_data(), n_boot=50, diagnostics=diag, min_share=0.8)
    assert len(out) == 45 and diag["valid"] == 45


def test_too_many_failures_stop_the_run(monkeypatch):
    def broken(data):
        raise ValueError("cannot fit")

    monkeypatch.setattr(valuation, "_theta", broken)
    with pytest.raises(valuation.InsufficientDrawsError, match="0/20"):
        valuation.bootstrap_theta(sample_data(), n_boot=20)


def test_unexpected_errors_are_not_swallowed(monkeypatch):
    def bug(data):
        raise KeyError("z")

    monkeypatch.setattr(valuation, "_theta", bug)
    with pytest.raises(KeyError):
        valuation.bootstrap_theta(sample_data(), n_boot=5)
