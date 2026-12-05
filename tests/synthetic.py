"""Synthetic stand-ins for the licensed inputs, with the same layout as the real files.

The values are random: they let the tests run the pipeline without Bloomberg, never reproduce a result.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def company_row(**kw) -> pd.Series:
    """One company as data_processing.assemble() would produce it (only the fields Stage 1 reads)."""
    row = {
        "company": "TestCement",
        "sector": "cement",
        "e2025_t": 5e6,
        "free_alloc_ratio_2025": 0.0,
        "uk_e2025_t": np.nan,
        "uk_free_alloc_ratio_2025": np.nan,
        "ebitda_eur": 2e9,
        "value_base_eur": 2e10,
        "mcap_eur": 1.5e10,
        "net_debt_ebitda": 1.5,
        "tpi_decline": np.nan,
    }
    row.update(kw)
    return pd.Series(row)


def calibration(sigma: float = 0.35) -> dict:
    """A price calibration dict as carbon_price.calibrate() returns it (only what the simulations read)."""
    return {"sigma": sigma, "t_df": 4.0, "t_scale": sigma * 0.8}


def write_bloomberg(companies: pd.DataFrame, out: Path, seed: int = 0, start="2017-12-29", end="2026-12-04") -> Path:
    """A Bloomberg export (sheets snapshot, weekly, Brent TTF) built from the versioned company table."""
    rng = np.random.default_rng(seed)
    c = companies
    snap = pd.DataFrame(
        {
            "company": c["company"],
            "bbg_ticker": c["company"].str.upper() + " XX Equity",
            "BEST_EV_TO_BEST_EBITDA (1BF)": c["ev_ebitda_fwd"],
            "BEST_EBITDA (1BF)": c["ebitda_fwd_eur"] / 1e6,
            "BEST_SALES (1BF)": 1000.0,
            "BEST_SALES (2BF)": 1000.0 * (1 + c["growth_fwd"]),
            "CURR_ENTP_VAL": c["ev_bbg_eur"] / 1e6,
            "CUR_MKT_CAP": c["mcap_eur"],
            "NET_DEBT": c["net_debt_fwd_ebitda"] * c["ebitda_fwd_eur"] / 1e6,
            "TRAIL_12M_EBITDA": c["ebitda_ttm_eur"] / 1e6,
            "EQY_FUND_CRNCY": "EUR",
            "CRNCY": "EUR",
            "EQY_BETA": c["beta_bbg"],
        }
    )
    dates = pd.date_range(start, end, freq="W-FRI")
    n = len(dates)
    f_m, f_e, f_b, f_g = (rng.normal(0, s, n) for s in (0.02, 0.06, 0.05, 0.09))
    series = {"Stoxx Europe 600": f_m, "MSCI World": 0.8 * f_m + rng.normal(0, 0.01, n), "EUA futures continuous": f_e}
    for name in c["company"]:
        series[name] = rng.uniform(0.6, 1.4) * f_m + rng.normal(0, 0.03) * f_e + rng.normal(0, 0.035, n)
    serial = (dates - pd.Timestamp("1899-12-30")).days.astype(float)
    blocks = [
        pd.DataFrame({0: [name, "Date", *serial], 1: [None, "PX_LAST", *(100 * np.exp(np.cumsum(r)))]})
        for name, r in series.items()
    ]
    weekly = pd.concat(blocks, axis=1, ignore_index=True)
    energy = pd.DataFrame({0: dates, 1: 60 * np.exp(np.cumsum(f_b)), 2: None, 3: dates, 4: 30 * np.exp(np.cumsum(f_g))})
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out) as xw:
        snap.to_excel(xw, sheet_name="snapshot", index=False)
        weekly.to_excel(xw, sheet_name="weekly", index=False, header=False)
        energy.to_excel(xw, sheet_name="Brent TTF", index=False, header=False)
    return out
