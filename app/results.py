"""Read the versioned results for the Streamlit app (no Streamlit import here, so tests can use it directly).

Only derived results are read: results/tables, data/mappings and the company table in data/processed. The raw
licensed files (Bloomberg, TPI) are never opened, so the app works on a clean clone and cannot expose them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
PAPER_PDF = ROOT / "paper" / "main.pdf"
DOCS_PDF = ROOT / "docs" / "paper.pdf"


@dataclass(frozen=True)
class TableSpec:
    path: Path
    columns: tuple[str, ...]  # columns the app uses
    finite: tuple[str, ...] = ()  # of which: must be finite numbers on every row
    ev_based: tuple[str, ...] = ()  # of which: left empty for firms excluded from the regression (distorted EV)


SPECS: dict[str, TableSpec] = {
    "stage1": TableSpec(
        TABLES / "stage1_exposure.csv",
        (
            "scenario",
            "company",
            "sector",
            "cost2030_meur_p50",
            "cost_ebitda_p5",
            "cost_ebitda_p50",
            "cost_ebitda_p95",
            "cvar_p5",
            "cvar_p50",
            "cvar_p95",
            "pv_net_meur_p50",
            "pv_paid_meur_p50",
            "pv_opp_meur_p50",
            "mcap_meur",
            "p_stranded_2035",
            "stranded_year_p50",
            "net_debt_ebitda_now",
            "net_debt_ebitda_2030_p50",
        ),
        ("cost_ebitda_p5", "cost_ebitda_p50", "cost_ebitda_p95", "cvar_p5", "cvar_p50", "cvar_p95", "p_stranded_2035"),
        ev_based=("cvar_p5", "cvar_p50", "cvar_p95"),
    ),
    "pass_through": TableSpec(
        TABLES / "implied_pass_through.csv",
        ("sector", "implied_pass_through", "se", "ci90_low", "ci90_high", "firms", "weeks"),
        ("implied_pass_through", "se", "ci90_low", "ci90_high"),
    ),
    "pricing_gap": TableSpec(
        TABLES / "pricing_gap.csv",
        (
            "company",
            "sector",
            "pass_through_assumed",
            "pass_through_implied",
            "opp_to_mcap",
            "pricing_gap",
            "pricing_gap_ci90_low",
            "pricing_gap_ci90_high",
        ),
        ("pass_through_assumed", "pricing_gap", "pricing_gap_ci90_low", "pricing_gap_ci90_high"),
    ),
    "carbon_betas": TableSpec(
        TABLES / "carbon_betas.csv",
        ("company", "sector", "weeks", "carbon_beta", "carbon_beta_se", "predicted_carbon_beta"),
        ("carbon_beta", "carbon_beta_se"),
    ),
    "kappa": TableSpec(
        TABLES / "carbon_beta_kappa.csv", ("sample", "term", "kappa", "se", "p_vs_0", "p_vs_1", "n"), ("kappa", "se")
    ),
    "mispricing": TableSpec(
        TABLES / "mispricing.csv", ("company", "sector", "ms_p50", "ms_p5", "ms_p95", "prob_overvalued", "signal")
    ),
    "coverage": TableSpec(TABLES / "coverage.csv", ("sector", "eu_total_t", "universe_t", "coverage"), ("coverage",)),
    "sensitivity": TableSpec(TABLES / "sensitivity.csv", ("run", "theta", "p_value")),
    "long_short": TableSpec(TABLES / "long_short_weekly.csv", ("date", "hml"), ("hml",)),
    "universe": TableSpec(ROOT / "data" / "mappings" / "universe.csv", ("company", "sector", "hq_country")),
    # Only registry-based columns are used from the company table (no market data is shown or exported).
    "companies": TableSpec(
        ROOT / "data" / "processed" / "companies.csv",
        (
            "company",
            "sector",
            "hq_country",
            "e2025_t",
            "free_alloc_ratio_2025",
            "uk_e2025_t",
            "n_accounts",
            "min_confidence",
        ),
        ("e2025_t",),
    ),
}
SUMMARY = TABLES / "summary.json"
SUMMARY_KEYS = ("n_regression", "theta", "theta_se_hc3", "kappa", "kappa_se", "long_short", "price_sigma")


class ResultError(RuntimeError):
    """A result file is missing or does not have the expected content."""


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def file_version(path: Path) -> tuple[int, int]:
    """(modification time, size): part of the cache key, so an edited file is read again."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return (0, -1)
    return (st.st_mtime_ns, st.st_size)


def read_table(name: str) -> pd.DataFrame:
    """Read and check one table. Raises ResultError with a readable message (never returns invented data)."""
    spec = SPECS[name]
    if not spec.path.exists():
        raise ResultError(f"missing file: {_rel(spec.path)}")
    try:
        df = pd.read_csv(spec.path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as err:
        raise ResultError(f"unreadable file: {_rel(spec.path)} ({err})") from err
    missing = [c for c in spec.columns if c not in df.columns]
    if missing:
        raise ResultError(f"{_rel(spec.path)}: missing columns {missing}")
    if df.empty:
        raise ResultError(f"{_rel(spec.path)}: no rows")
    for col in spec.finite:
        rows = df
        if col in spec.ev_based and "company" in df.columns:
            rows = df[~df["company"].isin(list(C.EXCLUDE_FROM_REGRESSION))]
        values = pd.to_numeric(rows[col], errors="coerce")
        bad = int((~np.isfinite(values)).sum())
        if bad:
            raise ResultError(f"{_rel(spec.path)}: {bad} missing or non-numeric value(s) in {col}")
    return df[list(spec.columns) + [c for c in df.columns if c not in spec.columns]]


def read_summary() -> dict:
    if not SUMMARY.exists():
        raise ResultError(f"missing file: {_rel(SUMMARY)}")
    try:
        data = json.loads(SUMMARY.read_text())
    except json.JSONDecodeError as err:
        raise ResultError(f"{_rel(SUMMARY)} is not valid JSON ({err})") from err
    missing = [k for k in SUMMARY_KEYS if k not in data]
    if missing:
        raise ResultError(f"{_rel(SUMMARY)}: missing keys {missing}")
    return data


def status() -> pd.DataFrame:
    """One row per result file used by the app, with its state (for the data page)."""
    rows = []
    for name, spec in list(SPECS.items()) + [("summary", TableSpec(SUMMARY, ()))]:
        try:
            read_summary() if name == "summary" else read_table(name)
            state = "ok"
        except ResultError as err:
            state = str(err)
        rows.append({"file": _rel(spec.path), "state": state})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- labels (derived from the data, not typed in)
SCENARIO_RE = re.compile(r"^(Low|Central|High) \((\d+(?:\.\d+)?) EUR/t in (\d{4})\)$")


def scenario_label(name: str) -> str:
    """Display label for a scenario name of stage1_exposure.csv; unknown names are shown unchanged."""
    if name == "Market":
        return "Futures curve (market)"
    m = SCENARIO_RE.match(name)
    if not m:
        return name
    level, price, year = m.groups()
    return f"{level}: {price} EUR/t in {year}"


def scenario_order(names) -> list[str]:
    """Market first, then the fixed-price scenarios by increasing 2030 price."""

    def key(n):
        m = SCENARIO_RE.match(n)
        return (0, 0.0) if n == "Market" else (1, float(m.group(2))) if m else (2, 0.0)

    return sorted(set(names), key=key)


def scenario_price(name: str) -> float | None:
    m = SCENARIO_RE.match(name)
    return float(m.group(2)) if m else None


def filter_exposure(stage1: pd.DataFrame, sectors=None, companies=None, scenario=None) -> pd.DataFrame:
    """Rows of stage1 for the chosen sectors, companies and scenario (None = no filter)."""
    m = pd.Series(True, index=stage1.index)
    if sectors:
        m &= stage1["sector"].isin(sectors)
    if companies:
        m &= stage1["company"].isin(companies)
    if scenario is not None:
        if scenario not in set(stage1["scenario"]):
            raise ResultError(f"scenario not computed: {scenario}")
        m &= stage1["scenario"] == scenario
    return stage1[m]
