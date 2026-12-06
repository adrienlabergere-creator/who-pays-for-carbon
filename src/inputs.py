"""Input checks run before any computation or any file is written.

`check_files` verifies that every required raw file exists and has the sheets and columns the pipeline reads;
optional inputs (TPI) only produce a note. `validate_companies` checks the assembled company table: unique
identifiers, every company matched in each source, and finite values wherever the model divides or takes logs.
Both return a `Report`; `Report.raise_if_errors` stops the run with every problem listed at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

SECTORS = set(C.EMISSION_DECLINE)
MARKET_SERIES = ["Stoxx Europe 600", "MSCI World", "EUA futures continuous"]
BLOOMBERG_SNAPSHOT_COLUMNS = [
    "company",
    "bbg_ticker",
    "BEST_EV_TO_BEST_EBITDA (1BF)",
    "BEST_EBITDA (1BF)",
    "BEST_SALES (2BF)",
    "BEST_SALES (1BF)",
    "CURR_ENTP_VAL",
    "CUR_MKT_CAP",
    "NET_DEBT",
    "TRAIL_12M_EBITDA",
    "EQY_FUND_CRNCY",
    "CRNCY",
    "EQY_BETA",
]
REGISTRY_COLUMNS = [
    "REGISTRY_CODE",
    "IDENTIFIER_IN_REG",
    "INSTALLATION_NAME",
    "INSTALLATION_IDENTIFIER",
    "MAIN_ACTIVITY_TYPE_CODE",
] + [f"{k}_{y}" for y in range(2021, 2026) for k in ("ALLOCATION", "VERIFIED_EMISSIONS")]


@dataclass
class Spec:
    """A tabular input: where it is, how pandas reads its header, and the columns the code uses."""

    label: str
    path: Path
    columns: list[str]
    reader: str = "excel"  # "excel", "csv" or "tsv"
    sheet: str | int = 0
    header: int = 0
    hint: str = ""


def required_specs(raw: Path | None = None, mappings: Path | None = None) -> list[Spec]:
    raw = C.RAW if raw is None else raw
    mappings = C.MAPPINGS if mappings is None else mappings
    icap = sorted(raw.glob("icap-graph-price-data-*.csv"))
    registry_hint = "Union Registry, climate.ec.europa.eu (see README, 'Input data')"
    return [
        Spec(
            "EU ETS verified emissions",
            raw / "verified_emissions_2025_en.xlsx",
            REGISTRY_COLUMNS,
            sheet="data",
            header=2,
            hint=registry_hint,
        ),
        Spec(
            "EU ETS verified emissions, Swiss aviation sheet",
            raw / "verified_emissions_2025_en.xlsx",
            [],
            sheet="CH adm. Aviation Operators",
            header=2,
            hint=registry_hint,
        ),
        Spec(
            "EU ETS compliance (phase 4 totals)",
            raw / "compliance_2025_code_en.xlsx",
            ["REGISTRY_CODE", "INSTALLATION_IDENTIFIER", "TOTAL_VERIFIED_EMISSIONS"],
            header=1,
            hint=registry_hint,
        ),
        Spec(
            "ICAP EUA prices",
            icap[-1] if icap else raw / "icap-graph-price-data-<dates>.csv",
            ["Date"],
            reader="csv",
            header=1,
            hint="ICAP Allowance Price Explorer",
        ),
        Spec(
            "UK ETS compliance",
            raw / "uk_ets_compliance_2026.xlsx",
            [
                "Recorded emissions 2024",
                "Recorded emissions 2025",
                "Installation name",
                "Account type",
                "NACE Description",
                "Account Holder Name",
            ],
            sheet="Data",
            hint="UK ETS Registry public reports",
        ),
        Spec(
            "UK ETS free allocation",
            raw / "uk_ets_oha_allocations_2025.xlsx",
            ["Installation Name", "Allocation Entitlement_2025"],
            hint="UK ETS Registry public reports",
        ),
        Spec(
            "Climate TRACE cement plants",
            raw / "climatetrace_cement_europe.tsv",
            ["name", "owners", "co2e_t"],
            reader="tsv",
        ),
        Spec(
            "Bloomberg snapshot",
            raw / C.BLOOMBERG_FILE,
            BLOOMBERG_SNAPSHOT_COLUMNS,
            sheet="snapshot",
            hint="licensed, not in the repository: refresh data/bloomberg_request.xlsx on a Bloomberg terminal, "
            "paste as values and save it under this name (see README)",
        ),
        Spec("Company universe", mappings / "universe.csv", ["company", "sector", "hq_country"], reader="csv"),
        Spec(
            "Operator to company mapping",
            mappings / "operator_to_company.csv",
            ["company", "sector", "pattern", "confidence", "activity"],
            reader="csv",
        ),
    ]


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def extend(self, other: Report) -> Report:
        self.errors += other.errors
        self.notes += other.notes
        return self

    def text(self) -> str:
        lines = [f"ERROR  {e}" for e in self.errors] + [f"note   {n}" for n in self.notes]
        return "\n".join(lines) if lines else "all checks passed"

    def raise_if_errors(self) -> None:
        if self.errors:
            raise InputError("Input check failed:\n" + "\n".join(f"  - {e}" for e in self.errors))


class InputError(RuntimeError):
    """Missing or invalid input data (the message lists every problem found)."""


def _read_header(spec: Spec, nrows: int = 0) -> pd.DataFrame:
    if spec.reader == "excel":
        return pd.read_excel(spec.path, sheet_name=spec.sheet, header=spec.header, nrows=nrows)
    return pd.read_csv(spec.path, header=spec.header, nrows=nrows, sep="\t" if spec.reader == "tsv" else ",")


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(C.ROOT))
    except ValueError:
        return str(path)


def check_spec(spec: Spec) -> list[str]:
    """Problems with one input file (empty list when it is fine)."""
    if not spec.path.exists():
        hint = f" ({spec.hint})" if spec.hint else ""
        return [f"{spec.label}: file not found, expected at {_rel(spec.path)}{hint}"]
    try:
        head = _read_header(spec)
    except ValueError as err:  # e.g. a missing worksheet
        return [f"{spec.label}: cannot read {_rel(spec.path)} (sheet {spec.sheet!r}): {err}"]
    missing = [c for c in spec.columns if c not in head.columns]
    if missing:
        return [f"{spec.label}: {_rel(spec.path)} lacks the column(s) {missing}"]
    return []


def check_weekly(path: Path, companies: list[str]) -> Report:
    """The Bloomberg 'weekly' sheet has one series per company plus the market indices and the EUA future."""
    rep = Report()
    try:
        names = pd.read_excel(path, sheet_name="weekly", header=None, nrows=1).iloc[0, ::2].dropna().astype(str)
    except ValueError as err:
        rep.errors.append(f"Bloomberg weekly returns: cannot read sheet 'weekly' of {_rel(path)}: {err}")
        return rep
    missing = [s for s in MARKET_SERIES + list(companies) if s not in set(names)]
    if missing:
        rep.errors.append(f"Bloomberg weekly returns: series missing for {missing}")
    with pd.ExcelFile(path) as xl:
        sheets = xl.sheet_names
    if "Brent TTF" not in sheets:
        rep.notes.append(
            "Bloomberg sheet 'Brent TTF' absent: the carbon-beta tests run without energy factors, "
            "which is not the main specification of the paper"
        )
    return rep


def check_files(raw: Path | None = None, mappings: Path | None = None, tpi_dir: Path | None = None) -> Report:
    """Required inputs exist with the expected sheets and columns; optional TPI files are reported as a note."""
    rep = Report()
    specs = required_specs(raw, mappings)
    for spec in specs:
        rep.errors += check_spec(spec)
    universe = next(s for s in specs if s.label == "Company universe")
    bbg = next(s for s in specs if s.label == "Bloomberg snapshot")
    if bbg.path.exists() and universe.path.exists() and not check_spec(bbg):
        companies = pd.read_csv(universe.path)["company"].tolist()
        rep.extend(check_weekly(bbg.path, companies))
    tpi_dir = C.TPI_DIR if tpi_dir is None else tpi_dir
    from .tpi import CP_PATTERN, MQ_PATTERN

    has_tpi = tpi_dir.exists() and any(tpi_dir.glob(CP_PATTERN)) and any(tpi_dir.glob(MQ_PATTERN))
    if not has_tpi:
        rep.notes.append(
            f"optional TPI files not found in {_rel(tpi_dir)} ({CP_PATTERN}, {MQ_PATTERN}): "
            "the TPI robustness run and tpi_targets.csv are skipped"
        )
    return rep


def validate_mappings(universe: pd.DataFrame, mapping: pd.DataFrame) -> Report:
    rep = Report()
    dup = universe["company"][universe["company"].duplicated()].tolist()
    if dup:
        rep.errors.append(f"universe.csv: duplicated companies {dup}")
    bad = sorted(set(universe["sector"]) - SECTORS)
    if bad:
        rep.errors.append(f"universe.csv: unknown sector(s) {bad}; expected one of {sorted(SECTORS)}")
    if universe["hq_country"].isna().any():
        rep.errors.append(
            f"universe.csv: missing hq_country for {universe.loc[universe['hq_country'].isna(), 'company'].tolist()}"
        )
    sector_of = universe.set_index("company")["sector"]
    unknown = sorted(set(mapping["company"]) - set(sector_of.index))
    if unknown:
        rep.errors.append(f"operator_to_company.csv: companies not in universe.csv {unknown}")
    known = mapping[mapping["company"].isin(sector_of.index)]
    wrong = known[known["sector"] != known["company"].map(sector_of)]["company"].unique().tolist()
    if wrong:
        rep.errors.append(f"operator_to_company.csv: sector differs from universe.csv for {wrong}")
    unmapped = sorted(set(sector_of.index) - set(mapping["company"]))
    if unmapped:
        rep.errors.append(f"operator_to_company.csv: no registry pattern for {unmapped}")
    shipping = set(sector_of[sector_of == "shipping"].index)
    if shipping - set(C.SHIPPING_SEGMENT):
        rep.errors.append(f"config.SHIPPING_SEGMENT: no segment for {sorted(shipping - set(C.SHIPPING_SEGMENT))}")
    aviation = set(sector_of[sector_of == "aviation"].index)
    if set(C.NETWORK_CARRIERS) - aviation:
        rep.errors.append(
            f"config.NETWORK_CARRIERS: not airlines of the universe {sorted(set(C.NETWORK_CARRIERS) - aviation)}"
        )
    return rep


def _bad_values(df: pd.DataFrame, col: str, positive: bool = False, lo=None, hi=None) -> list[str]:
    x = pd.to_numeric(df[col], errors="coerce")
    bad = ~np.isfinite(x)
    if positive:
        bad |= x <= 0
    if lo is not None:
        bad |= x < lo
    if hi is not None:
        bad |= x > hi
    return df.loc[bad, "company"].tolist()


def validate_companies(df: pd.DataFrame) -> Report:
    """Checks on the assembled company table (data_processing.assemble().companies)."""
    rep = Report()
    dup = df["company"][df["company"].duplicated()].tolist()
    if dup:
        rep.errors.append(f"company table: duplicated companies {dup} (check the merges)")
    if "bbg_ticker" in df:
        nobbg = df.loc[df["bbg_ticker"].isna(), "company"].tolist()
        if nobbg:
            rep.errors.append(
                f"Bloomberg snapshot: no row for {nobbg} (the 'company' column must match universe.csv exactly)"
            )
    if "fund_ccy" in df:
        ccy = sorted(set(df["fund_ccy"].dropna()) - set(C.FX_PER_EUR))
        if ccy:
            rep.errors.append(f"Bloomberg snapshot: currency without an FX rate in config.FX_PER_EUR: {ccy}")
    # values the model divides by, takes logs of, or needs as a share
    checks = {
        "e2025_t": dict(lo=0),
        "ebitda_eur": dict(positive=True),
        "value_base_eur": dict(positive=True),
        "mcap_eur": dict(positive=True),
        "free_alloc_ratio_2025": dict(lo=0, hi=1),
        "revenue_growth_fcst": {},
    }
    for col, kw in checks.items():
        if col not in df:
            rep.errors.append(f"company table: column {col} missing")
            continue
        bad = _bad_values(df, col, **kw)
        if bad:
            rep.errors.append(f"company table: {col} missing, non-finite or out of range for {bad}")
    reg = df[~df["company"].isin(list(C.EXCLUDE_FROM_REGRESSION))]
    if "ev_ebitda" in df:
        bad = _bad_values(reg, "ev_ebitda", positive=True)
        if bad:
            rep.errors.append(f"company table: EV/EBITDA must be positive (log taken) for {bad}")
    if "net_debt_ebitda" in df:
        nolev = reg.loc[reg["net_debt_ebitda"].isna(), "company"].tolist()
        if nolev:
            rep.notes.append(f"net debt / EBITDA missing for {nolev}: set to 0 in the regression (as before)")
    return rep


def preflight(raw: Path | None = None) -> Report:
    """Checks run before any reading of the data proper: files and columns, then the consistency of the mappings
    (universe, registry patterns, sectors in the configuration). Used by `main.py` and by `main.py --check-data`."""
    rep = check_files(raw)
    universe_path, mapping_path = C.MAPPINGS / "universe.csv", C.MAPPINGS / "operator_to_company.csv"
    if universe_path.exists() and mapping_path.exists():
        rep.extend(validate_mappings(pd.read_csv(universe_path), pd.read_csv(mapping_path)))
    return rep


def check_all(raw: Path | None = None) -> Report:
    """What `main.py --check-data` runs: the preflight checks, then the assembled table (read in memory only)."""
    rep = preflight(raw)
    if rep.ok:
        from .data_processing import assemble

        rep.extend(validate_companies(assemble().companies))
    else:
        rep.notes.append("company table not assembled because of the errors above")
    return rep
