import pandas as pd
import pytest

from src import config as C
from tests.synthetic import write_bloomberg

VERSIONED_COMPANIES = C.ROOT / "data" / "processed" / "companies.csv"
PUBLIC_RAW = [
    "verified_emissions_2025_en.xlsx",
    "compliance_2025_code_en.xlsx",
    "uk_ets_compliance_2026.xlsx",
    "uk_ets_oha_allocations_2025.xlsx",
    "climatetrace_cement_europe.tsv",
]


@pytest.fixture
def isolated_outputs(tmp_path, monkeypatch):
    """Redirect every output folder (reference and quick) to a temporary directory."""
    root = tmp_path / "out"
    monkeypatch.setattr(C, "PROCESSED", root / "data" / "processed")
    monkeypatch.setattr(C, "TABLES", root / "results" / "tables")
    monkeypatch.setattr(C, "FIGURES", root / "results" / "figures")
    monkeypatch.setattr(C, "PAPER_TABLES", root / "paper" / "tables")
    monkeypatch.setattr(C, "QUICK_ROOT", root / "results" / "quick")
    return root


@pytest.fixture
def synthetic_raw(tmp_path, monkeypatch):
    """data/raw with the public files of the repository and a synthetic Bloomberg export (no TPI)."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in PUBLIC_RAW:
        (raw / name).symlink_to(C.RAW / name)
    for f in C.RAW.glob("icap-graph-price-data-*.csv"):
        (raw / f.name).symlink_to(f)
    write_bloomberg(pd.read_csv(VERSIONED_COMPANIES), raw / C.BLOOMBERG_FILE)
    monkeypatch.setattr(C, "RAW", raw)
    monkeypatch.setattr(C, "TPI_DIR", raw / "tpi")
    from src import tpi

    monkeypatch.setattr(tpi, "DIR", raw / "tpi")
    return raw
