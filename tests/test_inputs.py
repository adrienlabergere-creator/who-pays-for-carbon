"""Missing or inconsistent inputs are reported before anything is computed or written."""

import numpy as np
import pandas as pd
import pytest

import main
from src import config as C
from src import inputs


def test_missing_bloomberg_is_an_error_with_expected_path(tmp_path):
    rep = inputs.check_files(raw=tmp_path, tpi_dir=tmp_path / "tpi")
    bbg = [e for e in rep.errors if e.startswith("Bloomberg snapshot")]
    assert len(bbg) == 1
    assert C.BLOOMBERG_FILE in bbg[0] and "bloomberg_request.xlsx" in bbg[0]
    with pytest.raises(inputs.InputError, match="Bloomberg"):
        rep.raise_if_errors()


def test_missing_tpi_is_only_a_note(synthetic_raw):
    rep = inputs.check_files(raw=synthetic_raw, tpi_dir=synthetic_raw / "tpi")
    assert rep.ok, rep.errors
    assert any("TPI" in n for n in rep.notes)


def test_missing_column_is_reported(tmp_path):
    f = tmp_path / "universe.csv"
    pd.DataFrame({"company": ["A"], "sector": ["cement"]}).to_csv(f, index=False)
    problems = inputs.check_spec(inputs.Spec("Company universe", f, ["company", "sector", "hq_country"], reader="csv"))
    assert problems and "hq_country" in problems[0]


def test_missing_weekly_series_is_reported(synthetic_raw):
    rep = inputs.check_weekly(synthetic_raw / C.BLOOMBERG_FILE, ["Ryanair", "Not A Company"])
    assert any("Not A Company" in e for e in rep.errors)


def test_main_stops_before_writing(tmp_path, isolated_outputs, monkeypatch):
    monkeypatch.setattr(C, "RAW", tmp_path / "empty_raw")
    with pytest.raises(inputs.InputError):
        main.main(quick=True)
    assert not isolated_outputs.exists()


def test_versioned_mappings_are_consistent():
    rep = inputs.validate_mappings(
        pd.read_csv(C.MAPPINGS / "universe.csv"), pd.read_csv(C.MAPPINGS / "operator_to_company.csv")
    )
    assert rep.ok, rep.errors


def test_versioned_company_table_passes_validation():
    rep = inputs.validate_companies(pd.read_csv(C.ROOT / "data" / "processed" / "companies.csv"))
    assert rep.ok, rep.errors


def test_validation_catches_duplicates_and_non_finite_values():
    df = pd.read_csv(C.ROOT / "data" / "processed" / "companies.csv")
    bad = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    bad.loc[1, "ebitda_eur"] = np.inf
    bad.loc[2, "mcap_eur"] = -1.0
    bad.loc[3, "free_alloc_ratio_2025"] = np.nan
    text = "\n".join(inputs.validate_companies(bad).errors)
    assert "duplicated" in text
    assert "ebitda_eur" in text and "mcap_eur" in text and "free_alloc_ratio_2025" in text


def test_validation_catches_unknown_sector_and_unmapped_company():
    uni = pd.DataFrame({"company": ["A", "B"], "sector": ["cement", "steel"], "hq_country": ["FR", "DE"]})
    mp = pd.DataFrame({"company": ["A", "Z"], "sector": ["cement", "cement"]})
    text = "\n".join(inputs.validate_mappings(uni, mp).errors)
    assert "steel" in text and "'Z'" in text and "'B'" in text


def test_main_checks_mappings_before_writing(tmp_path, synthetic_raw, isolated_outputs, monkeypatch):
    """`main.py` stops on an inconsistent mapping, as `main.py --check-data` does."""
    mappings = tmp_path / "mappings"
    mappings.mkdir()
    uni = pd.read_csv(C.MAPPINGS / "universe.csv")
    uni.loc[0, "sector"] = "steel"
    uni.to_csv(mappings / "universe.csv", index=False)
    pd.read_csv(C.MAPPINGS / "operator_to_company.csv").to_csv(mappings / "operator_to_company.csv", index=False)
    monkeypatch.setattr(C, "MAPPINGS", mappings)
    with pytest.raises(inputs.InputError, match="steel"):
        main.main(quick=True)
    assert not isolated_outputs.exists()
