"""TPI Centre (LSE) Carbon Performance and Management Quality assessments, downloaded 5 Dec 2026 for academic use.

The raw files are not redistributed (TPI terms of use): place them in data/raw/tpi/ to reproduce.
For each company we compute the carbon-intensity change 2019 -> last reported year (achieved) and 2025 -> 2030
(targeted). Absolute emissions decline if intensity falls faster than activity grows, so the target-implied
decline of emissions is  d_TPI = -(intensity CAGR 2025-2030) - activity growth of the sector.
"""
import numpy as np
import pandas as pd

from . import config as C

NAMES = {"Ryanair": "Ryanair", "easyJet": "Easyjet", "Wizz Air": "Wizz Air", "Lufthansa": "Lufthansa",
         "Air France-KLM": "Air France KLM", "IAG": "IAG", "Maersk": "AP Moller – Maersk",
         "Hapag-Lloyd": "Hapag-Lloyd", "Heidelberg Materials": "HeidelbergCement", "Holcim": "Holcim",
         "CRH": "CRH", "Buzzi": "Buzzi Unicem", "CEMEX": "Cemex"}   # sample companies assessed by TPI
DIR = C.TPI_DIR
CP_PATTERN, MQ_PATTERN = "latest-cp-assessments-*.csv", "latest-mq-assessments-v5-*.csv"


def files(directory=None):
    """(CP file, MQ file) if both TPI downloads are present, else None. TPI is optional."""
    directory = DIR if directory is None else directory
    cp = sorted(directory.glob(CP_PATTERN)) if directory.exists() else []
    mq = sorted(directory.glob(MQ_PATTERN)) if directory.exists() else []
    return (cp[-1], mq[-1]) if cp and mq else None


def load() -> pd.DataFrame:
    """TPI indicators per company; an empty table (TPI robustness skipped) when the files are absent."""
    found = files()
    if found is None:
        return pd.DataFrame(columns=["company"])
    cp, mq = (pd.read_csv(f) for f in found)
    rows = []
    for comp, name in NAMES.items():
        r = cp[cp["Company Name"] == name]
        q = mq[mq["Company Name"] == name]
        out = {"company": comp, "tpi_mq_level": float(q["Level"].iat[0]) if len(q) else np.nan}
        if len(r):
            r = r.iloc[0]
            last = int(r["History to Projection Cutoff Year"])
            hist = (r[str(last)] / r["2019"]) ** (1 / (last - 2019)) - 1
            tgt = (r["2030"] / r["2025"]) ** (1 / 5) - 1
            out.update({"tpi_alignment_2030": r["Carbon Performance Alignment 2030"], "tpi_last_year": last,
                        "tpi_intensity_cagr_achieved": hist, "tpi_intensity_cagr_target": tgt})
        rows.append(out)
    return pd.DataFrame(rows)


def target_decline(t: pd.DataFrame, companies: pd.DataFrame) -> pd.Series:
    s = companies.set_index("company")["sector"]
    t = t.dropna(subset=["tpi_intensity_cagr_target"]).set_index("company")
    t = t[t.index.map(s).isin(list(C.ACTIVITY_GROWTH))]
    return -t["tpi_intensity_cagr_target"] - t.index.map(s).map(C.ACTIVITY_GROWTH).to_numpy()
