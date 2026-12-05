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
         "CRH": "CRH", "Buzzi": "Buzzi Unicem", "CEMEX": "Cemex", "Volkswagen": "Volkswagen",
         "Stellantis": "Stellantis NV", "BMW": "BMW", "Mercedes-Benz": "Mercedes-Benz", "Renault": "Renault",
         "Toyota": "Toyota", "Ford": "Ford", "Hyundai": "Hyundai"}
DIR = C.RAW / "tpi"


def load() -> pd.DataFrame:
    if not DIR.exists():
        return pd.DataFrame(columns=["company"])
    cp = pd.read_csv(next(DIR.glob("latest-cp-assessments-*.csv")))
    mq = pd.read_csv(next(DIR.glob("latest-mq-assessments-v5-*.csv")))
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
    t = pd.DataFrame(rows)
    return t


def target_decline(t: pd.DataFrame, companies: pd.DataFrame) -> pd.Series:
    s = companies.set_index("company")["sector"]
    t = t.dropna(subset=["tpi_intensity_cagr_target"]).set_index("company")
    t = t[t.index.map(s).isin(list(C.ACTIVITY_GROWTH))]
    return -t["tpi_intensity_cagr_target"] - t.index.map(s).map(C.ACTIVITY_GROWTH).to_numpy()
