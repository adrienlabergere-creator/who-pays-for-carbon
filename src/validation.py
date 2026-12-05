"""Cross-check of the registry-based cement emissions against Climate TRACE plant-level estimates and owners.

Climate TRACE (satellite- and model-based, 2024 estimates) lists each cement plant with its owner. We assign plants
to groups with the same brand patterns as the registry mapping, extended to the UK subsidiaries, and compare the
group totals with our registry figures (EU ETS + UK ETS). The check found one error, now fixed: the Karsdorf plant
(0.76 Mt) was sold by CRH to Thomas Gruppe in 2022.
"""
import pandas as pd

from . import config as C

PATTERNS = {
    "Heidelberg Materials": "Heidelberg|Castle Cement|Hanson|Italcementi|Carpatcement|Norcem|Cementa AB|Górażdże|"
                            "CBR|Halyps|Ciments Calcia|Duna Drava|Českomoravský|Ceskomoravsky",
    "Holcim": "Holcim|Lafarge|Heracles|Aggregate Industries",
    "CRH": "Tarmac|Irish Cement|Ożarów|Ozarow|ROMCIM|Eqiom|Finnsementti|Lemona|Opterra Wössingen",
    "Buzzi": "Buzzi|Dyckerhoff|Cimalux|Hranice",
    "CEMEX": "CEMEX|Cemex",
    "Titan": "Titan|TITAN|Zlatna",
    "Vicat": "Vicat|VICAT",
    "Cementir": "Aalborg",
}


def cement_check(companies: pd.DataFrame) -> pd.DataFrame:
    t = pd.read_csv(C.RAW / "climatetrace_cement_europe.tsv", sep="\t")
    text = t["name"].fillna("") + " " + t["owners"].fillna("")
    rows = []
    for comp, pat in PATTERNS.items():
        m = t[text.str.contains(pat, regex=True)]
        reg = companies.loc[companies["company"] == comp]
        e_eu = float(reg["e2025_t"].iat[0])
        e_uk = float(reg["uk_e2025_t"].fillna(0).iat[0])
        rows.append({"company": comp, "trace_plants": len(m), "trace_t": m["co2e_t"].sum(),
                     "registry_t": e_eu + e_uk, "ratio_registry_to_trace": (e_eu + e_uk) / m["co2e_t"].sum()})
    return pd.DataFrame(rows)
