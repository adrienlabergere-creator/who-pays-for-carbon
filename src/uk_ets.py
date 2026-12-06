"""UK ETS: 2025 emissions and free allocation of the sample companies (UK ETS Registry public reports).

Since 2021 flights from the UK to the EEA and UK domestic flights are covered by the UK ETS, not the EU ETS; the
UK plants of Heidelberg (Hanson / Castle Cement), Holcim (Aggregate Industries), CEMEX and CRH (Tarmac) are also
outside the EU registry. Ignoring them understates the exposure of easyJet, IAG, Jet2 and Ryanair in particular.
"""
import warnings

import pandas as pd

from . import config as C

# Account holder names in the UK registry (aircraft operators) -> listed group
AVIATION = {
    "Ryanair": r"^(RYANAIR DESIGNATED ACTIVITY COMPANY|RYANAIR UK LIMITED|RYANAIR SUN S\. A\.)$",
    "easyJet": r"^(EASYJET UK LIMITED|EASYJET EUROPE AIRLINE GMBH|EASYJET SWITZERLAND SA)$",
    "Wizz Air": r"^WIZZ AIR (HUNGARY LTD|MALTA LIMITED|UK LIMITED)$",
    "Lufthansa": r"^(DEUTSCHE LUFTHANSA AKTIENGESELLSCHAFT|EUROWINGS GMBH|Swiss International Air Lines AG|"
                 r"AUSTRIAN AIRLINES AG|BRUSSELS AIRLINES NV/SA|EDELWEISS AIR AG|EW DISCOVER GMBH|"
                 r"Lufthansa City Airlines GMBH|LUFTHANSA CARGO AKTIENGESELLSCHAFT|AIR DOLOMITI.*)$",
    "Air France-KLM": r"^(SOCIETE AIR FRANCE.*|KONINKLIJKE LUCHTVAART MAATSCHAPPIJ N\.V\.|KLM CITYHOPPER B\.V\.|"
                      r"TRANSAVIA AIRLINES C\.V\.|TRANSAVIA FRANCE)$",
    "IAG": r"^(British Airways plc|BA CITYFLYER LIMITED|BA EUROFLYER LIMITED|Vueling Airlines, S\.A\.|"
           r"AER LINGUS LIMITED|Aer Lingus \(U\.K\.\) Limited|IBERIA LINEAS AEREAS.*|.*IBERIA EXPRESS S\.A\.)$",
    "Finnair": r"^FINNAIR OYJ$",
    "Norwegian": r"^(NORWEGIAN AIR SHUTTLE AOC AS|NORWEGIAN AIR SWEDEN AOC AB|WIDERØE.*)$",
    "Jet2": r"^JET2\.COM LIMITED$",
    "Aegean": r"^AEGEAN AIRLINES S\.A\.$",
}
# Installation account holders (cement clinker plants) -> listed group
CEMENT = {
    "Heidelberg Materials": r"^Castle Cement Limited$",      # Hanson UK / Heidelberg Materials UK
    "Holcim": r"^Holcim UK Cement Limited$",                 # Aggregate Industries (Cauldon)
    "CEMEX": r"^CEMEX UK Cement Limited$",
    "CRH": r"^Tarmac Cement Limited$",
}


def load() -> pd.DataFrame:
    d = pd.read_excel(C.RAW / "uk_ets_compliance_2026.xlsx", sheet_name="Data")
    for y in (2024, 2025):
        d[f"e{y}"] = pd.to_numeric(d[f"Recorded emissions {y}"], errors="coerce").fillna(0.0)
    # a few large accounts have no 2025 report recorded yet (e.g. KLM: 0 t in 2025, 97 kt for Cityhopper in 2024):
    # when 2025 is below 10% of 2024 the 2024 figure is used
    late = d["e2025"] < 0.1 * d["e2024"]
    d.loc[late, "e2025"] = d.loc[late, "e2024"]
    alloc = pd.read_excel(C.RAW / "uk_ets_oha_allocations_2025.xlsx")
    alloc = alloc.groupby("Installation Name")["Allocation Entitlement_2025"].sum()
    d["alloc2025"] = d["Installation name"].map(alloc).fillna(0.0)
    rows = []
    for sector, table, acct in [("aviation", AVIATION, "AIRCRAFT"), ("cement", CEMENT, "OPERATOR_HOLDING")]:
        base = d[d["Account type"].str.startswith(acct)]
        if sector == "cement":
            base = base[base["NACE Description"].astype(str).str.contains("Manufacture of cement")]
        for company, pat in table.items():
            with warnings.catch_warnings():     # the patterns use groups on purpose (pandas warns about it)
                warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
                m = base[base["Account Holder Name"].astype(str).str.contains(pat, regex=True)]
            rows.append({"company": company, "uk_accounts": len(m), "uk_e2024_t": m["e2024"].sum(),
                         "uk_e2025_t": m["e2025"].sum(), "uk_alloc2025_t": m["alloc2025"].sum()})
    out = pd.DataFrame(rows)
    out["uk_free_alloc_ratio_2025"] = (out["uk_alloc2025_t"] / out["uk_e2025_t"]).clip(upper=1.0).fillna(0.0)
    return out
