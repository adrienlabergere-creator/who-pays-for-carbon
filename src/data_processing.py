"""Build the company-level input table from the raw files.

Inputs (data/raw):
  * verified_emissions_2025_en.xlsx  EU ETS Union Registry, allocation and verified emissions 2008-2025 per operator
                                     (extracted 1 April 2026, so 2025 is incomplete for late reporters)
  * compliance_2025_code_en.xlsx     EU ETS Union Registry, cumulative verified emissions of phase 4 (2021-2025)
                                     per operator (extracted October 2026, complete)
  * bloomberg_export_2026-12-04.xlsx Bloomberg: forward EV/EBITDA, EV, net debt, consensus EBITDA and sales (snapshot),
                                     weekly total-return indices in EUR 2018-2026 for the 37 stocks, indices and EUAs
  * market_data_2026-12-04.csv       stockanalysis.com / S&P Global MI snapshot (trailing multiples, robustness check)
  * auto_fleet_2025.csv              ICCT European Market Monitor 2025: fleet CO2, targets, market shares
  * icap-graph-price-data-*.csv      EU ETS allowance prices (ICAP Allowance Price Explorer)
Mapping (data/mappings/operator_to_company.csv): registry operator -> listed group, with a confidence level.

Output: data/processed/companies.csv (one row per company) and operators_matched.csv (audit trail).
"""
import re
import warnings

import numpy as np
import pandas as pd

from . import config as C

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

YEARS = range(2021, 2026)


def load_registry() -> pd.DataFrame:
    """One row per registry account with annual verified emissions, free allocation and a complete 2025 value."""
    ve = pd.read_excel(C.RAW / "verified_emissions_2025_en.xlsx", sheet_name="data", header=2)
    cols = ["REGISTRY_CODE", "IDENTIFIER_IN_REG", "INSTALLATION_NAME", "INSTALLATION_IDENTIFIER",
            "MAIN_ACTIVITY_TYPE_CODE"]
    for y in YEARS:
        cols += [f"ALLOCATION_{y}", f"VERIFIED_EMISSIONS_{y}"]
    ve = ve[cols].copy()
    for c in cols[5:]:
        ve[c] = pd.to_numeric(ve[c], errors="coerce")          # 'n/a', 'Excluded' -> NaN

    co = pd.read_excel(C.RAW / "compliance_2025_code_en.xlsx", header=1)
    co["cum_phase4"] = pd.to_numeric(co["TOTAL_VERIFIED_EMISSIONS"], errors="coerce")
    df = ve.merge(co[["REGISTRY_CODE", "INSTALLATION_IDENTIFIER", "cum_phase4"]],
                  on=["REGISTRY_CODE", "INSTALLATION_IDENTIFIER"], how="left")

    # The April extract misses late 2025 reports. The October compliance file is complete but cumulative:
    # 2025 = cumulative - sum of earlier years (2021-2024 for installations and aircraft, 2024 for ships).
    maritime = df["MAIN_ACTIVITY_TYPE_CODE"] == 50
    prior = np.where(maritime, df["VERIFIED_EMISSIONS_2024"].fillna(0),
                     df[[f"VERIFIED_EMISSIONS_{y}" for y in range(2021, 2025)]].fillna(0).sum(axis=1))
    df["E2025"] = (df["cum_phase4"] - prior).where(df["cum_phase4"].notna(), df["VERIFIED_EMISSIONS_2025"])
    df["E2025"] = df["E2025"].clip(lower=0)
    return df


def match_operators(reg: pd.DataFrame) -> pd.DataFrame:
    """Attach each registry account to a listed company using the regex mapping file."""
    mp = pd.read_csv(C.MAPPINGS / "operator_to_company.csv")
    text = reg["IDENTIFIER_IN_REG"].astype(str) + " || " + reg["INSTALLATION_NAME"].astype(str)
    hits = []
    for _, r in mp.iterrows():
        if r.sector == "cement":
            # cement clinker installations; a few cement plants are registered under the lime activity (30)
            acts, field = ([30] if r.activity == 30 else [6, 29]), text
        elif r.sector == "shipping":
            acts, field = [50], reg["INSTALLATION_NAME"].astype(str)      # shipping company name
        else:
            acts, field = [10], reg["IDENTIFIER_IN_REG"].astype(str)      # aircraft operator name
        mask = reg["MAIN_ACTIVITY_TYPE_CODE"].isin(acts) & field.str.contains(r.pattern, regex=True)
        part = reg[mask].copy()
        part["company"], part["sector"], part["confidence"] = r.company, r.sector, r.confidence
        hits.append(part)
    out = pd.concat(hits)
    dup = out.index.duplicated(keep="first")
    if dup.any():
        raise ValueError(f"{dup.sum()} registry accounts matched two companies; fix the mapping file")
    return out


def swiss_aviation() -> pd.DataFrame:
    """EU ETS emissions of aircraft operators administered by Switzerland (separate sheet, 2025 only)."""
    ch = pd.read_excel(C.RAW / "verified_emissions_2025_en.xlsx", sheet_name="CH adm. Aviation Operators",
                       header=2).iloc[:, :4]
    ch.columns = ["account", "crco", "name", "E2025"]
    ch = ch.dropna(subset=["crco"])
    owner = {"Swiss International Air Lines AG": "Lufthansa", "Edelweiss Air AG": "Lufthansa",
             "easyJet Switzerland SA": "easyJet"}
    ch["company"] = ch["name"].map(owner)
    return ch.dropna(subset=["company"])


def company_emissions(matched: pd.DataFrame) -> pd.DataFrame:
    g = matched.groupby(["company", "sector"]).agg(
        n_accounts=("E2025", "size"),
        e2024_t=("VERIFIED_EMISSIONS_2024", "sum"),
        e2025_t=("E2025", "sum"),
        alloc2025_t=("ALLOCATION_2025", "sum"),
        e2021_t=("VERIFIED_EMISSIONS_2021", "sum"),
        min_confidence=("confidence", lambda s: "medium" if (s == "medium").any() else "high"),
    ).reset_index()
    ch = swiss_aviation().groupby("company")["E2025"].sum()
    g["e2025_t"] += g["company"].map(ch).fillna(0)
    g["free_alloc_ratio_2025"] = (g["alloc2025_t"] / g["e2025_t"]).clip(upper=1.0).fillna(0)
    return g


def _num(x):
    """'1.23B' -> 1.23e9 ; '45%' -> 0.45 ; '' -> NaN"""
    if pd.isna(x) or str(x).strip() in {"", "n/a"}:
        return np.nan
    s = str(x).replace(",", "").strip()
    mult = {"T": 1e12, "B": 1e9, "M": 1e6, "K": 1e3}
    if s.endswith("%"):
        return float(s[:-1]) / 100
    if s[-1] in mult:
        return float(s[:-1]) * mult[s[-1]]
    return float(s)


def load_market() -> pd.DataFrame:
    m = pd.read_csv(C.RAW / f"market_data_{C.MARKET_DATE}.csv")
    num_cols = ["market_cap", "enterprise_value", "ev_ebitda", "ebitda_ttm", "revenue_ttm", "operating_income_ttm",
                "total_debt", "cash", "net_cash", "debt_ebitda", "revenue_growth_fcst_3y", "beta_5y"]
    for c in num_cols:
        m[c] = m[c].map(_num)
    fx = m["currency"].map(C.FX_PER_EUR)
    for c in ["market_cap", "enterprise_value", "ebitda_ttm", "revenue_ttm", "total_debt", "cash", "net_cash"]:
        m[c + "_eur"] = m[c] / fx
    # EBITDA consistent with the EV/EBITDA ratio of the data provider (S&P definitions: the "EBITDA" line of the
    # page and the one behind the ratio differ for lease-heavy firms). We use the one behind the ratio everywhere.
    m["ebitda_eur"] = m["enterprise_value_eur"] / m["ev_ebitda"]
    m["net_debt_ebitda"] = (-m["net_cash_eur"]) / m["ebitda_eur"]
    m["europe_hq"] = m["hq_country"].isin(
        ["IE", "GB", "HU", "DE", "FR", "FI", "NO", "GR", "DK", "LU", "CH", "IT", "BE", "NL", "SE", "IL"]).astype(int)
    m.loc[m["hq_country"] == "IL", "europe_hq"] = 0
    return m


def load_bloomberg() -> pd.DataFrame:
    """Bloomberg snapshot: forward (blended 12-month) consensus multiples and balance-sheet items, in EUR."""
    b = pd.read_excel(C.RAW / C.BLOOMBERG_FILE, sheet_name="snapshot")
    b = b.rename(columns={"bbg_ticker": "bbg_ticker", "BEST_EV_TO_BEST_EBITDA (1BF)": "ev_ebitda_fwd",
                          "BEST_EBITDA (1BF)": "ebitda_fwd_m", "BEST_SALES (2BF)": "sales_2bf_m",
                          "BEST_SALES (1BF)": "sales_1bf_m", "CURR_ENTP_VAL": "ev_bbg_m", "CUR_MKT_CAP": "mcap_bbg",
                          "NET_DEBT": "net_debt_bbg_m", "TRAIL_12M_EBITDA": "ebitda_ttm_bbg_m",
                          "EQY_FUND_CRNCY": "fund_ccy", "CRNCY": "price_ccy", "EQY_BETA": "beta_bbg"})
    for c in ["ev_ebitda_fwd", "ebitda_fwd_m", "sales_2bf_m", "sales_1bf_m", "ev_bbg_m", "mcap_bbg",
              "net_debt_bbg_m", "ebitda_ttm_bbg_m", "beta_bbg"]:
        b[c] = pd.to_numeric(b[c], errors="coerce")
    fx_fund = b["fund_ccy"].map(C.FX_PER_EUR)
    fx_price = b["price_ccy"].replace({"GBp": "GBP"}).map(C.FX_PER_EUR)
    b["ebitda_fwd_eur"] = b["ebitda_fwd_m"] * 1e6 / fx_fund
    b["ev_bbg_eur"] = b["ev_bbg_m"] * 1e6 / fx_fund
    b["mcap_eur"] = b["mcap_bbg"] / fx_price
    b["net_debt_fwd_ebitda"] = b["net_debt_bbg_m"] / b["ebitda_fwd_m"]
    b["growth_fwd"] = b["sales_2bf_m"] / b["sales_1bf_m"] - 1
    return b[["company", "bbg_ticker", "ev_ebitda_fwd", "ebitda_fwd_eur", "ev_bbg_eur", "mcap_eur",
              "net_debt_fwd_ebitda", "growth_fwd", "beta_bbg", "fund_ccy"]]


def load_weekly() -> pd.DataFrame:
    """Weekly total-return indices in EUR (Bloomberg BDH, Fridays), one column per company or index."""
    w = pd.read_excel(C.RAW / C.BLOOMBERG_FILE, sheet_name="weekly", header=None)
    series = {}
    for col in range(0, w.shape[1], 2):
        name = w.iat[0, col]
        if pd.isna(name):
            continue
        part = w.iloc[2:, [col, col + 1]].copy()
        part.columns = ["date", "value"]
        part["value"] = pd.to_numeric(part["value"], errors="coerce")
        part = part.dropna()
        part["date"] = pd.to_datetime(part["date"].astype(float), unit="D", origin="1899-12-30")
        series[str(name)] = part.set_index("date")["value"]
    xl = pd.ExcelFile(C.RAW / C.BLOOMBERG_FILE)
    if "Brent TTF" in xl.sheet_names:                   # energy factors: Brent (CO1) and TTF gas (TZT1), in EUR
        e = pd.read_excel(xl, sheet_name="Brent TTF", header=None)
        for col, name in [(0, "Brent"), (3, "TTF gas")]:
            part = e.iloc[:, [col, col + 1]].dropna()
            part.columns = ["date", "value"]
            part["date"] = pd.to_datetime(part["date"])
            series[name] = part.set_index("date")["value"].astype(float)
    w = pd.DataFrame(series).sort_index()
    # some series are stamped on Saturday instead of Friday: align everything on the same weekly grid
    w = w.groupby(w.index.to_period("W-SAT")).last()
    w.index = w.index.end_time.normalize() - pd.Timedelta(days=1)          # the Friday of each week
    w.index.name = "date"
    return w


def load_auto() -> pd.DataFrame:
    a = pd.read_csv(C.RAW / "auto_fleet_2025.csv")
    # BEV-equivalent share: published where available, otherwise backed out from fleet CO2 with an ICE reference
    implied = 1 - a["co2_2025_adj"] / C.ICE_REFERENCE_G_KM
    a["bev_share_2025"] = a["bev_share_2025"].fillna(implied)
    a["ice_intensity"] = a["co2_2025_adj"] / (1 - a["bev_share_2025"])        # g/km of the non-BEV fleet
    a["registrations"] = a["eu_market_share_2025"] * C.EU_CAR_REGISTRATIONS
    a["target_2030"] = a["reference_target_2025_27"] * C.CAR_TARGET_2030 / C.CAR_TARGET_2025
    return a


def build() -> pd.DataFrame:
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    matched = match_operators(reg)
    matched[["company", "sector", "confidence", "REGISTRY_CODE", "IDENTIFIER_IN_REG", "INSTALLATION_NAME",
             "MAIN_ACTIVITY_TYPE_CODE", "VERIFIED_EMISSIONS_2024", "E2025", "ALLOCATION_2025"]] \
        .sort_values(["sector", "company", "E2025"], ascending=[True, True, False]) \
        .to_csv(C.PROCESSED / "operators_matched.csv", index=False)
    em = company_emissions(matched)
    mk = load_market()
    # stockanalysis (trailing) values are kept with a _ttm suffix for the robustness check
    mk = mk.rename(columns={"ev_ebitda": "ev_ebitda_ttm", "ebitda_eur": "ebitda_ttm_implied_eur",
                            "net_debt_ebitda": "net_debt_ebitda_ttm"})
    df = mk.merge(load_bloomberg(), on="company", how="left")
    # Main definitions (Bloomberg, forward-looking):
    df["ev_ebitda"] = df["ev_ebitda_fwd"]
    df["ebitda_eur"] = df["ebitda_fwd_eur"]
    df["net_debt_ebitda"] = df["net_debt_fwd_ebitda"]
    df["revenue_growth_fcst"] = df["growth_fwd"].fillna(df["revenue_growth_fcst_3y"])
    # Value base for the Climate VaR: Bloomberg enterprise value; for carmakers Bloomberg's EV is the industrial EV
    # (net of the cash of the car business, near zero or negative), so the equity value is used instead.
    df["value_base_eur"] = np.where(df["sector"] == "automotive", df["mcap_eur"], df["ev_bbg_eur"])
    df = df.merge(em.drop(columns="sector"), on="company", how="left")
    from . import uk_ets
    uk = uk_ets.load()
    uk.to_csv(C.PROCESSED / "uk_ets_companies.csv", index=False)
    df = df.merge(uk, on="company", how="left")
    from . import tpi
    t = tpi.load()
    if len(t):
        df = df.merge(t, on="company", how="left")
        df["tpi_decline"] = df["company"].map(tpi.target_decline(t, df))
    auto = load_auto()
    df = df.merge(auto.drop(columns=["icct_group"]), on="company", how="left")

    missing = df[(df["sector"] != "automotive") & df["e2025_t"].isna()]["company"].tolist()
    if missing:
        raise ValueError(f"No registry emissions for {missing}")
    df["carbon_intensity_t_per_meur"] = df["e2025_t"] / (df["revenue_ttm_eur"] / 1e6)
    df.to_csv(C.PROCESSED / "companies.csv", index=False)

    # sector totals, to report the coverage of the universe in the paper
    sect = reg.assign(sector=reg["MAIN_ACTIVITY_TYPE_CODE"].map({10: "aviation", 50: "shipping", 29: "cement", 6: "cement"}))
    cov = (sect.dropna(subset=["sector"]).groupby("sector")["E2025"].sum().to_frame("eu_total_t")
           .join(em.groupby("sector")["e2025_t"].sum().rename("universe_t")))
    cov["coverage"] = cov["universe_t"] / cov["eu_total_t"]
    cov.to_csv(C.TABLES / "coverage.csv")
    return df


if __name__ == "__main__":
    print(build().head())
