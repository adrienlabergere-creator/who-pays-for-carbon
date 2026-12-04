"""Stage 2b: do share prices move with the carbon price as much as the Stage 1 exposure predicts?

Weekly total returns in EUR (Bloomberg, Fridays). For each company i:
    r_it = a_i + b_i * r_market,t + c_i * r_EUA,t + e_it
r_EUA is the log change of the front-December EUA future and r_market the Stoxx Europe 600 (MSCI World for
non-European groups). c_i is the firm's *carbon beta*.

If the market priced the carbon bill, a permanent 1% rise in the EUA price would lower the equity value by
(PV of net carbon costs / market cap) %, because the PV is proportional to the price level. So the predicted
carbon beta is  c*_i = - PV_i / MarketCap_i  (from Stage 1, Market scenario).

Test: pooled panel  r_it = a_i + b_i r_mt + kappa * c*_i * r_EUA,t + e_it,  with kappa = 1 under full pricing and
kappa = 0 if prices ignore carbon; standard errors clustered by week (shocks hit all firms in the same week).
Main specification adds firm-specific loadings on Brent and TTF gas returns, because the EUA price co-moves with
energy prices (fuel-switching) and energy is a direct cost for airlines and shippers.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from . import config as cfg
from .data_processing import load_weekly

START, END = "2021-01-01", "2026-12-31"     # EU ETS phase 4: the regime in which today's rules apply


def returns(companies: pd.DataFrame, start=START, end=END) -> pd.DataFrame:
    w = load_weekly()
    lr = np.log(w).diff()
    lr = lr.loc[start:end]
    rows = []
    for _, c in companies.iterrows():
        if c["company"] not in lr:
            continue
        mkt = "Stoxx Europe 600" if c["europe_hq"] == 1 else "MSCI World"
        part = pd.DataFrame({"r": lr[c["company"]], "rm": lr[mkt], "reua": lr["EUA futures continuous"]})
        for extra in ["Brent", "TTF gas"]:
            if extra in lr:
                part[extra.replace(" ", "_").lower()] = lr[extra]
        part = part.dropna()
        part["company"], part["sector"] = c["company"], c["sector"]
        rows.append(part.reset_index().rename(columns={"index": "date"}))
    return pd.concat(rows, ignore_index=True)


def firm_betas(panel: pd.DataFrame, energy=False) -> pd.DataFrame:
    out = []
    extra = " + brent + ttf_gas" if energy and "brent" in panel else ""
    for comp, g in panel.groupby("company"):
        res = smf.ols(f"r ~ rm + reua{extra}", g).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        out.append({"company": comp, "sector": g["sector"].iat[0], "weeks": len(g),
                    "beta_market": res.params["rm"], "carbon_beta": res.params["reua"],
                    "carbon_beta_se": res.bse["reua"], "carbon_beta_p": res.pvalues["reua"]})
    return pd.DataFrame(out)


def pooled_test(panel: pd.DataFrame, predicted: pd.Series, by_sector=False, energy=False):
    p = panel.copy()
    p["pred"] = p["company"].map(predicted)
    p = p.dropna(subset=["pred"])
    p["x"] = p["pred"] * p["reua"]
    extra = " + C(company):brent + C(company):ttf_gas" if energy and "brent" in p else ""
    rhs = "x:C(sector)" if by_sector else "x"
    res = smf.ols(f"r ~ C(company) + C(company):rm{extra} + {rhs}", p).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(p["date"])[0]})
    return res


def cross_section(betas: pd.DataFrame, predicted: pd.Series):
    b = betas.assign(pred=betas["company"].map(predicted)).dropna(subset=["pred"])
    res = smf.wls("carbon_beta ~ pred", b, weights=1 / b["carbon_beta_se"] ** 2).fit()
    return res, b


def sector_portfolios(panel: pd.DataFrame) -> pd.DataFrame:
    """Equal-weighted sector portfolios: one carbon beta per sector (easier to read than 37 noisy ones)."""
    rows = []
    for s, g in panel.groupby("sector"):
        port = g.groupby("date")[["r", "rm", "reua"]].mean()
        res = sm.OLS(port["r"], sm.add_constant(port[["rm", "reua"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        rows.append({"sector": s, "carbon_beta": res.params["reua"], "se": res.bse["reua"],
                     "p_value": res.pvalues["reua"], "weeks": len(port)})
    return pd.DataFrame(rows)


def run(companies: pd.DataFrame, stage1: pd.DataFrame, start=START, energy=False):
    s1 = stage1[stage1["scenario"] == "Market"].set_index("company")
    predicted = -s1["equity_elasticity_p50"]
    panel = returns(companies, start=start)
    betas = firm_betas(panel, energy=energy)
    betas["predicted_carbon_beta"] = betas["company"].map(predicted)
    pooled = pooled_test(panel, predicted, energy=energy)
    pooled_sector = pooled_test(panel, predicted, by_sector=True, energy=energy)
    cs, _ = cross_section(betas, predicted)
    return {"panel": panel, "betas": betas, "pooled": pooled, "pooled_sector": pooled_sector,
            "cross_section": cs, "sector_portfolios": sector_portfolios(panel)}
