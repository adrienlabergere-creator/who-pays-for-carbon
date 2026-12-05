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
    """Equal-weighted sector portfolios: one carbon beta per sector (easier to read than one noisy beta per firm)."""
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


def long_short(panel: pd.DataFrame, stage1: pd.DataFrame, energy=True) -> dict:
    """Sector-neutral 'high minus low exposure' portfolio. In each sector, equal-weighted long the firms with a
    Climate VaR above the sector median and short those below; the sector spreads are averaged each week.
    If markets priced carbon, this portfolio would load negatively on the EUA price (it is short carbon risk
    by construction in value terms: long the firms that lose most when the price rises)."""
    s1 = stage1[stage1["scenario"] == "Market"].set_index("company")["cvar_p50"]
    p = panel.assign(cvar=panel["company"].map(s1)).dropna(subset=["cvar"])
    med = p.groupby("sector")["cvar"].transform(lambda x: x.median())
    p["leg"] = np.where(p["cvar"] > med, "high", "low")
    legs = p.groupby(["date", "sector", "leg"])["r"].mean().unstack("leg")
    spread = (legs["high"] - legs["low"]).groupby("date").mean().rename("hml")
    f = p.groupby("date")[[c for c in ["rm", "reua", "brent", "ttf_gas"] if c in p]].mean()
    f["rm"] = p.groupby("date")["rm"].mean()      # pan-sample market factor
    d = f.join(spread).dropna()
    rhs = ["rm", "reua"] + (["brent", "ttf_gas"] if energy and "brent" in d else [])
    res = sm.OLS(d["hml"], sm.add_constant(d[rhs])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    ann = d["hml"].mean() * 52
    vol = d["hml"].std(ddof=1) * np.sqrt(52)
    members = p.groupby(["sector", "leg"])["company"].unique().apply(sorted)
    return {"series": d, "model": res, "ann_return": ann, "ann_vol": vol, "sharpe": ann / vol,
            "t_mean": d["hml"].mean() / (d["hml"].std(ddof=1) / np.sqrt(len(d))), "weeks": len(d),
            "members": members}


def kappa_row(res, sample: str, term: str = "all", coef: str = "x") -> dict:
    """One row of the kappa table: estimate, s.e. and p-values against 0 (no pricing) and 1 (full pricing)."""
    return {"sample": sample, "term": term, "kappa": res.params[coef], "se": res.bse[coef],
            "p_vs_0": res.pvalues[coef], "p_vs_1": float(res.t_test(f"{coef} = 1").pvalue), "n": int(res.nobs)}


def kappa_table(main: dict, long_sample: dict, no_energy: dict) -> pd.DataFrame:
    """Pooled kappa for the main sample, the 2018-2026 sample, without energy factors, and by sector."""
    rows = [kappa_row(main["pooled"], "2021-2026"), kappa_row(long_sample["pooled"], "2018-2026"),
            kappa_row(no_energy["pooled"], "no energy factors")]
    by_sector = main["pooled_sector"]
    for term in [t for t in by_sector.params.index if t.startswith("x:")]:
        rows.append(kappa_row(by_sector, "2021-2026", term=term.split("[")[1].rstrip("]"), coef=term))
    return pd.DataFrame(rows)


def implied_pass_through(panel: pd.DataFrame, stage1: pd.DataFrame, energy=True) -> pd.DataFrame:
    """Market-implied pass-through by sector. Under full pricing a 1% rise in the EUA price changes firm i's equity
    by  -(PV_paid_i - pi * PV_opp_i) / MarketCap_i  %, where PV_paid is the allowances it must buy and PV_opp the
    value of all the allowances it uses (customers pay pi of that). Imposing full pricing of the paid part gives a
    linear regression:
        r_it + (PV_paid_i / MC_i) r_EUA,t = a_i + b_i r_mt [+ energy] + pi * (PV_opp_i / MC_i) r_EUA,t + e_it
    so pi is the pass-through that the market behaves as if it expected (s.e. clustered by week).
    pi = 1: customers bear the whole carbon cost; pi > 1: shares gain more than pass-through alone explains."""
    s1 = stage1[stage1["scenario"] == "Market"].set_index("company")
    extra = " + C(company):brent + C(company):ttf_gas" if energy and "brent" in panel else ""
    rows = []
    for sector, g in panel.groupby("sector"):
        g = g[g["company"].isin(s1.index)].copy()
        paid = g["company"].map(s1["pv_paid_meur_p50"] / s1["mcap_meur"])
        opp = g["company"].map(s1["pv_opp_meur_p50"] / s1["mcap_meur"])
        g["y"] = g["r"] + paid * g["reua"]
        g["xo"] = opp * g["reua"]
        res = smf.ols(f"y ~ C(company) + C(company):rm{extra} + xo", g).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(g["date"])[0]})
        rows.append({"sector": sector, "implied_pass_through": res.params["xo"], "se": res.bse["xo"],
                     "ci90_low": res.params["xo"] - 1.645 * res.bse["xo"],
                     "ci90_high": res.params["xo"] + 1.645 * res.bse["xo"],
                     "median_opp_to_mcap": float((s1.loc[s1["sector"] == sector, "pv_opp_meur_p50"]
                                                  / s1.loc[s1["sector"] == sector, "mcap_meur"]).median()),
                     "firms": g["company"].nunique(), "weeks": g["date"].nunique()})
    return pd.DataFrame(rows)


def pricing_gap(companies: pd.DataFrame, stage1: pd.DataFrame, ipt: pd.DataFrame) -> pd.DataFrame:
    """Value the market adds back relative to the literature's pass-through, as a share of market cap:
        gap_i = (pi_implied_sector - pi_assumed_i) x PV_opp_i / MarketCap_i   (> 0: shares price more pass-through)
    pi_assumed_i is the middle of the Uniform range of config.PASS_THROUGH used in Stage 1; the 90% interval only
    reflects the standard error of the implied pass-through."""
    from .exposure import pass_through_range
    s1m = stage1[stage1["scenario"] == "Market"].set_index("company")
    pt_mid = {r["company"]: float(np.mean(pass_through_range(r))) for _, r in companies.iterrows()}
    ipt_s = ipt.set_index("sector")
    gap = pd.DataFrame({"sector": s1m["sector"], "pass_through_assumed": pd.Series(pt_mid),
                        "pass_through_implied": s1m["sector"].map(ipt_s["implied_pass_through"]),
                        "se_implied": s1m["sector"].map(ipt_s["se"]),
                        "opp_to_mcap": s1m["pv_opp_meur_p50"] / s1m["mcap_meur"]})
    gap["pricing_gap"] = (gap["pass_through_implied"] - gap["pass_through_assumed"]) * gap["opp_to_mcap"]
    gap["pricing_gap_ci90_low"] = gap["pricing_gap"] - 1.645 * gap["se_implied"] * gap["opp_to_mcap"]
    gap["pricing_gap_ci90_high"] = gap["pricing_gap"] + 1.645 * gap["se_implied"] * gap["opp_to_mcap"]
    return gap.reset_index(names="company")
