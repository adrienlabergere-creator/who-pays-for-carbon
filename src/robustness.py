"""Robustness checks that can be rerun from the committed outputs (no Bloomberg file needed).

1. Firm-level market-implied pass-through. The sector estimate of main.py (pooled weekly regression) is a
   precision-weighted average of firm-level estimates: firm i's carbon beta c_i (from carbon_betas.csv, same
   specification: market, Brent and TTF loadings, HAC s.e.) satisfies  c_i = -PV_paid_i/MC_i + pi_i PV_opp_i/MC_i, so
        pi_i = (c_i + PV_paid_i/MC_i) / (PV_opp_i/MC_i),   s.e.(pi_i) = s.e.(c_i) / (PV_opp_i/MC_i).
   The inverse-variance average by sector reproduces the pooled estimate and shows which firms carry it.
   Leave-one-out and a Cochran Q test (do the firms of a sector agree?) follow.
2. Price model: martingale-consistent "Market" scenario (mean path = futures curve, not median path).
3. Cost model at the market-implied pass-through (90% CI of the sector estimate) instead of the literature range.
4. Pricing gap built from the firm-level estimates (the sector pass-through is their inverse-variance average).
"""

import json

import numpy as np
import pandas as pd
from scipy import stats

from . import carbon_beta, exposure
from . import carbon_price as cp
from . import config as C


def firm_pass_through(betas: pd.DataFrame, stage1: pd.DataFrame) -> pd.DataFrame:
    m = stage1[stage1["scenario"] == "Market"].set_index("company")
    b = betas.set_index("company")
    d = pd.DataFrame(
        {
            "sector": b["sector"],
            "carbon_beta": b["carbon_beta"],
            "carbon_beta_se": b["carbon_beta_se"],
            "paid_to_mcap": m["pv_paid_meur_p50"] / m["mcap_meur"],
            "opp_to_mcap": m["pv_opp_meur_p50"] / m["mcap_meur"],
        }
    )
    d["pi"] = (d["carbon_beta"] + d["paid_to_mcap"]) / d["opp_to_mcap"]
    d["pi_se"] = d["carbon_beta_se"] / d["opp_to_mcap"]
    d["precision"] = 1 / d["pi_se"] ** 2
    d["weight_in_sector"] = d["precision"] / d.groupby("sector")["precision"].transform("sum")
    return d.reset_index()


def _ivw(x: pd.DataFrame) -> dict:
    w = x["precision"]
    pi = float((x["pi"] * w).sum() / w.sum())
    se = float(w.sum() ** -0.5)
    q = float((w * (x["pi"] - pi) ** 2).sum())
    return {
        "pi": pi,
        "se": se,
        "firms": len(x),
        "Q": q,
        "Q_p": float(1 - stats.chi2.cdf(q, len(x) - 1)) if len(x) > 1 else np.nan,
    }


def sector_estimates(firms: pd.DataFrame, exclude=()) -> pd.DataFrame:
    f = firms[~firms["company"].isin(exclude)]
    return pd.DataFrame({s: _ivw(g) for s, g in f.groupby("sector")}).T.rename_axis("sector").reset_index()


def leave_one_out(firms: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, g in firms.groupby("sector"):
        for c in g["company"]:
            r = _ivw(g[g["company"] != c])
            rows.append(
                {
                    "sector": s,
                    "dropped": c,
                    "pi": r["pi"],
                    "se": r["se"],
                    "weight_of_dropped": float(g.set_index("company").loc[c, "weight_in_sector"]),
                }
            )
    return pd.DataFrame(rows)


CI_INFLATION = 1.7  # pooled clustered s.e. / inverse-variance s.e. was 1.6 (aviation), 1.7 (cement), 1.3 (shipping)


def pricing_gap(sector_est: pd.DataFrame, stage1: pd.DataFrame, companies: pd.DataFrame) -> pd.DataFrame:
    """Pricing gap G_i = (pi_sector - pi_mid_i) x PV_opp_i / MC_i (carbon_beta.pricing_gap). The sector pi is the
    inverse-variance average of the firm estimates (it replicates the pooled regression of main.py to within 0.01);
    its s.e. is inflated by CI_INFLATION because that s.e. ignores that all firms react to the same weekly news."""
    est = sector_est[sector_est["variant"] == "all firms"]
    ipt = pd.DataFrame({"sector": est["sector"], "implied_pass_through": est["pi"], "se": est["se"] * CI_INFLATION})
    return carbon_beta.pricing_gap(companies, stage1, ipt)


def _calibration() -> dict:
    """Price calibration from the Bloomberg weekly file if present, else the sigma saved in summary.json (the other
    entries are only used by the Student-t option, which these runs do not use)."""
    try:
        return cp.calibrate()
    except FileNotFoundError:
        s = json.loads((C.TABLES / "summary.json").read_text())
        return {"sigma": s["price_sigma"], "t_df": 3.0, "t_scale": 0.2}


def _median_cvar(stage1: pd.DataFrame) -> pd.Series:
    m = stage1[(stage1["scenario"] == "Market") & ~stage1["company"].isin(list(C.EXCLUDE_FROM_REGRESSION))]
    return m.groupby("sector")["cvar_p50"].median()


def price_and_pass_through_variants(
    companies: pd.DataFrame, sector_est: pd.DataFrame, n=C.N_SIMS, cal: dict | None = None
) -> pd.DataFrame:
    """Median Climate VaR by sector (Market scenario) and number of firms with P(stranded) > 50%
    (Market and 150 EUR/t)."""
    cal = _calibration() if cal is None else cal
    out = []

    def record(label, s1):
        med = _median_cvar(s1)
        hi = s1[s1["scenario"].str.startswith("High")]
        mk = s1[s1["scenario"] == "Market"]
        out.append(
            {
                "variant": label,
                **{f"median_cvar_{k}": float(v) for k, v in med.items()},
                "firms_p_stranded_over_half_market": int((mk["p_stranded_2035"] > 0.5).sum()),
                "firms_p_stranded_over_half_150": int((hi["p_stranded_2035"] > 0.5).sum()),
            }
        )

    s1, _, _ = exposure.run(companies, n=n, cal=cal, mean_correction=False)
    record("baseline", s1)
    s1, _, _ = exposure.run(companies, n=n, cal=cal, mean_correction=True)
    record("mean price path = futures curve", s1)
    table = dict(C.PASS_THROUGH)
    ip = sector_est[sector_est["variant"] == "all firms"].set_index("sector")
    for sec in ("cement", "aviation"):
        half = 1.645 * CI_INFLATION * ip.loc[sec, "se"]
        rng_ = (float(ip.loc[sec, "pi"] - half), float(ip.loc[sec, "pi"] + half))
        table[sec] = rng_
        if sec == "aviation":
            table["aviation_network"] = rng_
    s1, _, _ = exposure.run(companies, n=n, cal=cal, mean_correction=False, pass_through=table)
    record("pass-through at the market-implied 90% CI (cement, aviation)", s1)
    return pd.DataFrame(out)


def run(companies=None, stage1=None, betas=None, n=C.N_SIMS, tables=None, cal=None):
    """Write firm_pass_through.csv, pass_through_sector_ivw.csv, pass_through_leave_one_out.csv, pricing_gap.csv and
    robustness_variants.csv to `tables` (results/tables by default)."""
    tables = C.TABLES if tables is None else tables
    stage1 = stage1 if stage1 is not None else pd.read_csv(C.TABLES / "stage1_exposure.csv")
    betas = betas if betas is not None else pd.read_csv(C.TABLES / "carbon_betas.csv")
    companies = companies if companies is not None else pd.read_csv(C.PROCESSED / "companies.csv")
    firms = firm_pass_through(betas, stage1)
    firms.to_csv(tables / "firm_pass_through.csv", index=False)
    sec = sector_estimates(firms)
    sec["variant"] = "all firms"
    ex = sector_estimates(firms, exclude=list(C.EXCLUDE_FROM_REGRESSION))
    ex["variant"] = "without " + ", ".join(C.EXCLUDE_FROM_REGRESSION)
    both = pd.concat([sec, ex])
    both.to_csv(tables / "pass_through_sector_ivw.csv", index=False)
    leave_one_out(firms).to_csv(tables / "pass_through_leave_one_out.csv", index=False)
    pricing_gap(both, stage1, companies).to_csv(tables / "pricing_gap.csv", index=False)
    var = price_and_pass_through_variants(companies, both, n=n, cal=cal)
    var.to_csv(tables / "robustness_variants.csv", index=False)
    return firms, sec, var


if __name__ == "__main__":
    f, s, v = run()
    print(s.round(3).to_string())
    print(v.round(3).to_string())
