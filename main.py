"""Climate Exposure & Mispricing Score - single entry point.

    python main.py            # full run (about 2-3 minutes)
    python main.py --quick    # fewer simulations, for a fast check

Steps: (1) build the company table from the EU ETS registry, ICCT fleet data and market data;
(2) Stage 1 Monte Carlo of carbon costs and Climate VaR under four price scenarios;
(3) Stage 2 pricing test and mispricing scores, with bootstrap and Monte Carlo propagation;
(4) sensitivity runs; (5) tables in results/tables and figures in results/figures.
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd

from src import config as C
from src import carbon_beta, data_processing, exposure, report_tables, valuation, visualization

warnings.filterwarnings("ignore")


def main(quick=False):
    n_sims = 1000 if quick else C.N_SIMS
    n_prop = 200 if quick else 1000
    n_boot = 300 if quick else 2000
    C.TABLES.mkdir(parents=True, exist_ok=True)

    print("1/5 Building the company table ...")
    companies = data_processing.build()
    print(f"    {len(companies)} companies, {companies['sector'].value_counts().to_dict()}")

    print("2/5 Stage 1: Monte Carlo of carbon costs ...")
    stage1, draws, cal = exposure.run(companies, n=n_sims)
    stage1.to_csv(C.TABLES / "stage1_exposure.csv", index=False)
    print(f"    price sigma {cal['sigma']:.3f}, 2025 mean {cal['p_base']:.1f} EUR/t, "
          f"last {cal['p_last']:.1f} EUR/t ({cal['last_date'].date()})")

    print("3/5 Stage 2: pricing test and mispricing scores ...")
    d = valuation.prepare(companies, stage1)
    models = valuation.fit_models(d)
    valuation.regression_table(models).to_csv(C.TABLES / "regressions.csv", index=False)
    boot = valuation.bootstrap_theta(d, n_boot=n_boot)
    thetas, ms_draws = valuation.propagate(d, draws, n_use=n_prop)
    mis = valuation.mispricing_table(d, ms_draws)
    pd.DataFrame({"theta_bootstrap": pd.Series(boot), "theta_monte_carlo": pd.Series(thetas)}) \
        .to_csv(C.TABLES / "theta_draws.csv", index=False)
    mis.to_csv(C.TABLES / "mispricing.csv", index=False)
    theta_hat = models["B_climate_var"].params["z"]
    summary = {
        "n_regression": int(models["B_climate_var"].nobs),
        "theta": float(theta_hat),
        "theta_se_hc3": float(models["B_climate_var"].bse["z"]),
        "theta_p_value_vs_0": float(models["B_climate_var"].pvalues["z"]),
        "theta_p_value_vs_1": float(models["B_climate_var"].t_test("z = 1").pvalue),
        "theta_boot_p5_p50_p95": np.percentile(boot, [5, 50, 95]).tolist(),
        "theta_mc_p5_p50_p95": np.percentile(thetas, [5, 50, 95]).tolist(),
        "price_sigma_annual_changes": float(cal["sigma_annual_changes"]),
        "price_sigma_weekly_scaled": float(cal["sigma_weekly_scaled"]),
        "adj_r2_controls": float(models["A_controls"].rsquared_adj),
        "adj_r2_with_z": float(models["B_climate_var"].rsquared_adj),
        "price_sigma": float(cal["sigma"]), "price_2025": float(cal["p_base"]), "price_last": float(cal["p_last"]),
        "price_curve_2030": C.EUA_FUTURES_CURVE[2030],
    }

    print("    carbon-beta panel (weekly returns) ...")
    cbr = carbon_beta.run(companies, stage1, energy=True)            # main: with Brent and TTF gas factors
    cbr_long = carbon_beta.run(companies, stage1, start="2018-01-01", energy=True)
    cbr_noenergy = carbon_beta.run(companies, stage1, energy=False)
    cbr["betas"].to_csv(C.TABLES / "carbon_betas.csv", index=False)
    cbr["sector_portfolios"].to_csv(C.TABLES / "carbon_beta_sector_portfolios.csv", index=False)
    pooled, pooled_s = cbr["pooled"], cbr["pooled_sector"]
    kappa_rows = [{"sample": "2021-2026", "term": "all", "kappa": pooled.params["x"], "se": pooled.bse["x"],
                   "p_vs_0": pooled.pvalues["x"], "p_vs_1": float(pooled.t_test("x = 1").pvalue), "n": int(pooled.nobs)},
                  {"sample": "2018-2026", "term": "all", "kappa": cbr_long["pooled"].params["x"],
                   "se": cbr_long["pooled"].bse["x"], "p_vs_0": cbr_long["pooled"].pvalues["x"],
                   "p_vs_1": float(cbr_long["pooled"].t_test("x = 1").pvalue), "n": int(cbr_long["pooled"].nobs)},
                  {"sample": "no energy factors", "term": "all", "kappa": cbr_noenergy["pooled"].params["x"],
                   "se": cbr_noenergy["pooled"].bse["x"], "p_vs_0": cbr_noenergy["pooled"].pvalues["x"],
                   "p_vs_1": float(cbr_noenergy["pooled"].t_test("x = 1").pvalue),
                   "n": int(cbr_noenergy["pooled"].nobs)}]
    for term in [t for t in pooled_s.params.index if t.startswith("x:")]:
        kappa_rows.append({"sample": "2021-2026", "term": term.split("[")[1].rstrip("]"), "kappa": pooled_s.params[term],
                           "se": pooled_s.bse[term], "p_vs_0": pooled_s.pvalues[term],
                           "p_vs_1": float(pooled_s.t_test(f"{term} = 1").pvalue), "n": int(pooled_s.nobs)})
    kappa_tab = pd.DataFrame(kappa_rows)
    kappa_tab.to_csv(C.TABLES / "carbon_beta_kappa.csv", index=False)
    summary["kappa"] = float(pooled.params["x"])
    summary["kappa_se"] = float(pooled.bse["x"])
    summary["kappa_p_vs_1"] = float(pooled.t_test("x = 1").pvalue)
    summary["kappa_2018"] = float(cbr_long["pooled"].params["x"])
    summary["kappa_2018_se"] = float(cbr_long["pooled"].bse["x"])
    ls = carbon_beta.long_short(cbr["panel"], stage1)
    ls["series"].to_csv(C.TABLES / "long_short_weekly.csv")
    m = ls["model"]
    summary["long_short"] = {"ann_return": float(ls["ann_return"]), "ann_vol": float(ls["ann_vol"]),
                             "sharpe": float(ls["sharpe"]), "t_mean": float(ls["t_mean"]), "weeks": ls["weeks"],
                             "beta_eua": float(m.params["reua"]), "beta_eua_se": float(m.bse["reua"]),
                             "alpha_ann": float(m.params["const"] * 52), "alpha_t": float(m.tvalues["const"]),
                             "members": {f"{s}/{l}": list(v) for (s, l), v in ls["members"].items()}}
    ipt = carbon_beta.implied_pass_through(cbr["panel"], stage1)
    ipt.to_csv(C.TABLES / "implied_pass_through.csv", index=False)
    summary["implied_pass_through"] = ipt.round(3).to_dict(orient="records")
    # pricing gap: value the market adds back relative to the literature's pass-through
    #   gap_i = (pi_implied_sector - pi_assumed_i) x PV_opp_i / MarketCap_i   (> 0: shares price more pass-through)
    s1m = stage1[stage1["scenario"] == "Market"].set_index("company")
    pt_mid = {c: float(np.mean(exposure._pass_through_range(r))) for c, r in companies.set_index("company")
              .assign(company=lambda x: x.index).iterrows()}
    ipt_s = ipt.set_index("sector")
    gap = pd.DataFrame({"sector": s1m["sector"], "pass_through_assumed": pd.Series(pt_mid),
                        "pass_through_implied": s1m["sector"].map(ipt_s["implied_pass_through"]),
                        "se_implied": s1m["sector"].map(ipt_s["se"]),
                        "opp_to_mcap": s1m["pv_opp_meur_p50"] / s1m["mcap_meur"]})
    gap["pricing_gap"] = (gap["pass_through_implied"] - gap["pass_through_assumed"]) * gap["opp_to_mcap"]
    gap["pricing_gap_ci90_low"] = gap["pricing_gap"] - 1.645 * gap["se_implied"] * gap["opp_to_mcap"]
    gap["pricing_gap_ci90_high"] = gap["pricing_gap"] + 1.645 * gap["se_implied"] * gap["opp_to_mcap"]
    gap.reset_index(names="company").to_csv(C.TABLES / "pricing_gap.csv", index=False)
    summary["pricing_gap_median"] = gap.groupby("sector")["pricing_gap"].median().round(3).to_dict()
    from src import carbon_price, validation
    bt = carbon_price.backtest()
    summary["price_backtest"] = bt
    val = validation.cement_check(companies)
    val.to_csv(C.TABLES / "cement_climate_trace_check.csv", index=False)
    summary["cement_trace_ratio"] = val.set_index("company")["ratio_registry_to_trace"].round(3).to_dict()
    uk = companies[["company", "sector", "e2025_t", "uk_e2025_t"]].dropna(subset=["uk_e2025_t"])
    summary["uk_ets_share_of_emissions"] = (uk.set_index("company")["uk_e2025_t"]
                                            / (uk.set_index("company")["uk_e2025_t"]
                                               + uk.set_index("company")["e2025_t"])).round(3).to_dict()
    summary["theta_by_sector"] = {k.split("[")[1].rstrip("]"): [float(models["D_by_sector"].params[k]),
                                                                 float(models["D_by_sector"].bse[k])]
                                  for k in models["D_by_sector"].params.index if k.startswith("z:")}
    # robustness: trailing 12-month EV/EBITDA and leverage (Bloomberg) instead of forward ones
    d_ttm = valuation.prepare(companies, stage1, multiple="ev_ebitda_ttm", lev_col="net_debt_ebitda_ttm")
    r_ttm = valuation.fit_models(d_ttm)["B_climate_var"]
    summary["theta_trailing_multiple"] = [float(r_ttm.params["z"]), float(r_ttm.bse["z"]), int(r_ttm.nobs)]

    # TPI: achieved vs targeted intensity change, and a robustness run where firms meet their published targets
    tpi_cols = [c for c in companies if c.startswith("tpi_")]
    if tpi_cols:
        companies[["company", "sector"] + tpi_cols].to_csv(C.TABLES / "tpi_targets.csv", index=False)
        C.TPI_DECLINE = True
        s1_tpi, _, _ = exposure.run(companies, scenarios=["Market"], n=min(n_sims, 2000))
        C.TPI_DECLINE = False
        r_tpi = valuation.fit_models(valuation.prepare(companies, s1_tpi))["B_climate_var"]
        k_tpi = carbon_beta.pooled_test(cbr["panel"], -s1_tpi.set_index("company")["equity_elasticity_p50"],
                                        energy=True)
        summary["tpi_robustness"] = {"theta": float(r_tpi.params["z"]), "theta_se": float(r_tpi.bse["z"]),
                                     "kappa": float(k_tpi.params["x"]), "kappa_se": float(k_tpi.bse["x"]),
                                     "firms_with_target": int(companies["tpi_decline"].notna().sum())}

    # robustness: fat-tailed (Student-t) price shocks instead of log-normal ones
    C.PRICE_SHOCKS = "student"
    s1_t, _, _ = exposure.run(companies, n=min(n_sims, 3000))
    C.PRICE_SHOCKS = "normal"
    s1_t_m = s1_t[s1_t["company"] != "Jet2"]
    ipt_t = carbon_beta.implied_pass_through(cbr["panel"], s1_t)
    summary["student_robustness"] = {
        "cvar_median_market": s1_t_m[s1_t_m["scenario"] == "Market"].groupby("sector")["cvar_p50"].median().round(3).to_dict(),
        "firms_p_stranded_over_half_high": int((s1_t[s1_t["scenario"].str.startswith("High")]["p_stranded_2035"] > 0.5).sum()),
        "implied_pass_through": ipt_t.set_index("sector")["implied_pass_through"].round(3).to_dict()}

    print("4/5 Sensitivity runs ...")
    sens = []
    for label, kw in [("discount 6%", {"r": 0.06}), ("discount 10%", {"r": 0.10}),
                      ("cars: Commission proposal", {"car_policy": "proposal"})]:
        s1, _, _ = exposure.run(companies, scenarios=["Market"], n=min(n_sims, 2000), **kw)
        dd = valuation.prepare(companies, s1)
        res = valuation.fit_models(dd)["B_climate_var"]
        med = s1[s1["company"] != "Jet2"].groupby("sector")["cvar_p50"].median()
        sens.append({"run": label, "theta": res.params["z"], "p_value": res.pvalues["z"],
                     **{f"median_cvar_{k}": v for k, v in med.items()}})
    base_med = stage1[(stage1["scenario"] == "Market") & (stage1["company"] != "Jet2")] \
        .groupby("sector")["cvar_p50"].median()
    sens.insert(0, {"run": "baseline (8%, current car law)", "theta": theta_hat,
                    "p_value": models["B_climate_var"].pvalues["z"],
                    **{f"median_cvar_{k}": v for k, v in base_med.items()}})
    pd.DataFrame(sens).to_csv(C.TABLES / "sensitivity.csv", index=False)
    summary["sensitivity"] = pd.DataFrame(sens).round(4).to_dict(orient="records")
    (C.TABLES / "summary.json").write_text(json.dumps(summary, indent=2))

    print("5/5 Figures ...")
    visualization.price_fan(cal)
    visualization.cvar_by_company(stage1)
    visualization.scenario_bars(stage1)
    visualization.pricing_test(d, mis, theta_hat)
    visualization.mispricing_chart(mis)
    visualization.theta_hist(boot, thetas)
    visualization.carbon_beta_chart(cbr["betas"], summary["kappa"], summary["kappa_se"])
    visualization.long_short_chart(ls["series"])
    visualization.pricing_gap_chart(pd.read_csv(C.TABLES / "pricing_gap.csv"))
    report_tables.write_all()

    print(json.dumps({k: v for k, v in summary.items() if k != "sensitivity"}, indent=2))
    print("Done: results/tables and results/figures")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer simulations for a fast check")
    main(**vars(ap.parse_args()))
