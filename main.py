"""Who pays for carbon? Single entry point of the pipeline.

    python main.py               # reference run: writes data/processed, results/ and paper/tables (about 1 minute)
    python main.py --quick       # fewer simulations; writes only under results/quick/ (reference files untouched)
    python main.py --check-data  # check the inputs and stop (nothing is computed or written)

Steps: (1) build the company table from the EU and UK ETS registries and Bloomberg market data;
(2) Stage 1 Monte Carlo of carbon costs and Climate VaR under four price scenarios (market curve, 50, 100,
150 EUR/t in 2030); (3) Stage 2 pricing test and mispricing scores, with bootstrap and Monte Carlo propagation;
(4) market tests on weekly returns (carbon beta, implied pass-through, pricing gap), robustness and sensitivity
runs; (5) tables in results/tables, figures in results/figures and LaTeX rows in paper/tables.
"""
import argparse
import json
import logging
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import carbon_beta, carbon_price, data_processing, exposure, inputs, report_tables, validation, valuation
from src import config as C
from src import robustness as firm_level  # main.py has its own robustness() step
from src import visualization as viz

log = logging.getLogger("pipeline")


@dataclass(frozen=True)
class RunSize:
    """Number of draws. The quick run only changes these numbers, never an assumption."""
    sims: int          # Stage 1 Monte Carlo draws per scenario
    propagation: int   # Climate VaR draws propagated through Stage 2
    bootstrap: int     # pairs-bootstrap draws for theta

    @property
    def robustness_sims(self) -> int:     # robustness and sensitivity runs use fewer draws, as before
        return min(self.sims, 2000)

    @property
    def student_sims(self) -> int:
        return min(self.sims, 3000)


FULL = RunSize(sims=C.N_SIMS, propagation=1000, bootstrap=2000)
QUICK = RunSize(sims=1000, propagation=200, bootstrap=300)


def _shown(path) -> str:
    """Path relative to the repository when possible (for messages)."""
    try:
        return str(path.relative_to(C.ROOT))
    except ValueError:
        return str(path)


def configure_warnings() -> None:
    """Silence only the warnings known to be harmless; anything new stays visible."""
    # openpyxl: some registry workbooks have no default cell style (formatting only, values are read correctly)
    warnings.filterwarnings("ignore", message="Workbook contains no default style", category=UserWarning,
                            module="openpyxl")
    # resampled regressions that are rank deficient are counted in valuation.py (SingularMatrixWarning handled there)


def stage1(companies, size):
    stage1_tab, draws, cal = exposure.run(companies, n=size.sims)
    log.info("    price sigma %.3f, 2025 mean %.1f EUR/t, last %.1f EUR/t (%s)", cal["sigma"], cal["p_base"],
             cal["p_last"], cal["last_date"].date())
    return stage1_tab, draws, cal


def pricing_test(companies, stage1_tab, draws, cal, size, paths):
    """Stage 2 (levels): theta, its bootstrap and Monte Carlo intervals, and the mispricing scores."""
    d = valuation.prepare(companies, stage1_tab)
    models = valuation.fit_models(d)
    valuation.regression_table(models).to_csv(paths.tables / "regressions.csv", index=False)
    boot_diag, prop_diag = {}, {}
    boot = valuation.bootstrap_theta(d, n_boot=size.bootstrap, diagnostics=boot_diag)
    thetas, ms_draws = valuation.propagate(d, draws, n_use=size.propagation, diagnostics=prop_diag)
    mis = valuation.mispricing_table(d, ms_draws)
    pd.DataFrame({"theta_bootstrap": pd.Series(boot), "theta_monte_carlo": pd.Series(thetas)}) \
        .to_csv(paths.tables / "theta_draws.csv", index=False)
    mis.to_csv(paths.tables / "mispricing.csv", index=False)
    b = models["B_climate_var"]
    summary = {
        "n_regression": int(b.nobs),
        "theta": float(b.params["z"]),
        "theta_se_hc3": float(b.bse["z"]),
        "theta_p_value_vs_0": float(b.pvalues["z"]),
        "theta_p_value_vs_1": float(b.t_test("z = 1").pvalue),
        "theta_boot_p5_p50_p95": np.percentile(boot, [5, 50, 95]).tolist(),
        "theta_mc_p5_p50_p95": np.percentile(thetas, [5, 50, 95]).tolist(),
        "price_sigma_annual_changes": float(cal["sigma_annual_changes"]),
        "price_sigma_weekly_scaled": float(cal["sigma_weekly_scaled"]),
        "adj_r2_controls": float(models["A_controls"].rsquared_adj),
        "adj_r2_with_z": float(b.rsquared_adj),
        "price_sigma": float(cal["sigma"]), "price_2025": float(cal["p_base"]), "price_last": float(cal["p_last"]),
        "price_curve_2030": C.EUA_FUTURES_CURVE[2030],
        "draw_diagnostics": {"theta_bootstrap": boot_diag, "mispricing_propagation": prop_diag},
    }
    return {"d": d, "models": models, "boot": boot, "thetas": thetas, "mis": mis, "summary": summary}


def market_tests(companies, stage1_tab, paths):
    """Stage 2 (weekly returns): carbon betas, pooled kappa, long/short portfolio, implied pass-through, pricing gap."""
    cbr = carbon_beta.run(companies, stage1_tab, energy=True)            # main: with Brent and TTF gas factors
    cbr_long = carbon_beta.run(companies, stage1_tab, start="2018-01-01", energy=True)
    cbr_noenergy = carbon_beta.run(companies, stage1_tab, energy=False)
    cbr["betas"].to_csv(paths.tables / "carbon_betas.csv", index=False)
    cbr["sector_portfolios"].to_csv(paths.tables / "carbon_beta_sector_portfolios.csv", index=False)
    carbon_beta.kappa_table(cbr, cbr_long, cbr_noenergy).to_csv(paths.tables / "carbon_beta_kappa.csv",
                                                                index=False)
    pooled = cbr["pooled"]
    summary = {"kappa": float(pooled.params["x"]), "kappa_se": float(pooled.bse["x"]),
               "kappa_p_vs_1": float(pooled.t_test("x = 1").pvalue),
               "kappa_2018": float(cbr_long["pooled"].params["x"]),
               "kappa_2018_se": float(cbr_long["pooled"].bse["x"])}
    ls = carbon_beta.long_short(cbr["panel"], stage1_tab)
    ls["series"].to_csv(paths.tables / "long_short_weekly.csv")
    m = ls["model"]
    summary["long_short"] = {"ann_return": float(ls["ann_return"]), "ann_vol": float(ls["ann_vol"]),
                             "sharpe": float(ls["sharpe"]), "t_mean": float(ls["t_mean"]), "weeks": ls["weeks"],
                             "beta_eua": float(m.params["reua"]), "beta_eua_se": float(m.bse["reua"]),
                             "alpha_ann": float(m.params["const"] * 52), "alpha_t": float(m.tvalues["const"]),
                             "members": {f"{s}/{leg}": list(v) for (s, leg), v in ls["members"].items()}}
    ipt = carbon_beta.implied_pass_through(cbr["panel"], stage1_tab)
    ipt.to_csv(paths.tables / "implied_pass_through.csv", index=False)
    summary["implied_pass_through"] = ipt.round(3).to_dict(orient="records")
    gap = carbon_beta.pricing_gap(companies, stage1_tab, ipt)
    gap.to_csv(paths.tables / "pricing_gap.csv", index=False)
    summary["pricing_gap_median"] = gap.groupby("sector")["pricing_gap"].median().round(3).to_dict()
    return {"cbr": cbr, "ls": ls, "gap": gap, "summary": summary}


def data_checks(companies, paths, models):
    """Price-model back-test, Climate TRACE cross-check, UK ETS share and theta by sector."""
    summary = {"price_backtest": carbon_price.backtest()}
    val = validation.cement_check(companies)
    val.to_csv(paths.tables / "cement_climate_trace_check.csv", index=False)
    summary["cement_trace_ratio"] = val.set_index("company")["ratio_registry_to_trace"].round(3).to_dict()
    uk = companies[["company", "sector", "e2025_t", "uk_e2025_t"]].dropna(subset=["uk_e2025_t"]).set_index("company")
    summary["uk_ets_share_of_emissions"] = (uk["uk_e2025_t"] / (uk["uk_e2025_t"] + uk["e2025_t"])).round(3).to_dict()
    by_sector = models["D_by_sector"]
    summary["theta_by_sector"] = {k.split("[")[1].rstrip("]"): [float(by_sector.params[k]), float(by_sector.bse[k])]
                                  for k in by_sector.params.index if k.startswith("z:")}
    return summary


def robustness(companies, stage1_tab, cal, panel, size, paths):
    """Trailing multiples, firms meeting their TPI targets (if TPI is present), Student-t price shocks."""
    summary = {}
    d_ttm = valuation.prepare(companies, stage1_tab, multiple="ev_ebitda_ttm", lev_col="net_debt_ebitda_ttm")
    r_ttm = valuation.fit_models(d_ttm)["B_climate_var"]
    summary["theta_trailing_multiple"] = [float(r_ttm.params["z"]), float(r_ttm.bse["z"]), int(r_ttm.nobs)]

    tpi_cols = [c for c in companies if c.startswith("tpi_")]
    if tpi_cols:
        companies[["company", "sector"] + tpi_cols].to_csv(paths.tables / "tpi_targets.csv", index=False)
        s1_tpi, _, _ = exposure.run(companies, scenarios=["Market"], n=size.robustness_sims, tpi_decline=True,
                                    cal=cal)
        r_tpi = valuation.fit_models(valuation.prepare(companies, s1_tpi))["B_climate_var"]
        k_tpi = carbon_beta.pooled_test(panel, -s1_tpi.set_index("company")["equity_elasticity_p50"], energy=True)
        summary["tpi_robustness"] = {"theta": float(r_tpi.params["z"]), "theta_se": float(r_tpi.bse["z"]),
                                     "kappa": float(k_tpi.params["x"]), "kappa_se": float(k_tpi.bse["x"]),
                                     "firms_with_target": int(companies["tpi_decline"].notna().sum())}
    else:
        log.info("    TPI files absent: TPI robustness skipped")

    s1_t, _, _ = exposure.run(companies, n=size.student_sims, price_shocks="student", cal=cal)
    s1_t_m = s1_t[s1_t["company"] != "Jet2"]
    ipt_t = carbon_beta.implied_pass_through(panel, s1_t)
    summary["student_robustness"] = {
        "cvar_median_market": s1_t_m[s1_t_m["scenario"] == "Market"].groupby("sector")["cvar_p50"]
        .median().round(3).to_dict(),
        "firms_p_stranded_over_half_high": int((s1_t[s1_t["scenario"].str.startswith("High")]["p_stranded_2035"]
                                                > 0.5).sum()),
        "implied_pass_through": ipt_t.set_index("sector")["implied_pass_through"].round(3).to_dict()}
    return summary


def sensitivity(companies, stage1_tab, models, cal, size, paths):
    """Discount rate 6% and 10% against the 8% baseline (Jet2 left out of the sector medians, as in the paper)."""
    sens = []
    for label, kw in [("discount 6%", {"r": 0.06}), ("discount 10%", {"r": 0.10})]:
        s1, _, _ = exposure.run(companies, scenarios=["Market"], n=size.robustness_sims, cal=cal, **kw)
        res = valuation.fit_models(valuation.prepare(companies, s1))["B_climate_var"]
        med = s1[s1["company"] != "Jet2"].groupby("sector")["cvar_p50"].median()
        sens.append({"run": label, "theta": res.params["z"], "p_value": res.pvalues["z"],
                     **{f"median_cvar_{k}": v for k, v in med.items()}})
    base_med = stage1_tab[(stage1_tab["scenario"] == "Market") & (stage1_tab["company"] != "Jet2")] \
        .groupby("sector")["cvar_p50"].median()
    b = models["B_climate_var"]
    sens.insert(0, {"run": "baseline (8%)", "theta": b.params["z"], "p_value": b.pvalues["z"],
                    **{f"median_cvar_{k}": v for k, v in base_med.items()}})
    tab = pd.DataFrame(sens)
    tab.to_csv(paths.tables / "sensitivity.csv", index=False)
    return {"sensitivity": tab.round(4).to_dict(orient="records")}


def figures(cal, stage1_tab, test, market, summary, paths):
    out = paths.figures
    viz.price_fan(cal, out_dir=out)
    viz.cvar_by_company(stage1_tab, out_dir=out)
    viz.scenario_bars(stage1_tab, out_dir=out)
    viz.pricing_test(test["d"], test["mis"], test["summary"]["theta"], out_dir=out)
    viz.mispricing_chart(test["mis"], out_dir=out)
    viz.theta_hist(test["boot"], test["thetas"], out_dir=out)
    viz.carbon_beta_chart(market["cbr"]["betas"], summary["kappa"], summary["kappa_se"], out_dir=out)
    viz.long_short_chart(market["ls"]["series"], out_dir=out)
    viz.pricing_gap_chart(pd.read_csv(paths.tables / "pricing_gap.csv"), out_dir=out)
    report_tables.write_all(paths)


def main(quick=False):
    size = QUICK if quick else FULL
    paths = C.output_paths(quick)

    log.info("0/5 Checking inputs ...")
    report = inputs.preflight()  # files, columns and mappings
    for note in report.notes:
        log.info("    note: %s", note)
    report.raise_if_errors()

    log.info("1/5 Building the company table ...")
    built = data_processing.assemble()
    report = inputs.validate_companies(built.companies)
    for note in report.notes:
        log.info("    note: %s", note)
    report.raise_if_errors()
    paths.create()                                     # first write happens only after every check passed
    data_processing.write(built, paths)
    companies = built.companies
    log.info("    %d companies, %s", len(companies), companies["sector"].value_counts().to_dict())
    if quick:
        log.info("    quick run: outputs go to %s", _shown(paths.tables.parent))

    log.info("2/5 Stage 1: Monte Carlo of carbon costs ...")
    stage1_tab, draws, cal = stage1(companies, size)
    stage1_tab.to_csv(paths.tables / "stage1_exposure.csv", index=False)

    log.info("3/5 Stage 2: pricing test and mispricing scores ...")
    test = pricing_test(companies, stage1_tab, draws, cal, size, paths)
    summary = dict(test["summary"])
    log.info("    carbon-beta panel (weekly returns) ...")
    market = market_tests(companies, stage1_tab, paths)
    summary.update(market["summary"])
    summary.update(data_checks(companies, paths, test["models"]))
    summary.update(robustness(companies, stage1_tab, cal, market["cbr"]["panel"], size, paths))
    log.info("    firm-level pass-through, leave-one-out, price-drift and pass-through variants ...")
    rob_firms, rob_sector, _ = firm_level.run(companies, stage1_tab, market["cbr"]["betas"], n=size.sims,
                                               tables=paths.tables, cal=cal)
    # the pricing gap is rebuilt from the firm-level estimates (the sector pass-through is their inverse-variance
    # average, which replicates the pooled regression above); this replaces the gap written by market_tests
    gap = pd.read_csv(paths.tables / "pricing_gap.csv")
    summary["pricing_gap_median"] = gap.groupby("sector")["pricing_gap"].median().round(3).to_dict()
    summary["pass_through_firm_level"] = rob_sector.round(4).to_dict(orient="records")
    viz.firm_pass_through_chart(rob_firms, rob_sector, out_dir=paths.figures)

    log.info("4/5 Sensitivity runs ...")
    summary.update(sensitivity(companies, stage1_tab, test["models"], cal, size, paths))
    summary["run"] = {"quick": quick, "n_sims": size.sims, "n_propagation": size.propagation,
                      "n_bootstrap": size.bootstrap, "seed": C.SEED}
    (paths.tables / "summary.json").write_text(json.dumps(summary, indent=2))

    log.info("5/5 Figures ...")
    figures(cal, stage1_tab, test, market, summary, paths)

    log.info(json.dumps({k: v for k, v in summary.items() if k != "sensitivity"}, indent=2))
    log.info("Done: %s", _shown(paths.tables.parent) if quick else "results/tables, results/figures, paper/tables")


def check_data() -> int:
    report = inputs.check_all()
    print(report.text())
    print("OK: inputs ready for `python main.py`" if report.ok else "FAILED: fix the errors above before running")
    return 0 if report.ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fewer simulations, outputs isolated in results/quick/")
    ap.add_argument("--check-data", action="store_true", help="check inputs only, compute and write nothing")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    configure_warnings()
    if args.check_data:
        sys.exit(check_data())
    try:
        main(quick=args.quick)
    except inputs.InputError as err:
        log.error("%s", err)
        sys.exit(2)
