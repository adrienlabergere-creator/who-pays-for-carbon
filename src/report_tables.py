"""LaTeX tables for the Overleaf paper, written from the result CSVs (so the paper never drifts from the code)."""
import pandas as pd

from . import config as C

OUT = C.PAPER_TABLES      # default output folder; write_all(paths) can redirect it (quick runs)


def _pct(x, d=1):
    return f"{100 * x:.{d}f}"


def exposure_table(stage1: pd.DataFrame, mis: pd.DataFrame, out=OUT):
    """Company rows (cost/EBITDA 2030 and Climate VaR under Market, 50 and 150 EUR/t), laid out in two halves."""
    s = stage1[stage1["company"] != "Jet2"]
    piv = s.pivot_table(index=["sector", "company"], columns="scenario", values="cvar_p50")
    mk = s[s["scenario"] == "Market"].set_index(["sector", "company"])
    order = {"aviation": 0, "cement": 1, "shipping": 2}
    short = {"d'Amico International Shipping": "d'Amico Intl Shipping", "Heidelberg Materials": "Heidelberg Mat.",
             "Wallenius Wilhelmsen": "Wallenius Wilh."}
    cells, current = [], None
    for (sec, comp) in sorted(piv.index, key=lambda k: (order[k[0]], -mk.loc[k, "cvar_p50"])):
        if sec != current:
            cells.append(f"\\textit{{{sec.capitalize()}}} & & & & & ")
            current = sec
        r = mk.loc[(sec, comp)]
        cells.append(f"{short.get(comp, comp)} & {_pct(r['cost_ebitda_p50'])} & {_pct(r['cvar_p50'])} "
                     f"[{_pct(r['cvar_p5'], 0)}, {_pct(r['cvar_p95'], 0)}] & "
                     f"{_pct(piv.loc[(sec, comp), 'Low (50 EUR/t in 2030)'])} & "
                     f"{_pct(piv.loc[(sec, comp), 'Central (100 EUR/t in 2030)'])} & "
                     f"{_pct(piv.loc[(sec, comp), 'High (150 EUR/t in 2030)'])}")
    cut = next(i for i, c in enumerate(cells) if c.startswith("\\textit{Shipping}"))
    left, right = cells[:cut], cells[cut:]
    n = max(len(left), len(right))
    left, right = left + [" & & & & & "] * (n - len(left)), right + [" & & & & & "] * (n - len(right))
    rows = [f"{a} & {b} \\\\" for a, b in zip(left, right, strict=True)]
    (out / "exposure_rows.tex").write_text("\n".join(rows))


def regression_table(reg: pd.DataFrame, out=OUT):
    names = {"z": r"$-\log(1+\mathrm{CVaR})$ ($\theta$)",
             "z:C(sector)[aviation]": r"\quad $\theta$ aviation", "z:C(sector)[cement]": r"\quad $\theta$ cement",
             "z:C(sector)[shipping]": r"\quad $\theta$ shipping", "cost_ebitda": r"Net cost / EBITDA 2030",
             "lev": "Net debt / EBITDA", "growth": "Sales growth fcst", "europe_hq": "European HQ",
             "C(sector, Treatment('aviation'))[T.cement]": "Cement", "C(sector, Treatment('aviation'))[T.shipping]":
             "Shipping", "Intercept": "Constant"}
    models = ["A_controls", "B_climate_var", "C_cost_ebitda", "D_by_sector"]
    lines = []
    for var, label in names.items():
        cells = []
        for m in models:
            x = reg[(reg["model"] == m) & (reg["variable"] == var)]
            if len(x):
                c, se, p = x.iloc[0][["coef", "se_hc3", "p_value"]]
                star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
                cells.append((f"{c:.2f}{star}", f"({se:.2f})"))
            else:
                cells.append(("", ""))
        lines.append(f"{label} & " + " & ".join(c[0] for c in cells) + r" \\")
        lines.append(" & " + " & ".join(c[1] for c in cells) + r" \\[1pt]")
    for stat, fmt in [("N", "{:.0f}"), ("adj_R2", "{:.2f}")]:
        vals = [fmt.format(reg[(reg["model"] == m) & (reg["variable"] == stat)]["coef"].iloc[0]) for m in models]
        lines.append(("Observations" if stat == "N" else r"Adj. $R^2$") + " & " + " & ".join(vals) + r" \\")
    (out / "regression_rows.tex").write_text("\n".join(lines))


def sensitivity_table(sens: pd.DataFrame, out=OUT):
    lab = {"baseline (8%)": "Baseline (r = 8\\%)", "discount 6%": "Discount rate 6\\%",
           "discount 10%": "Discount rate 10\\%"}
    rows = []
    for _, r in sens.iterrows():
        rows.append(f"{lab.get(r['run'], r['run'])} & {r['theta']:.2f} & {r['p_value']:.2f} & "
                    f"{_pct(r['median_cvar_aviation'])} & {_pct(r['median_cvar_cement'])} & "
                    f"{_pct(r['median_cvar_shipping'])} \\\\")
    (out / "sensitivity_rows.tex").write_text("\n".join(rows))


def kappa_table(k: pd.DataFrame, out=OUT):
    lab = {"all": "All firms", "aviation": "Aviation", "cement": "Cement", "shipping": "Shipping"}
    rows = []
    for _, r in k.iterrows():
        suffix = {"2018-2026": " (2018--2026)", "no energy factors": " (no energy factors)"}.get(r["sample"], "")
        name = lab.get(r["term"], r["term"]) + suffix
        p1 = "$<$0.001" if r["p_vs_1"] < 0.001 else f"{r['p_vs_1']:.3f}"
        rows.append(f"{name} & {r['kappa']:.2f} & ({r['se']:.2f}) & {r['p_vs_0']:.2f} & {p1} \\\\")
    (out / "kappa_rows.tex").write_text("\n".join(rows))


def pass_through_table(sector_est: pd.DataFrame, loo: pd.DataFrame, gap: pd.DataFrame, out=OUT):
    """Sector pass-through from the firm-level estimates: literature range, estimate and 90% CI, heterogeneity test,
    estimate without the firm that carries most weight, and the median pricing gap."""
    from .robustness import CI_INFLATION
    lit = {"aviation": "0.7--1 / 0.5--0.9", "cement": "0.2--0.4", "shipping": "0.4--1"}
    lab = {"aviation": "Aviation (P2P / network)", "cement": "Cement", "shipping": "Shipping"}
    est = sector_est[sector_est["variant"] == "all firms"].set_index("sector")
    med = gap.groupby("sector")["pricing_gap"].median()
    rows = []
    for s in ["aviation", "cement", "shipping"]:
        r = est.loc[s]
        half = 1.645 * CI_INFLATION * r["se"]
        top = loo[loo["sector"] == s].sort_values("weight_of_dropped").iloc[-1]
        rows.append(f"{lab[s]} & {lit[s]} & {r['pi']:.2f} & [{r['pi'] - half:.2f}, {r['pi'] + half:.2f}] & "
                    f"{r['Q_p']:.3f} & {top['dropped']} ({100 * top['weight_of_dropped']:.0f}\\%): {top['pi']:.2f} "
                    f"({top['se'] * CI_INFLATION:.2f}) & {_pct(med[s])} \\\\")
    (out / "pass_through_rows.tex").write_text("\n".join(rows))


def cement_gap_table(firms: pd.DataFrame, gap: pd.DataFrame, out=OUT):
    g = gap[gap["sector"] == "cement"].merge(firms[["company", "pi", "pi_se"]], on="company").sort_values("pricing_gap",
                                                                                                    ascending=False)
    rows = []
    for _, r in g.iterrows():
        rows.append(f"{r['company']} & {r['opp_to_mcap']:.2f} & {r['pi']:.2f} & [{r['pi'] - 1.645 * r['pi_se']:.2f}, "
                    f"{r['pi'] + 1.645 * r['pi_se']:.2f}] & {_pct(r['pricing_gap'], 0)} "
                    f"[{_pct(r['pricing_gap_ci90_low'], 0)}, {_pct(r['pricing_gap_ci90_high'], 0)}] \\\\")
    (out / "cement_gap_rows.tex").write_text("\n".join(rows))


def validation_table(val: pd.DataFrame, out=OUT):
    rows = []
    for _, r in val.sort_values("ratio_registry_to_trace").iterrows():
        rows.append(f"{r['company']} & {int(r['trace_plants'])} & {r['trace_t'] / 1e6:.1f} & "
                    f"{r['registry_t'] / 1e6:.1f} & "
                    f"{r['ratio_registry_to_trace']:.2f} \\\\")
    (out / "validation_rows.tex").write_text("\n".join(rows))


def robustness_table(sens: pd.DataFrame, var: pd.DataFrame, out=OUT):
    rows = []
    lab = {"baseline (8%)": "Baseline (r = 8\\%)", "discount 6%": "Discount rate 6\\%",
           "discount 10%": "Discount rate 10\\%"}
    n_base = int(var.iloc[0]["firms_p_stranded_over_half_market"])
    for _, r in sens.iterrows():
        rows.append(f"{lab[r['run']]} & {r['theta']:.2f} ({r['p_value']:.2f}) & {_pct(r['median_cvar_aviation'])} & "
                    f"{_pct(r['median_cvar_cement'])} & {_pct(r['median_cvar_shipping'])} & "
                    f"{n_base if r['run'].startswith('baseline') else '--'} \\\\")
    vl = {"mean price path = futures curve": "Market mean price path = futures curve",
          "pass-through at the market-implied 90% CI (cement, aviation)": "Pass-through at the market-implied value"}
    for _, r in var.iloc[1:].iterrows():
        rows.append(f"{vl[r['variant']]} & -- & {_pct(r['median_cvar_aviation'])} & {_pct(r['median_cvar_cement'])} & "
                    f"{_pct(r['median_cvar_shipping'])} & {int(r['firms_p_stranded_over_half_market'])} \\\\")
    (out / "robustness_rows.tex").write_text("\n".join(rows))


def stranded_credit_table(stage1: pd.DataFrame, n=14, out=OUT):
    """Stranded-asset indicator and credit exposure for the most exposed firms (ranked by P(stranded) at 150 EUR/t)."""
    sc = {"Low (50 EUR/t in 2030)": "lo", "Market": "mk", "High (150 EUR/t in 2030)": "hi"}
    s = stage1[stage1["scenario"].isin(sc)].assign(sc=lambda x: x["scenario"].map(sc))
    p = s.pivot_table(index="company", columns="sc", values="p_stranded_2035")
    yr = s[s["sc"] == "hi"].set_index("company")["stranded_year_p50"]
    lev = s[s["sc"] == "hi"].set_index("company")
    sector = s.drop_duplicates("company").set_index("company")["sector"]
    top = p.sort_values("hi", ascending=False).head(n).index
    rows = []
    for c in top:
        y = "--" if pd.isna(yr[c]) else f"{int(yr[c])}"
        ln, l30 = lev.loc[c, "net_debt_ebitda_now"], lev.loc[c, "net_debt_ebitda_2030_p50"]
        levtxt = "--" if pd.isna(ln) else f"{ln:.1f}x $\\to$ {l30:.1f}x"
        rows.append(f"{c} & {sector[c].capitalize()} & {_pct(p.loc[c, 'lo'], 0)} & {_pct(p.loc[c, 'mk'], 0)} & "
                    f"{_pct(p.loc[c, 'hi'], 0)} & {y} & {levtxt} \\\\")
    (out / "stranded_rows.tex").write_text("\n".join(rows))


def write_all(paths=None):
    """Write every LaTeX row file from the result CSVs of `paths` (config.OutputPaths, reference by default)."""
    paths = paths or C.output_paths()
    tables, out = paths.tables, paths.paper_tables
    out.mkdir(parents=True, exist_ok=True)
    stage1 = pd.read_csv(tables / "stage1_exposure.csv")
    mis = pd.read_csv(tables / "mispricing.csv")
    reg = pd.read_csv(tables / "regressions.csv")
    sens = pd.read_csv(tables / "sensitivity.csv")
    exposure_table(stage1, mis, out=out)
    regression_table(reg, out=out)
    sensitivity_table(sens, out=out)
    kappa_table(pd.read_csv(tables / "carbon_beta_kappa.csv"), out=out)
    stranded_credit_table(stage1, out=out)
    gap = pd.read_csv(tables / "pricing_gap.csv")
    firms = pd.read_csv(tables / "firm_pass_through.csv")
    pass_through_table(pd.read_csv(tables / "pass_through_sector_ivw.csv"),
                       pd.read_csv(tables / "pass_through_leave_one_out.csv"), gap, out=out)
    cement_gap_table(firms, gap, out=out)
    validation_table(pd.read_csv(tables / "cement_climate_trace_check.csv"), out=out)
    robustness_table(sens, pd.read_csv(tables / "robustness_variants.csv"), out=out)
