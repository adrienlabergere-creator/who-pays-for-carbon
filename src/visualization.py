"""Figures for the paper and the slides (PNG, 250 dpi).

Every chart function takes `out_dir` (default results/figures) and draws inside a local matplotlib style
context, so importing this module does not change matplotlib's global settings."""
import functools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import carbon_price as cp
from . import config as C

SECTOR_STYLE = {  # fixed categorical order, with a marker shape so identity is never colour alone
    "aviation": ("#257de0", "o"), "cement": ("#f47230", "s"),
    "shipping": ("#00b894", "^"),
}
SCEN_COLORS = {"Low (50 EUR/t in 2030)": "#00b894", "Central (100 EUR/t in 2030)": "#257de0",
               "High (150 EUR/t in 2030)": "#f47230", "Market": "#666666"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

STYLE = {
    "figure.dpi": 250, "savefig.dpi": 250, "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "font.family": "DejaVu Sans",
}


def _styled(func):
    """Draw with the house style without touching the global matplotlib configuration."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return func(*args, **kwargs)
    return wrapper


def _save(fig, name, out_dir=None):
    out_dir = C.FIGURES if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    finally:
        plt.close(fig)


@_styled
def price_fan(cal, n=5000, out_dir=None):
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    hist = cal["annual"].loc[2013:C.BASE_YEAR]
    ax.plot(hist.index, hist.values, color=INK, lw=2, label="EU ETS price, annual mean (ICAP)")
    for s in cp.scenario_names():
        rng = np.random.default_rng(C.SEED)
        years, p = cp.simulate_paths(s, n, rng, cal)
        lo, med, hi = np.percentile(p, [5, 50, 95], axis=0)
        col = SCEN_COLORS[s]
        ax.plot(years, med, color=col, lw=2, ls="--" if s == "Market" else "-",
                label="Market (EUA futures curve)" if s == "Market" else s)
        if s == "Central (100 EUR/t in 2030)":
            ax.fill_between(years, np.percentile(p, 25, axis=0), np.percentile(p, 75, axis=0), color=col,
                            alpha=0.12, lw=0)
    ax.set_ylabel("EUR per tonne CO2")
    ax.set_ylim(0, 260)
    ax.set_title("EU ETS price: history and scenario medians", loc="left")
    ax.legend(fontsize=5.5, ncol=1, loc="upper left")
    _save(fig, "fig1_price_scenarios", out_dir)


@_styled
def cvar_by_company(stage1: pd.DataFrame, scenario="Market", out_dir=None):
    d = stage1[stage1["scenario"] == scenario].copy()
    d = d[d["company"] != "Jet2"]
    order = [s for s in ["aviation", "cement", "shipping"] if s in set(d["sector"])]
    d["o"] = d["sector"].map({s: i for i, s in enumerate(order)})
    d = d.sort_values(["o", "cvar_p50"], ascending=[False, True])
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    y = np.arange(len(d))
    for s in order:
        m = d["sector"] == s
        col, mk = SECTOR_STYLE[s]
        ax.hlines(y[m], 100 * d.loc[m, "cvar_p5"], 100 * d.loc[m, "cvar_p95"], color=col, lw=1.6, alpha=0.6)
        ax.scatter(100 * d.loc[m, "cvar_p50"], y[m], color=col, marker=mk, s=28, zorder=3, label=s.capitalize(),
                   edgecolor="white", linewidth=0.8)
    ax.set_yticks(y, d["company"], fontsize=6.5)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 300)
    ax.set_xticks([0, 1, 5, 10, 20, 50, 100, 200], ["0", "1", "5", "10", "20", "50", "100", "200"])
    ax.set_xlabel("Climate VaR: PV of net carbon costs, % of enterprise value (median and 90% interval)")
    ax.set_title("Climate VaR by company, Market price scenario", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, "fig2_climate_var", out_dir)


@_styled
def scenario_bars(stage1: pd.DataFrame, out_dir=None):
    d = stage1[stage1["company"] != "Jet2"]
    scen = list(C.PRICE_SCENARIOS)
    piv = d[d["scenario"].isin(scen)].groupby(["sector", "scenario"])["cvar_p50"].median().unstack()[scen]
    piv = piv.loc[["aviation", "cement", "shipping"]] * 100
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    w = 0.26
    x = np.arange(len(piv))
    for i, s in enumerate(scen):
        bars = ax.bar(x + (i - 1) * w, piv[s], width=w - 0.02, color=SCEN_COLORS[s], label=s)
        for b, v in zip(bars, piv[s], strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=5.2, color=INK)
    ax.set_xticks(x, [s.capitalize() for s in piv.index], fontsize=6.5)
    ax.set_ylabel("Median company Climate VaR, % of EV")
    ax.set_title("Climate VaR by carbon-price scenario", loc="left")
    ax.legend(fontsize=5.5)
    _save(fig, "fig3_scenarios", out_dir)


@_styled
def pricing_test(d: pd.DataFrame, mis: pd.DataFrame, theta: float, out_dir=None):
    t = mis.set_index("company")
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    x = -t["carbon_adjustment"]          # z - sector mean of z (negative = more carbon cost than peers)
    yv = t["residual_controls"]
    for s, (col, mk) in SECTOR_STYLE.items():
        m = t["sector"] == s
        if not m.any():
            continue
        ax.scatter(100 * x[m], 100 * yv[m], color=col, marker=mk, s=30, label=s.capitalize(),
                   edgecolor="white", linewidth=0.8, zorder=3)
    xs = np.linspace(100 * x.min() - 2, 100 * x.max() + 2, 10)
    ax.plot(xs, xs, color=INK, lw=1.2, ls="--", label="Full pricing (slope 1)")
    ax.plot(xs, theta * xs, color="#ec4647", lw=1.6, label=f"Estimated slope {theta:.2f}")
    for c in ["Ryanair", "easyJet", "Norwegian", "Finnair", "Buzzi", "Holcim", "Air France-KLM", "DFDS"]:
        if c in t.index:
            ax.annotate(c, (100 * x[c], 100 * yv[c]), fontsize=5.2, color=MUTED, xytext=(3, 3),
                        textcoords="offset points")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("-log(1 + Climate VaR) minus sector mean (x100)")
    ax.set_ylabel("Valuation residual (log pts x100)")
    ax.set_title("Is the carbon bill in the multiple?", loc="left")
    ax.legend(fontsize=5.2, loc="upper left", ncol=1, framealpha=0.9, frameon=True, edgecolor="white")
    _save(fig, "fig4_pricing_test", out_dir)


@_styled
def mispricing_chart(mis: pd.DataFrame, out_dir=None):
    d = mis[mis["sector"].isin(["aviation", "cement"])].sort_values(["sector", "ms_p50"])
    fig, ax = plt.subplots(figsize=(3.45, 3.3))
    y = np.arange(len(d))
    for i, (_, r) in enumerate(d.iterrows()):
        col, mk = SECTOR_STYLE[r["sector"]]
        ax.hlines(i, 100 * r["ms_p5"], 100 * r["ms_p95"], color=col, lw=1.6, alpha=0.6)
        ax.scatter(100 * r["ms_p50"], i, color=col, marker=mk, s=30, zorder=3, edgecolor="white", linewidth=0.8)
        if r["signal"] != "neutral":
            ax.text(100 * r["ms_p95"] + 3, i, r["signal"].upper(), va="center", fontsize=5.5, color=INK,
                    fontweight="bold")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, d["company"] + " (" + d["sector"].str[:3] + ")", fontsize=6)
    ax.set_xlabel("Score, log pts x100 (median, 90% interval); > 0 = rich")
    ax.set_title("Mispricing score, aviation and cement", loc="left")
    _save(fig, "fig5_mispricing", out_dir)


@_styled
def theta_hist(boot: np.ndarray, mc: np.ndarray, out_dir=None):
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    bins = np.linspace(-2, 3, 41)
    ax.hist(boot, bins=bins, color="#257de0", alpha=0.55, label="Bootstrap (sampling uncertainty)")
    ax.hist(mc, bins=bins, color="#f47230", alpha=0.55, label="Monte Carlo (exposure uncertainty)")
    ax.axvline(0, color=MUTED, lw=1, ls=":")
    ax.axvline(1, color=INK, lw=1, ls="--")
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.45)
    ax.text(-0.07, top * 0.75, "no pricing", fontsize=5.5, color=MUTED, ha="right", rotation=90)
    ax.text(1.07, top * 0.75, "full pricing", fontsize=5.5, color=INK, ha="left", rotation=90)
    ax.set_xlabel("theta: share of the carbon bill reflected in EV/EBITDA")
    ax.set_ylabel("Count")
    ax.set_title("Uncertainty on the pricing coefficient", loc="left")
    ax.legend(fontsize=5.5, loc="upper right", ncol=1)
    _save(fig, "fig6_theta", out_dir)


@_styled
def carbon_beta_chart(betas: pd.DataFrame, kappa: float, kappa_se: float, out_dir=None):
    d = betas.dropna(subset=["predicted_carbon_beta"])
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    for s, (col, mk) in SECTOR_STYLE.items():
        m = d["sector"] == s
        ax.errorbar(d.loc[m, "predicted_carbon_beta"], d.loc[m, "carbon_beta"], yerr=1.645 * d.loc[m, "carbon_beta_se"],
                    fmt=mk, color=col, ms=4, mec="white", mew=0.6, elinewidth=0.6, alpha=0.9, label=s.capitalize())
    xs = np.linspace(d["predicted_carbon_beta"].min() - 0.05, 0.05, 10)
    ax.plot(xs, xs, color=INK, lw=1.1, ls="--", label="Full pricing (slope 1)")
    ax.plot(xs, kappa * xs, color="#ec4647", lw=1.5, label=f"Pooled estimate {kappa:.2f} ({kappa_se:.2f})")
    ax.axhline(0, color=MUTED, lw=0.6)
    for c in ["Wizz Air", "Norwegian", "Air France-KLM", "DFDS", "Buzzi"]:
        r = d[d["company"] == c]
        if len(r):
            ax.annotate(c, (r["predicted_carbon_beta"].iat[0], r["carbon_beta"].iat[0]), fontsize=5.2, color=MUTED,
                        xytext=(3, 4), textcoords="offset points")
    ax.set_xlabel("Predicted carbon beta: -PV of net allowance costs / market cap")
    ax.set_ylabel("Estimated carbon beta (90% CI)")
    ax.set_title("Do shares move with the EUA price?", loc="left")
    ax.legend(fontsize=5, loc="lower right", frameon=True, framealpha=0.9, edgecolor="white")
    _save(fig, "fig7_carbon_beta", out_dir)


@_styled
def long_short_chart(series: pd.DataFrame, out_dir=None):
    """Cumulative log return of the sector-neutral high-minus-low exposure portfolio, next to the EUA price."""
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    cum = series[["hml", "reua"]].cumsum()
    ax.plot(cum.index, 100 * cum["reua"], color=MUTED, lw=1.2, label="EUA future (cumulative log change)")
    ax.plot(cum.index, 100 * cum["hml"], color="#ec4647", lw=1.6, label="High minus low Climate VaR, sector-neutral")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylabel("Cumulative log return (%)")
    ax.set_title("High- vs low-exposure firms, 2021-2026", loc="left")
    ax.legend(fontsize=5.2, loc="upper left", frameon=True, framealpha=0.9, edgecolor="white")
    _save(fig, "fig8_long_short", out_dir)


@_styled
def pricing_gap_chart(gap: pd.DataFrame, out_dir=None):
    """Share of market value the market adds back relative to the literature pass-through (median and 90% CI)."""
    d = gap[gap["sector"].isin(["aviation", "cement", "shipping"]) & (gap["company"] != "Jet2")].copy()
    d["company"] = d["company"].replace({"d'Amico International Shipping": "d'Amico",
                                         "Wallenius Wilhelmsen": "Wallenius Wilh."})
    order = {"shipping": 0, "aviation": 1, "cement": 2}
    d = d.assign(o=d["sector"].map(order)).sort_values(["o", "pricing_gap"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.45, 3.6))
    for i, r in d.iterrows():
        col, mk = SECTOR_STYLE[r["sector"]]
        ax.hlines(i, 100 * r["pricing_gap_ci90_low"], 100 * r["pricing_gap_ci90_high"], color=col, lw=1.6, alpha=0.6)
        ax.scatter(100 * r["pricing_gap"], i, color=col, marker=mk, s=30, zorder=3, edgecolor="white", linewidth=0.8,
                   label=r["sector"].capitalize() if i == d.index[d["sector"] == r["sector"]][0] else None)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["company"], fontsize=5.2)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Pricing gap, % of market cap (implied minus literature pass-through)")
    ax.set_title("Value the market adds back through pass-through", loc="left")
    ax.legend(fontsize=5.5, loc="lower right", frameon=True, framealpha=0.9, edgecolor="white")
    _save(fig, "fig9_pricing_gap", out_dir)

@_styled
def firm_pass_through_chart(firms: pd.DataFrame, sector_est: pd.DataFrame, out_dir=None):
    """Firm-level market-implied pass-through (90% CI, axis clipped at -0.5 / 3): who carries each sector estimate."""
    d = firms.assign(o=firms["sector"].map({"aviation": 0, "cement": 1, "shipping": 2})) \
        .sort_values(["o", "weight_in_sector"], ascending=[True, False]).reset_index(drop=True)
    d["company"] = d["company"].replace({"d'Amico International Shipping": "d'Amico",
                                         "Wallenius Wilhelmsen": "Wallenius Wilh."})
    fig, ax = plt.subplots(figsize=(3.45, 3.9))
    for i, r in d.iterrows():
        col, mk = SECTOR_STYLE[r["sector"]]
        lo, hi = r["pi"] - 1.645 * r["pi_se"], r["pi"] + 1.645 * r["pi_se"]
        ax.hlines(i, max(lo, -0.5), min(hi, 3.0), color=col, lw=1.4, alpha=0.6)
        ax.scatter(min(max(r["pi"], -0.5), 3.0), i, color=col, marker=mk, s=12 + 160 * r["weight_in_sector"],
                   zorder=3, edgecolor="white", linewidth=0.6)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["company"], fontsize=5.2)
    ax.invert_yaxis()
    ax.axvspan(0.2, 0.4, color="#f47230", alpha=0.10, lw=0)
    ax.axvline(1, color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(-0.5, 3.0)
    ax.set_xlabel("Firm-level implied pass-through (marker size = weight)")
    ax.set_title("Who carries the sector estimates", loc="left")
    _save(fig, "fig10_firm_pass_through", out_dir)
