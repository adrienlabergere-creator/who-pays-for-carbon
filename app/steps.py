"""The pages of the app. Every number shown comes from results/ (or from src/config.py for the model
assumptions); the text around it only explains how to read it."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import results as R
from app.theme import (
    ACCENT,
    INK,
    MUTED,
    SECTOR_COLORS,
    SECTOR_ORDER,
    chip,
    figcap,
    glossary_html,
    num,
    pct,
    sector_label,
)
from src import config as C

REPO = "https://github.com/adrienlabergere-creator/who-pays-for-carbon"
PAPER_URL = REPO + "/blob/main/paper/main.pdf"
AUTHORS = "Adrien Labergere · Oscar Moulet · Lucas Magret Delord · Louis Bettelli"
EXCLUDED = list(C.EXCLUDE_FROM_REGRESSION)


# ---------------------------------------------------------------- cached access (the key includes the file version)
@st.cache_data(show_spinner=False)
def _table(name: str, _version: tuple[int, int]) -> pd.DataFrame:
    return R.read_table(name)


@st.cache_data(show_spinner=False)
def _summary(_version: tuple[int, int]) -> dict:
    return R.read_summary()


def table(name: str) -> pd.DataFrame | None:
    """The table, or None after showing a clear message if it is missing or invalid."""
    try:
        return _table(name, R.file_version(R.SPECS[name].path))
    except R.ResultError as err:
        st.error(f"Data unavailable: {err}. This part is not shown.")
        return None


def summary() -> dict | None:
    try:
        return _summary(R.file_version(R.SUMMARY))
    except R.ResultError as err:
        st.error(f"Data unavailable: {err}.")
        return None


def _plot(fig: go.Figure, height: int = 420) -> None:
    title = fig.layout.title.text
    if title:  # shown above the chart, so it never collides with the legend on narrow screens
        st.markdown(f"##### {title}")
        fig.update_layout(title=None)
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="white",
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=INK),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(gridcolor="#eeeeee", zerolinecolor="#bbbbbb")
    fig.update_yaxes(gridcolor="#eeeeee", zerolinecolor="#bbbbbb")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def _header(kicker: str, title: str) -> None:
    st.markdown(f'<div class="pagehead"><div class="kicker">{kicker}</div></div>', unsafe_allow_html=True)
    st.title(title)


def _market_median(stage1: pd.DataFrame, scenario="Market") -> pd.Series:
    """Median Climate VaR by sector, without the firms excluded from the regression (as in the paper)."""
    d = stage1[(stage1["scenario"] == scenario) & ~stage1["company"].isin(EXCLUDED)]
    return d.groupby("sector")["cvar_p50"].median()


LIT_RANGES = {
    "aviation": [("point-to-point", C.PASS_THROUGH["aviation"]), ("network", C.PASS_THROUGH["aviation_network"])],
    "cement": [("", C.PASS_THROUGH["cement"])],
    "shipping": [(k.split("_")[1], v) for k, v in C.PASS_THROUGH.items() if k.startswith("shipping_")],
}


def _pass_through_figure(pt: pd.DataFrame, sectors=None, title: str | None = None, height: int = 300) -> None:
    """Implied pass-through by sector (point and 90% CI) against the range measured in ex-post studies."""
    p = pt[pt["sector"].isin(sectors or SECTOR_ORDER)].set_index("sector")
    fig = go.Figure()
    for s in [x for x in SECTOR_ORDER if x in p.index]:
        lo = min(r[0] for _, r in LIT_RANGES[s])
        hi = max(r[1] for _, r in LIT_RANGES[s])
        fig.add_shape(
            type="line",
            x0=lo,
            x1=hi,
            y0=sector_label(s),
            y1=sector_label(s),
            line=dict(width=16, color="rgba(95,100,107,0.22)"),
            xref="x",
            yref="y",
        )
        fig.add_scatter(
            x=[p.loc[s, "implied_pass_through"]],
            y=[sector_label(s)],
            mode="markers+text",
            text=[pct(p.loc[s, "implied_pass_through"], 0)],
            textposition="bottom center",
            textfont=dict(color=SECTOR_COLORS[s], size=14),
            marker=dict(color=SECTOR_COLORS[s], size=14, symbol="diamond", line=dict(color="white", width=1)),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[p.loc[s, "ci90_high"] - p.loc[s, "implied_pass_through"]],
                arrayminus=[p.loc[s, "implied_pass_through"] - p.loc[s, "ci90_low"]],
                color=SECTOR_COLORS[s],
                thickness=2.5,
            ),
            name=f"{sector_label(s)}, implied by share prices",
            hovertemplate="implied pass-through %{x:.2f}<extra></extra>",
            showlegend=False,
        )
    fig.add_scatter(
        x=[None], y=[None], mode="lines", line=dict(color="rgba(95,100,107,0.35)", width=10), name="Ex-post studies"
    )
    fig.add_scatter(
        x=[None],
        y=[None],
        mode="markers",
        marker=dict(color=MUTED, symbol="diamond", size=11),
        name="Implied by share prices (90% CI)",
    )
    fig.add_vline(x=1, line_color=INK, line_width=1, line_dash="dot")
    fig.update_layout(
        title=title,
        xaxis=dict(range=[0, 1.25], tickformat=".0%", title="share of the carbon cost paid by customers"),
        yaxis=dict(categoryorder="array", categoryarray=[sector_label(s) for s in reversed(SECTOR_ORDER)]),
    )
    _plot(fig, height=height)


# ---------------------------------------------------------------- 1. overview
GLOSSARY = [
    (
        "EU ETS and allowance (EUA)",
        "The European carbon market. One allowance gives the right to emit one tonne of CO2; its price is set "
        "by the market.",
    ),
    (
        "Free allocation",
        "Some allowances are given for free to sectors such as cement. The free share falls as the Carbon "
        "Border Adjustment Mechanism (CBAM) phases in.",
    ),
    (
        "Pass-through",
        "The share of the carbon cost a firm recovers from its customers. At 100% customers pay everything; "
        "at 0% shareholders do.",
    ),
    (
        "Climate VaR",
        "Present value of future net carbon costs divided by enterprise value: the share of value that "
        "would disappear if the market counted the whole cost.",
    ),
    (
        "Carbon beta",
        "How much a stock moves when the EUA price moves 1%, once the equity market and energy prices are "
        "taken into account.",
    ),
    (
        "Pricing gap",
        "The share of market value that rests on a pass-through above what studies measured on real prices.",
    ),
]


def step_overview() -> None:
    who = "".join(f"<span>{a}</span>" for a in AUTHORS.split(" · "))
    with st.container(key="hero"):
        st.markdown(
            '<div class="kicker">Research project · Climate Risks · AIDAMS, CentraleSupélec – ESSEC · December 2026'
            "</div>",
            unsafe_allow_html=True,
        )
        st.title("Who pays for carbon?")
        st.markdown(
            '<div class="sub">Climate exposure and market-implied pass-through in European hard-to-abate '
            f'sectors</div><div class="who">{who}</div>',
            unsafe_allow_html=True,
        )
    _, c1, c2, _ = st.columns([1, 1, 1, 1])
    pdf = R.PAPER_PDF if R.PAPER_PDF.exists() else None
    if pdf is not None:
        c1.download_button(
            "Paper (PDF)",
            _pdf_bytes(str(pdf), R.file_version(pdf)),
            file_name="who-pays-for-carbon.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
            key="pdf_top",
        )
    c2.link_button("Code and data", REPO, width="stretch")

    pt = table("pass_through")
    stage1 = table("stage1")
    tldr = (
        "<b>TL;DR.</b> We price EU and UK carbon rules for 28 listed airlines, cement producers and shipping "
        "companies, then infer from weekly returns how much of that cost investors expect firms to pass on to "
        "their customers."
    )
    if pt is not None and {"aviation", "cement"} <= set(pt["sector"]):
        p = pt.set_index("sector")
        tldr += (
            f" Share prices imply a pass-through of {pct(p.loc['aviation', 'implied_pass_through'], 0)} for "
            f"airlines and {pct(p.loc['cement', 'implied_pass_through'], 0)} for cement, against "
            f"{pct(C.PASS_THROUGH['cement'][0], 0)}–{pct(C.PASS_THROUGH['cement'][1], 0)} measured on cement "
            "prices."
        )
    st.markdown(f'<div class="tldr">{tldr}</div>', unsafe_allow_html=True)

    if pt is not None:
        _pass_through_figure(pt, title="Who pays the carbon bill?", height=300)
        st.markdown(
            figcap(
                1,
                "Pass-through of carbon costs to customers, by sector. Grey: range measured on ticket, freight "
                "and cement prices in ex-post studies. Diamond: level implied by share prices, with its 90% "
                f"confidence interval ({int(pt['weeks'].max())} weekly returns). The dotted line marks 100%.",
            ),
            unsafe_allow_html=True,
        )

    cols = st.columns(4)
    uni = table("universe")
    if uni is not None:
        cols[0].metric("Listed companies", len(uni))
    if stage1 is not None:
        med = _market_median(stage1)
        for col, s in zip(cols[1:], SECTOR_ORDER, strict=True):
            if s in med:
                col.metric(f"Median Climate VaR, {sector_label(s).lower()}", pct(med[s]))
    if stage1 is not None:
        st.caption(
            "Climate VaR: futures-curve price scenario, share of enterprise value; "
            + ", ".join(EXCLUDED)
            + " excluded (customer prepayments distort its enterprise value)."
        )

    st.subheader("Abstract")
    st.markdown(
        "From 2026, European airlines, shipping companies and cement producers pay for more of their CO2 "
        "emissions. We estimate what this costs 28 listed companies and ask who investors expect to pay: the "
        "companies' shareholders, or their customers through higher prices. Using the official emissions "
        "registries and Bloomberg market data, we simulate each firm's carbon cost to 2035 under carbon prices "
        "of 50 to 150 EUR/t. We then look at how share prices move with the carbon price, and infer the "
        "pass-through that investors assume. Carmakers, in our project proposal, were left out: their CO2 "
        "fines do not depend on the carbon price."
    )
    if uni is not None:
        counts = uni["sector"].value_counts()
        st.markdown(
            "".join(chip(s, f"{sector_label(s)} · {counts.get(s, 0)} companies") for s in SECTOR_ORDER if s in counts),
            unsafe_allow_html=True,
        )
    st.subheader("Key terms")
    st.markdown(glossary_html(GLOSSARY), unsafe_allow_html=True)


# ---------------------------------------------------------------- 2. the data
SOURCES = [
    # (source, content, status, file or folder checked)
    (
        "EU Union Registry (European Commission)",
        "Verified emissions and free allocation by installation, aircraft operator and shipping company, 2021-2025",
        "Public, in the repository",
        "verified_emissions_2025_en.xlsx",
    ),
    (
        "EU Union Registry, compliance file",
        "Phase-4 totals, used to complete late 2025 reports",
        "Public, in the repository",
        "compliance_2025_code_en.xlsx",
    ),
    (
        "UK ETS Registry",
        "UK emissions and free allocation (UK flights, UK cement plants)",
        "Public, in the repository",
        "uk_ets_compliance_2026.xlsx",
    ),
    ("ICAP Allowance Price Explorer", "Daily EUA prices", "Public, in the repository", "icap-graph-price-data-*.csv"),
    (
        "Climate TRACE",
        "European cement plants and their owners, for a cross-check",
        "Public, in the repository",
        "climatetrace_cement_europe.tsv",
    ),
    (
        "Bloomberg",
        "Multiples, EBITDA forecasts, net debt, market cap; weekly returns in EUR 2018-2026",
        "Licensed, not in the public repository",
        C.BLOOMBERG_FILE,
    ),
    (
        "TPI Centre (LSE)",
        "Company carbon-intensity targets (robustness test)",
        "Terms of use, not in the repository",
        "tpi",
    ),
]


def step_data() -> None:
    _header("Section 2", "Data")
    st.markdown(
        '<p class="lead">Exposure is built from verified, regulated emissions rather than self-reported totals '
        "or ESG scores. Emissions come from the public carbon-market registries; market data come from "
        "Bloomberg and are licensed, so only derived results are published. This app reads those results and "
        "never the raw licensed files.</p>",
        unsafe_allow_html=True,
    )
    rows = [{"Source": s, "Content": c, "Status": lic} for s, c, lic, _ in SOURCES]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    comp = table("companies")
    cov = table("coverage")
    fig_n = 2
    if comp is not None:
        st.subheader(f"The {len(comp)} companies")
        d = comp.copy()
        d["uk_e2025_t"] = d["uk_e2025_t"].fillna(0.0)
        d["total_mt"] = (d["e2025_t"] + d["uk_e2025_t"]) / 1e6
        d = d.sort_values(["sector", "total_mt"], ascending=[True, True])
        fig = go.Figure()
        for s in SECTOR_ORDER:
            g = d[d["sector"] == s]
            if g.empty:
                continue
            fig.add_bar(
                y=g["company"],
                x=g["e2025_t"] / 1e6,
                orientation="h",
                name=f"{sector_label(s)} (EU ETS)",
                marker_color=SECTOR_COLORS[s],
                hovertemplate="%{y}<br>EU ETS 2025: %{x:.2f} Mt CO2<extra></extra>",
            )
            fig.add_bar(
                y=g["company"],
                x=g["uk_e2025_t"] / 1e6,
                orientation="h",
                name=f"{sector_label(s)} (UK ETS)",
                marker_color=SECTOR_COLORS[s],
                marker_opacity=0.45,
                hovertemplate="%{y}<br>UK ETS 2025: %{x:.2f} Mt CO2<extra></extra>",
            )
        fig.update_layout(barmode="stack", xaxis_title="verified emissions 2025 (Mt CO2)")
        _plot(fig, height=max(420, 22 * len(d)))
        st.markdown(
            figcap(
                fig_n,
                "Emissions covered by a carbon market in 2025, by company: EU ETS (solid) and UK ETS "
                "(light). Registry accounts are mapped plant by plant to listed groups.",
            ),
            unsafe_allow_html=True,
        )
        with st.expander("Emissions table"):
            show = d[
                ["company", "sector", "hq_country", "e2025_t", "uk_e2025_t", "free_alloc_ratio_2025", "n_accounts"]
            ].rename(
                columns={
                    "company": "Company",
                    "sector": "Sector",
                    "hq_country": "HQ",
                    "e2025_t": "EU ETS 2025 (t CO2)",
                    "uk_e2025_t": "UK ETS 2025 (t CO2)",
                    "free_alloc_ratio_2025": "Free allocation share (EU)",
                    "n_accounts": "Registry accounts",
                }
            )
            show["Sector"] = show["Sector"].map(sector_label)
            st.dataframe(
                show,
                hide_index=True,
                width="stretch",
                column_config={
                    "Free allocation share (EU)": st.column_config.NumberColumn(format="%.2f"),
                    "EU ETS 2025 (t CO2)": st.column_config.NumberColumn(format="%.0f"),
                    "UK ETS 2025 (t CO2)": st.column_config.NumberColumn(format="%.0f"),
                },
            )

    if cov is not None:
        st.subheader("Coverage")
        st.markdown("Share of each sector's 2025 EU ETS emissions that our sample covers:")
        ordered = cov.set_index("sector").loc[[s for s in SECTOR_ORDER if s in set(cov["sector"])]].reset_index()
        cols = st.columns(len(ordered))
        for col, (_, r) in zip(cols, ordered.iterrows(), strict=True):
            col.metric(
                sector_label(r["sector"]),
                pct(r["coverage"], 0),
                help=f"{num(r['universe_t'] / 1e6, 1)} Mt of {num(r['eu_total_t'] / 1e6, 1)} Mt in 2025",
            )

    st.subheader("Data caveats")
    items = []
    if cov is not None and "shipping" in set(cov["sector"]):
        ship = float(cov.set_index("sector").loc["shipping", "coverage"])
        items.append(
            f"Shipping coverage is {pct(ship, 0)}: the largest maritime emitters are unlisted or not European."
        )
    items.append(
        "The April 2026 registry extract was incomplete for 2025; 2025 emissions are recovered from the "
        "cumulative phase-4 totals published in October."
    )
    items.append(
        "Registry accounts are mapped to listed groups by name rules (data/mappings/operator_to_company.csv); "
        "cement owners were checked against Climate TRACE and three mapping errors were corrected."
    )
    for comp_name, reason in C.EXCLUDE_FROM_REGRESSION.items():
        items.append(f"{comp_name} is excluded from valuation statistics: {reason}.")
    items.append(
        f"Market data are a snapshot ({C.BLOOMBERG_FILE}): EBITDA and enterprise value are held fixed in the "
        "simulations."
    )
    st.markdown("\n".join(f"- {i}" for i in items))
    with st.expander("Result files read by this app"):
        st.dataframe(R.status(), hide_index=True, width="stretch")


# ---------------------------------------------------------------- 3. the method
PIPELINE_STEPS = [
    ("1. Data", "EU and UK ETS registries, Bloomberg, ICAP prices"),
    ("2. Carbon price", "{n_scen} scenarios, log-normal random walk"),
    ("3. Simulation", "{n_sims} Monte Carlo draws of the net cost 2026-2035"),
    ("4. Exposure", "Climate VaR, cost / EBITDA, stranding, leverage"),
    ("5. Market tests", "multiples, carbon beta, implied pass-through"),
]


def _pipeline_html(n_scen, n_sims) -> str:
    """Pipeline diagram as HTML boxes that wrap on small screens."""
    boxes = []
    for i, (name, text) in enumerate(PIPELINE_STEPS):
        cls = "pipe-box last" if i == len(PIPELINE_STEPS) - 1 else "pipe-box"
        boxes.append(f'<div class="{cls}"><b>{name}</b><br>{text.format(n_scen=n_scen, n_sims=n_sims)}</div>')
    return '<div class="pipe">' + '<div class="pipe-arrow">→</div>'.join(boxes) + "</div>"


def step_method() -> None:
    _header("Section 3", "Method")
    stage1 = table("stage1")
    summ = summary()
    n_scen = stage1["scenario"].nunique() if stage1 is not None else "?"
    n_sims = (summ or {}).get("run", {}).get("n_sims", C.N_SIMS)
    st.markdown(
        '<p class="lead">Two steps: price each firm\'s carbon bill, then read from share prices what the market '
        "assumes about who pays it. The whole pipeline runs with one command (python main.py) and a fixed "
        "seed, so the same inputs give the same numbers.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(_pipeline_html(n_scen, f"{n_sims:,}"), unsafe_allow_html=True)

    sc = ", ".join(R.scenario_label(s) for s in R.scenario_order(stage1["scenario"])) if stage1 is not None else ""
    st.subheader("3.1 Carbon price")
    st.latex(r"P_t=\bar P_t\,e^{W_t}")
    txt = (
        f"Scenarios: {sc}. The futures-curve scenario follows the EUA futures; the others move linearly to "
        f"their 2030 price, then grow {pct(C.POST_2030_PRICE_GROWTH, 0)} a year. Around each path, W adds a "
        "Gaussian shock each year, so uncertainty widens with the horizon."
    )
    if summ is not None:
        txt += f" Annual volatility: {pct(summ['price_sigma'])}, from 52-week changes of the EUA future."
    st.markdown(txt)

    st.subheader("3.2 Net carbon cost and Climate VaR")
    st.latex(
        r"c_{it}=\underbrace{s_{it}\,E_{it}P_t}_{\text{allowances bought}}-\;\pi_i\underbrace{E_{it}P_t}"
        r"_{\text{opportunity cost}}+\;(1-\pi_i)\,O_{it}\qquad(1)"
    )
    st.markdown(
        "E is verified emissions, s the share not covered by free allocation, P the allowance price, O the "
        "cost of fuel mandates (SAF, FuelEU) and π the pass-through. Firms price every allowance they use, free "
        "ones included, since those could be sold: a negative cost is a windfall."
    )
    st.latex(
        r"\mathrm{CVaR}_i=\frac{1}{V_i}\Big[\sum_{t=2026}^{2035}\frac{c_{it}}{(1+r)^{t-2025}}+"
        r"\frac{c_{i,2035}(1-d_i)}{(r+d_i)(1+r)^{10}}\Big]\qquad(2)"
    )
    st.markdown(
        f"V is enterprise value, r = {pct(C.DISCOUNT_RATE, 0)} (tested at {pct(C.DISCOUNT_RATE_RANGE[0], 0)} "
        f"and {pct(C.DISCOUNT_RATE_RANGE[1], 0)}) and d the yearly emission decline. A firm is stranded in a "
        f"year when its net carbon cost exceeds {pct(C.STRANDED_THRESHOLD, 0)} of EBITDA. Pass-through is "
        "drawn uniformly in the ranges measured by ex-post studies:"
    )
    rows = [{"Group": k.replace("_", " "), "Low": lo, "High": hi} for k, (lo, hi) in C.PASS_THROUGH.items()]
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={c: st.column_config.NumberColumn(format="percent") for c in ("Low", "High")},
    )

    st.subheader("3.3 Market-implied pass-through")
    st.latex(
        r"r_{it}+\frac{PV^{paid}_i}{MC_i}\,r^{EUA}_t=a_i+b_i\,r^m_t+\gamma_i'f_t+\pi_s\,"
        r"\frac{PV^{opp}_i}{MC_i}\,r^{EUA}_t+e_{it}\qquad(3)"
    )
    st.markdown(
        "If share prices reflect the bill, a 1% rise in the EUA price changes equity value by "
        "−(PV of allowances to buy − π × PV of all allowances used) / market cap. The first term comes from the "
        "cost model, so the only unknown is π. We estimate it sector by sector on weekly returns, controlling "
        "for the equity market and oil and gas prices (f). The **pricing gap** "
        "G = (π̂ − π from studies) × PV of all allowances used / market cap is the share of market value "
        "resting on pass-through above the evidence. A single coefficient κ across firms equals 1 if share "
        "prices react to carbon as the cost model predicts, and 0 if they ignore it."
    )


# ---------------------------------------------------------------- 4. exposure
def _filters(stage1: pd.DataFrame):
    sectors_avail = [s for s in SECTOR_ORDER if s in set(stage1["sector"])]
    scenarios = R.scenario_order(stage1["scenario"])
    c1, c2, c3 = st.columns([2, 2, 1.4])
    with c1:
        sectors = st.multiselect(
            "Sectors", sectors_avail, default=sectors_avail, format_func=sector_label, key="f_sectors"
        )
    comp_opts = sorted(stage1.loc[stage1["sector"].isin(sectors), "company"].unique())
    with c2:
        companies = st.multiselect("Companies (empty = all)", comp_opts, key="f_companies", placeholder="All companies")
    with c3:
        scenario = st.selectbox("Carbon price scenario", scenarios, format_func=R.scenario_label, key="f_scenario")
    return sectors, [c for c in companies if c in comp_opts], scenario


def _interval_chart(d: pd.DataFrame, mid: str, lo: str, hi: str, xlabel: str, title: str | None = None) -> None:
    d = d.assign(o=d["sector"].map({s: i for i, s in enumerate(SECTOR_ORDER)})).sort_values(
        ["o", mid], ascending=[False, True]
    )
    fig = go.Figure()
    for s in SECTOR_ORDER:
        g = d[d["sector"] == s]
        if g.empty:
            continue
        fig.add_scatter(
            x=100 * g[mid],
            y=g["company"],
            mode="markers",
            name=sector_label(s),
            marker=dict(color=SECTOR_COLORS[s], size=10, line=dict(color="white", width=1)),
            error_x=dict(
                type="data",
                symmetric=False,
                array=100 * (g[hi] - g[mid]),
                arrayminus=100 * (g[mid] - g[lo]),
                color=SECTOR_COLORS[s],
                thickness=2,
            ),
            hovertemplate="%{y}<br>median %{x:.1f}%<extra></extra>",
        )
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_layout(
        title=title, xaxis_title=xlabel, yaxis=dict(categoryorder="array", categoryarray=list(d["company"]))
    )
    _plot(fig, height=max(380, 26 * len(d) + 120))


def step_exposure() -> None:
    _header("Section 4.1", "Exposure by company and scenario")
    stage1 = table("stage1")
    if stage1 is None:
        return
    stage1 = stage1[~stage1["company"].isin(EXCLUDED)]
    sectors, companies, scenario = _filters(stage1)
    st.caption(
        "Only the simulated scenarios are offered; nothing is interpolated. "
        + ", ".join(EXCLUDED)
        + " is not shown, as in the paper: its enterprise value is not comparable."
    )
    if not sectors:
        st.info("Choose at least one sector.")
        return
    sel = R.filter_exposure(stage1, sectors, companies or None, scenario)
    all_sc = R.filter_exposure(stage1, sectors, companies or None)
    if sel.empty:
        st.info("No company matches these filters.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Companies", sel["company"].nunique())
    m2.metric("Median Climate VaR", pct(sel["cvar_p50"].median()), help="Median of the company medians, % of EV")
    m3.metric("Net cost / EBITDA 2030", pct(sel["cost_ebitda_p50"].median()), help="Median of the selection")
    m4.metric(
        "Stranding risk > 50%",
        int((sel["p_stranded_2035"] > 0.5).sum()),
        help=f"Companies whose probability that the net cost exceeds {pct(C.STRANDED_THRESHOLD, 0)} of EBITDA "
        "in a year before 2035 is above 50%",
    )

    t1, t2, t3, t4 = st.tabs(["Climate VaR", "Scenarios", "Stranding and credit", "Table and export"])
    with t1:
        _interval_chart(
            sel, "cvar_p50", "cvar_p5", "cvar_p95", "% of enterprise value (median and 5th-95th percentile)"
        )
        st.markdown(
            figcap(
                3,
                f"Climate VaR by company, {R.scenario_label(scenario)}: median of the Monte Carlo draws (dot) and "
                "5th to 95th percentile (line). The interval reflects the simulated assumptions (price, "
                "emissions, pass-through), not a statistical estimation error; values below zero are windfalls.",
            ),
            unsafe_allow_html=True,
        )
        _interval_chart(
            sel, "cost_ebitda_p50", "cost_ebitda_p5", "cost_ebitda_p95", "% of forecast EBITDA (median and 5th-95th)"
        )
        st.markdown(figcap(4, "Net carbon cost in 2030 as a share of forecast EBITDA."), unsafe_allow_html=True)
    with t2:
        order = R.scenario_order(all_sc["scenario"])
        piv = all_sc.pivot_table(index="company", columns="scenario", values="cvar_p50")[order]
        sector_of = all_sc.drop_duplicates("company").set_index("company")["sector"]
        piv = piv.loc[sorted(piv.index, key=lambda c: (SECTOR_ORDER.index(sector_of[c]), c))]
        fig = go.Figure()
        shades = ["#8a8f96", "#bcd7f6", "#5b9ee8", "#1f5fae", "#103a6d"]
        for i, s in enumerate(order):
            fig.add_bar(
                x=piv.index,
                y=100 * piv[s],
                name=R.scenario_label(s),
                marker_color=shades[i % len(shades)],
                hovertemplate="%{x}<br>%{y:.1f}%<extra>" + R.scenario_label(s) + "</extra>",
            )
        fig.update_layout(barmode="group", yaxis_title="% of enterprise value", xaxis_tickangle=-45)
        _plot(fig, height=480)
        st.markdown(
            figcap(
                5,
                "Median Climate VaR by scenario. The fixed-price scenarios reach 50, 100 or 150 EUR/t in 2030; "
                "the market scenario follows the EUA futures curve.",
            ),
            unsafe_allow_html=True,
        )
    with t3:
        order = R.scenario_order(all_sc["scenario"])
        cr = all_sc[all_sc["scenario"] == order[-1]].sort_values("p_stranded_2035", ascending=False)
        out = cr[
            [
                "company",
                "sector",
                "p_stranded_2035",
                "stranded_year_p50",
                "net_debt_ebitda_now",
                "net_debt_ebitda_2030_p50",
            ]
        ].rename(
            columns={
                "company": "Company",
                "sector": "Sector",
                "p_stranded_2035": "P(stranded before 2035)",
                "stranded_year_p50": "First year (median path)",
                "net_debt_ebitda_now": "Net debt / EBITDA now",
                "net_debt_ebitda_2030_p50": "Net debt / (EBITDA − 2030 cost)",
            }
        )
        out["Sector"] = out["Sector"].map(sector_label)
        st.markdown(f"##### Stranding and credit, {R.scenario_label(order[-1])}")
        st.dataframe(
            out,
            hide_index=True,
            width="stretch",
            column_config={
                "P(stranded before 2035)": st.column_config.NumberColumn(format="percent"),
                "First year (median path)": st.column_config.NumberColumn(format="%d"),
                "Net debt / EBITDA now": st.column_config.NumberColumn(format="%.1fx"),
                "Net debt / (EBITDA − 2030 cost)": st.column_config.NumberColumn(format="%.1fx"),
            },
        )
        st.caption(
            f"Stranded: net carbon cost above {pct(C.STRANDED_THRESHOLD, 0)} of EBITDA in at least one year "
            f"2026-2035. Credit reference: a {C.LEVERAGE_COVENANT:.1f}x covenant. Negative net debt means more "
            "cash than debt."
        )
    with t4:
        cols = {
            "company": "Company",
            "sector": "Sector",
            "scenario": "Scenario",
            "cvar_p5": "Climate VaR p5",
            "cvar_p50": "Climate VaR median",
            "cvar_p95": "Climate VaR p95",
            "cost2030_meur_p50": "Net cost 2030 (EUR m, median)",
            "cost_ebitda_p50": "Net cost / EBITDA 2030",
            "pv_net_meur_p50": "PV of net costs (EUR m)",
            "p_stranded_2035": "P(stranded)",
            "stranded_year_p50": "First stranded year (median path)",
            "net_debt_ebitda_now": "Net debt / EBITDA now",
            "net_debt_ebitda_2030_p50": "Net debt / EBITDA 2030",
        }
        out = sel[list(cols)].rename(columns=cols)
        st.dataframe(
            out,
            hide_index=True,
            width="stretch",
            column_config={
                c: st.column_config.NumberColumn(format="percent")
                for c in [
                    "Climate VaR p5",
                    "Climate VaR median",
                    "Climate VaR p95",
                    "Net cost / EBITDA 2030",
                    "P(stranded)",
                ]
            },
        )
        st.download_button(
            "Download the selection (CSV)",
            sel.to_csv(index=False).encode("utf-8"),
            file_name=f"exposure_{scenario.split(' ')[0].lower()}.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------- 5. what the market prices
def step_market() -> None:
    _header("Section 4.2", "What share prices imply")
    pt, gap, b, k, summ = table("pass_through"), table("pricing_gap"), table("carbon_betas"), table("kappa"), summary()
    st.markdown(
        '<p class="lead">If a firm passes its carbon cost on, its shares should not fall when the carbon price '
        "rises, and may even gain while it still receives free allowances. Reading how strongly each stock "
        "moves with the EUA price tells us which pass-through investors assume.</p>",
        unsafe_allow_html=True,
    )
    if pt is not None:
        _pass_through_figure(pt, height=300)
        st.markdown(
            figcap(
                6,
                "Pass-through implied by share prices (Eq. 3, 90% CI, standard errors clustered by week) against "
                "the range measured on product prices in ex-post studies.",
            ),
            unsafe_allow_html=True,
        )
        rows = []
        for s in [x for x in SECTOR_ORDER if x in set(pt["sector"])]:
            r = pt.set_index("sector").loc[s]
            lo = min(x[0] for _, x in LIT_RANGES[s])
            hi = max(x[1] for _, x in LIT_RANGES[s])
            rows.append(
                {
                    "Sector": sector_label(s),
                    "Studies": f"{pct(lo, 0)}–{pct(hi, 0)}",
                    "Implied π̂": num(r["implied_pass_through"]),
                    "90% CI": f"[{num(r['ci90_low'])}, {num(r['ci90_high'])}]",
                    "Firms": int(r["firms"]),
                    "Weeks": int(r["weeks"]),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if b is not None:
        st.subheader("Carbon betas")
        d = b[~b["company"].isin(EXCLUDED)].dropna(subset=["predicted_carbon_beta"])
        fig = go.Figure()
        for s in SECTOR_ORDER:
            g = d[d["sector"] == s]
            if g.empty:
                continue
            fig.add_scatter(
                x=g["predicted_carbon_beta"],
                y=g["carbon_beta"],
                mode="markers",
                name=sector_label(s),
                text=g["company"],
                marker=dict(color=SECTOR_COLORS[s], size=10, line=dict(color="white", width=1)),
                error_y=dict(type="data", array=1.645 * g["carbon_beta_se"], color=SECTOR_COLORS[s], thickness=1),
                hovertemplate="%{text}<br>predicted %{x:.3f}<br>estimated %{y:.3f}<extra></extra>",
            )
        if not d.empty:
            lo = min(d["predicted_carbon_beta"].min(), 0) - 0.05
            fig.add_scatter(
                x=[lo, 0.05],
                y=[lo, 0.05],
                mode="lines",
                line=dict(color=INK, dash="dash", width=1),
                name="Prices follow the cost model (slope 1)",
            )
            if k is not None:
                main = k[(k["sample"] == "2021-2026") & (k["term"] == "all")]
                if len(main):
                    kap = float(main["kappa"].iat[0])
                    fig.add_scatter(
                        x=[lo, 0.05],
                        y=[kap * lo, kap * 0.05],
                        mode="lines",
                        line=dict(color=ACCENT, width=2),
                        name=f"Fit across all firms, κ = {num(kap)}",
                    )
        fig.update_layout(
            xaxis_title="carbon beta predicted by the cost model", yaxis_title="estimated carbon beta (90% CI)"
        )
        _plot(fig, height=460)
        st.markdown(
            figcap(
                7,
                "Weekly return of each stock when the EUA price rises 1%, against the value predicted with "
                "the pass-through from studies. Firms that should lose most do not fall.",
            ),
            unsafe_allow_html=True,
        )
        if k is not None:
            lab = {"all": "All firms", **{s: sector_label(s) for s in SECTOR_ORDER}}
            kt = k.assign(term=k["term"].map(lambda t: lab.get(t, t)))[["sample", "term", "kappa", "se", "p_vs_1", "n"]]
            kt.columns = ["Sample", "Group", "κ", "Std. error", "p (κ = 1)", "Observations"]
            with st.expander("κ by sample and sector"):
                st.dataframe(
                    kt,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "κ": st.column_config.NumberColumn(format="%.2f"),
                        "Std. error": st.column_config.NumberColumn(format="%.2f"),
                        "p (κ = 1)": st.column_config.NumberColumn(format="%.2e"),
                    },
                )

    if gap is not None:
        st.subheader("Pricing gap")
        g = gap[~gap["company"].isin(EXCLUDED)]
        _interval_chart(g, "pricing_gap", "pricing_gap_ci90_low", "pricing_gap_ci90_high", "% of market capitalisation")
        st.markdown(
            figcap(
                8,
                "Share of market value that rests on a pass-through above the studies, with the 90% interval "
                "of the implied pass-through. Small for container and tanker shipping; large for cement and the ferry "
                "operator DFDS. For airlines it measures the distance to the cautious range of the cost model, "
                "not to the ticket-price evidence, which the market matches.",
            ),
            unsafe_allow_html=True,
        )
    if summ is not None and "long_short" in summ:
        ls = summ["long_short"]
        st.markdown(
            f"A sector-neutral portfolio long the most and short the least exposed firms returned "
            f"{pct(ls['ann_return'])} a year over {ls['weeks']} weeks (t = {num(ls['t_mean'], 1)}): investors ask "
            "no reward for holding carbon-exposed stocks, consistent with their expectation that customers will pay."
        )

    st.subheader("Who pays one company's bill?")
    _calculator(gap, b)


def _calculator(gap: pd.DataFrame | None, b: pd.DataFrame | None) -> None:
    stage1 = table("stage1")
    if stage1 is None or gap is None:
        return
    m = stage1[(stage1["scenario"] == "Market") & ~stage1["company"].isin(EXCLUDED)].set_index("company")
    m = m.join(gap.set_index("company")[["pass_through_assumed", "pass_through_implied"]], how="inner")
    if b is not None:
        m = m.join(b.set_index("company")[["carbon_beta"]], how="left")
    names = sorted(m.index, key=lambda c: (SECTOR_ORDER.index(m.loc[c, "sector"]), c))
    c1, c2 = st.columns([1, 2])
    with c1:
        co = st.selectbox("Company", names, index=names.index("Buzzi") if "Buzzi" in names else 0, key="calc_co")
        r = m.loc[co]
        presets = {
            f"Studies ({pct(r['pass_through_assumed'], 0)})": float(r["pass_through_assumed"]),
            f"Share prices ({pct(r['pass_through_implied'], 0)})": float(r["pass_through_implied"]),
        }
        choice = st.radio("Pass-through", list(presets) + ["Custom"], key="calc_preset", horizontal=False)
        pi = presets.get(choice)
        if pi is None:
            pi = st.slider("Custom pass-through", 0.0, 1.2, float(r["pass_through_assumed"]), 0.01, key="calc_pi")
    with c2:
        paid, opp, mc = float(r["pv_paid_meur_p50"]), float(r["pv_opp_meur_p50"]), float(r["mcap_meur"])
        share = -(paid - pi * opp) / mc
        verdict = "gained by" if share >= 0 else "borne by"
        st.markdown(
            f'<div class="readout">{"+" if share >= 0 else "−"}{pct(abs(share))}</div>'
            f"<p>of {co}'s market value {verdict} shareholders, at a pass-through of {pct(pi, 0)}</p>",
            unsafe_allow_html=True,
        )
        fig = go.Figure()
        fig.add_bar(y=["Allowances to buy"], x=[paid], orientation="h", marker_color=INK, name="to buy")
        fig.add_bar(
            y=["Recovered from customers"], x=[pi * opp], orientation="h", marker_color=ACCENT, name="recovered"
        )
        fig.update_layout(showlegend=False, xaxis_title="present value, EUR m (futures-curve price)")
        _plot(fig, height=200)
        k1, k2 = st.columns(2)
        k1.metric("Predicted share move if the EUA rises 10%", pct((-paid + pi * opp) / mc * 0.10))
        if "carbon_beta" in r and pd.notna(r["carbon_beta"]):
            k2.metric("Move measured on weekly returns", pct(float(r["carbon_beta"]) * 0.10))
    st.markdown(
        figcap(
            9,
            "Present value of all future allowances at the futures-curve price. Presets set π to the "
            "literature value used in the cost model and to the sector value implied by share prices.",
        ),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- 6. conclusions
def _other_share(stage1: pd.DataFrame, sector: str) -> float | None:
    """Median share of the simulated net cost that does not depend on the carbon price (SAF, FuelEU premia),
    Market scenario, firms with a positive net cost."""
    d = stage1[(stage1["scenario"] == "Market") & (stage1["sector"] == sector)]
    if "pv_other_meur_p50" not in d:
        return None
    d = d[d["pv_net_meur_p50"] > 0]
    return float((d["pv_other_meur_p50"] / d["pv_net_meur_p50"]).median()) if len(d) else None


def _reading(pt: pd.DataFrame | None, summ: dict | None) -> str | None:
    """The interpretation sentence, only when the results support it: every sector's implied pass-through is
    clearly above one half and kappa is clearly below one. Otherwise nothing is claimed."""
    if pt is None or summ is None:
        return None
    if (pt["ci90_low"] > 0.5).all() and summ.get("kappa_p_vs_1", 1.0) < 0.01 and summ["kappa"] < 1:
        return (
            "Reading: the market does not ignore carbon; it rather assumes that firms make their customers pay for it."
        )
    return None


def step_conclusions() -> None:
    _header("Sections 5-6", "Conclusions and limitations")
    stage1, pt, gap, summ = table("stage1"), table("pass_through"), table("pricing_gap"), summary()
    st.subheader("What the results show")
    items = []
    if stage1 is not None:
        med = _market_median(stage1)
        items.append(
            "Median Climate VaR in the futures-curve scenario: "
            + ", ".join(f"{sector_label(s).lower()} {pct(med[s])}" for s in SECTOR_ORDER if s in med)
            + " of enterprise value."
        )
        scen = [s for s in R.scenario_order(stage1["scenario"]) if R.scenario_price(s) is not None]
        if len(scen) >= 2 and "cement" in set(stage1["sector"]):
            lo, hi = scen[0], scen[-1]
            m_lo, m_hi = _market_median(stage1, lo), _market_median(stage1, hi)
            line = (
                f"The carbon price matters for cement ({pct(m_lo['cement'])} at {R.scenario_price(lo):.0f} EUR/t, "
                f"{pct(m_hi['cement'])} at {R.scenario_price(hi):.0f} EUR/t)"
            )
            if "aviation" in m_lo:
                line += f" and less for airlines ({pct(m_lo['aviation'])} to {pct(m_hi['aviation'])})"
                share = _other_share(stage1, "aviation")
                if share is not None and share > 0.5:
                    line += (
                        f": for the median airline, {pct(share, 0)} of the simulated net cost is the sustainable "
                        "aviation fuel premium, which does not depend on the allowance price"
                    )
            items.append(line + ".")
            h = stage1[stage1["scenario"] == hi]
            n_cem = int(((h["sector"] == "cement") & (h["p_stranded_2035"] > 0.5)).sum())
            items.append(
                f"At {R.scenario_price(hi):.0f} EUR/t, {n_cem} cement producers have a better-than-even chance "
                f"that carbon costs exceed {pct(C.STRANDED_THRESHOLD, 0)} of EBITDA before 2035; carbon raises "
                "leverage only marginally, so it is an earnings risk more than a solvency risk."
            )
    if pt is not None:
        items.append(
            "Pass-through implied by share prices: "
            + "; ".join(
                f"{sector_label(r.sector).lower()} {num(r.implied_pass_through)} (90% CI {num(r.ci90_low)} to "
                f"{num(r.ci90_high)})"
                for r in pt.itertuples()
            )
            + "."
        )
    if gap is not None:
        g = gap[~gap["company"].isin(EXCLUDED)].groupby("sector")["pricing_gap"].median()
        items.append(
            "Median pricing gap: "
            + ", ".join(f"{sector_label(s).lower()} {pct(v, 0)}" for s, v in g.items())
            + " of market capitalisation."
        )
    if summ is not None:
        theta_txt = (
            f"Valuation multiples ({summ['n_regression']} firms): θ = {num(summ['theta'])} "
            f"(standard error {num(summ['theta_se_hc3'])})"
        )
        p0, p1 = summ.get("theta_p_value_vs_0"), summ.get("theta_p_value_vs_1")
        if p0 is not None and p1 is not None and p0 > 0.1 and p1 > 0.1:
            theta_txt += ", which cannot tell full pricing from none"
        items.append(theta_txt + ".")
        kappa_txt = f"Weekly returns: κ = {num(summ['kappa'])} (standard error {num(summ['kappa_se'])})"
        if summ.get("kappa_p_vs_1", 1.0) < 0.01:
            kappa_txt += ", far from 1: the most exposed firms do not fall when the carbon price rises"
        items.append(kappa_txt + ".")
    st.markdown("\n".join(f"- {i}" for i in items))
    lecture = _reading(pt, summ)
    if pt is not None and "cement" in set(pt["sector"]) and lecture:
        cem = pt.set_index("sector").loc["cement"]
        if cem["ci90_low"] > C.PASS_THROUGH["cement"][1]:
            lecture += (
                f" For cement, the implied pass-through ({num(cem['implied_pass_through'])}) is above the range "
                f"of the studies ({num(C.PASS_THROUGH['cement'][0])} to {num(C.PASS_THROUGH['cement'][1])}), even "
                "at the bottom of its confidence interval."
            )
    if lecture:
        st.markdown(lecture)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Main assumptions")
        st.markdown(
            "\n".join(
                [
                    f"- Explicit horizon {C.FIRST_YEAR}-{C.LAST_YEAR}, then a declining perpetuity.",
                    f"- Discount rate {pct(C.DISCOUNT_RATE, 0)}, tested at {pct(C.DISCOUNT_RATE_RANGE[0], 0)} and "
                    f"{pct(C.DISCOUNT_RATE_RANGE[1], 0)}.",
                    "- Pass-through drawn in the ranges of ex-post studies (Section 3).",
                    "- Yearly emission decline drawn by sector: "
                    + ", ".join(f"{sector_label(s).lower()} mode {pct(v[1])}" for s, v in C.EMISSION_DECLINE.items())
                    + ".",
                    "- EBITDA and enterprise value held at their current level (Bloomberg consensus).",
                    "- Log-normal price shocks; fat-tailed Student-t shocks as a robustness check.",
                ]
            )
        )
    with c2:
        st.subheader("Limitations")
        cov = table("coverage")
        ship = (
            f" ({pct(float(cov.set_index('sector').loc['shipping', 'coverage']), 0)} of emissions)"
            if cov is not None and "shipping" in set(cov["sector"])
            else ""
        )
        st.markdown(
            "\n".join(
                [
                    "- Anything else that lifts exposed firms when the EUA rises (activity, CBAM protection) is "
                    "read as pass-through; an event study on ETS and CBAM announcements would isolate it.",
                    "- No demand response to higher prices.",
                    f"- Low shipping coverage{ship}.",
                    f"- The valuation test has only {summ['n_regression'] if summ else '?'} observations.",
                    "- Simulation intervals reflect our assumptions, not every source of uncertainty.",
                    "- Research findings, not investment recommendations.",
                ]
            )
        )


# ---------------------------------------------------------------- 7. the paper
def _md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


@st.cache_data(show_spinner=False)
def _pdf_bytes(path_str: str, _version: tuple[int, int]) -> bytes:
    with open(path_str, "rb") as f:
        return f.read()


def step_report() -> None:
    _header("Paper", "Read the paper")
    pdf = R.PAPER_PDF if R.PAPER_PDF.exists() else None
    st.markdown(
        '<p class="lead">The five-page paper describes the data, the method and the results, with the '
        "references used for the assumptions.</p>",
        unsafe_allow_html=True,
    )
    if pdf is None:
        st.error("paper/main.pdf is missing from this copy of the repository.")
        st.link_button("Open the paper on GitHub", PAPER_URL)
        return
    data = _pdf_bytes(str(pdf), R.file_version(pdf))
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download the paper (PDF)",
        data,
        file_name="who-pays-for-carbon.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
    )
    c2.link_button("Open on GitHub", PAPER_URL, width="stretch")
    try:
        st.pdf(data, height=900)
    except Exception as err:  # noqa: BLE001 - the viewer is optional (streamlit[pdf]); fall back to the buttons
        st.warning(f"The embedded viewer is not available here ({type(err).__name__}). Use the buttons above.")
    st.subheader("Citation")
    st.code(
        "@techreport{labergere2026whopays,\n"
        "  title       = {Who pays for carbon? Climate exposure and market-implied\n"
        "                 pass-through in European hard-to-abate sectors},\n"
        "  author      = {Labergere, Adrien and Moulet, Oscar and\n"
        "                 Magret Delord, Lucas and Bettelli, Louis},\n"
        "  institution = {AIDAMS, CentraleSup\\'elec -- ESSEC},\n"
        "  year        = {2026},\n"
        "  month       = dec\n"
        "}",
        language="bibtex",
    )


STEPS: list[tuple[str, Callable[[], None]]] = [
    ("Overview", step_overview),
    ("Data", step_data),
    ("Method", step_method),
    ("Exposure", step_exposure),
    ("Share prices", step_market),
    ("Conclusions", step_conclusions),
    ("Paper", step_report),
]
