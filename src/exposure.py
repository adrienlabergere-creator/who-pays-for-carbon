"""Stage 1: Monte Carlo of each company's carbon-regulation cost, its share of EBITDA and its Climate VaR.

For ETS sectors (aviation, shipping, cement), year t in 2026-2035:
    net cost_t = E_2025 * (1 - d)^(t-2025) * paid_share_t * P_t * (1 - pass_through)
  E_2025 = verified EU ETS emissions (registry), d = emission decline rate, P_t = EUA price path,
  paid_share_t = 1 for aviation and shipping, 1 - free_alloc_ratio * CBAM factor_t for cement.
Shipping also pays for FuelEU Maritime compliance (biofuel blending to meet the GHG-intensity target); airlines pay
the SAF premium of ReFuelEU Aviation and the UK SAF mandate; UK ETS emissions (aviation, UK cement plants) are
priced at the UKA price.
Climate VaR = present value of net costs (2026-2035 plus a terminal value) / enterprise value.
"""
import numpy as np
import pandas as pd

from . import carbon_price as cp
from . import config as C


def pass_through_range(row, table=None) -> tuple[float, float]:
    """Uniform (low, high) pass-through range assumed for a company (sector, shipping segment, network carrier).
    `table` replaces config.PASS_THROUGH (robustness runs)."""
    table = C.PASS_THROUGH if table is None else table
    if row["sector"] == "shipping":
        return table[C.SHIPPING_SEGMENT[row["company"]]]
    if row["sector"] == "aviation" and row["company"] in C.NETWORK_CARRIERS:
        return table["aviation_network"]
    return table[row["sector"]]


def _discount(years, r):
    return 1.0 / (1.0 + r) ** (years - C.BASE_YEAR)


def q(x, p):
    return float(np.percentile(x, p))


def _step(table, years):
    """Value in force each year for a step-function schedule {first year: value}."""
    return np.array([table[max(k for k in table if k <= y)] for y in years])


def _linear(table, years):
    ks = sorted(table)
    return np.interp(years, ks, [table[k] for k in ks])


def simulate_ets_firm(row, years, prices, rng, r=C.DISCOUNT_RATE, tpi_decline=False, pass_through=None):
    """Returns net and gross yearly costs, their PVs, and the PV of the allowance (carbon-price-linked) part.
    tpi_decline=True replaces the sector decline distribution by the firm's TPI target, where it has one."""
    n = prices.shape[0]
    lo, mode, hi = C.EMISSION_DECLINE[row["sector"]]
    d = rng.triangular(lo, mode, hi, n)[:, None]
    if tpi_decline and pd.notna(row.get("tpi_decline", np.nan)):
        d = np.full((n, 1), row["tpi_decline"])          # robustness: the firm meets its published target
    decay = (1 - d) ** (years - C.BASE_YEAR)[None, :]
    emis = row["e2025_t"] * decay                                         # EU ETS scope
    emis_uk = row.get("uk_e2025_t", 0.0) * decay if pd.notna(row.get("uk_e2025_t", np.nan)) else 0.0 * decay
    # UK allowance price = EUA path x UKA/EUA ratio (ratio converges to a draw between today's and 1 by 2029)
    r29 = rng.uniform(*C.UKA_EUA_RATIO_2029, n)[:, None]
    w = np.clip((years - C.FIRST_YEAR) / (2029 - C.FIRST_YEAR), 0, 1)[None, :]
    prices_uk = prices * (C.UKA_EUA_RATIO_2026 + w * (r29 - C.UKA_EUA_RATIO_2026))
    other = np.zeros_like(prices)
    if row["sector"] == "cement":
        cbam = np.array([C.CBAM_FREE_ALLOC_FACTOR[y] for y in years])
        paid = (1 - row["free_alloc_ratio_2025"] * cbam)[None, :]
        paid_uk = (1 - row.get("uk_free_alloc_ratio_2025", 0.0) * cbam)[None, :] \
            if pd.notna(row.get("uk_free_alloc_ratio_2025", np.nan)) else paid
    elif row["sector"] == "aviation":
        # ReFuelEU / UK SAF mandate: SAF is zero-rated, so the blended share is not paid in allowances,
        # but each tonne of SAF costs a premium over fossil jet fuel
        saf, synth, saf_uk = _step(C.SAF_SHARE, years), _step(C.SAF_SYNTH_SHARE, years), _linear(C.UK_SAF_SHARE, years)
        paid, paid_uk = (1 - saf)[None, :], (1 - saf_uk)[None, :]
        bio_p = rng.uniform(*C.SAF_BIO_PREMIUM_EUR_T, n)[:, None]
        syn_p = rng.uniform(*C.SAF_SYNTH_PREMIUM_EUR_T, n)[:, None]
        fuel, fuel_uk = emis / C.CO2_PER_T_JET, emis_uk / C.CO2_PER_T_JET
        other = fuel * ((saf - synth)[None, :] * bio_p + synth[None, :] * syn_p) + fuel_uk * saf_uk[None, :] * bio_p
    else:
        paid = paid_uk = np.ones((1, len(years)))
    allowance = emis * paid * prices + emis_uk * paid_uk * prices_uk       # EUR per year, allowances bought
    opportunity = emis * prices + emis_uk * prices_uk                     # value of all allowances used
    if row["sector"] == "aviation":
        # SAF-blended fuel is zero-rated: no allowance is used for that share, so there is no opportunity cost to pass
        # on (airlines have no free allowances from 2026). Without this, pi x (full emissions) exceeded what is paid.
        opportunity = allowance
    if row["sector"] == "shipping":
        # FuelEU Maritime: cost of blending enough biofuel to meet the GHG-intensity target (same scope as the ETS)
        target = _step(C.FUELEU_TARGET, years)
        premium = rng.uniform(*C.FUELEU_PREMIUM_EUR_T, n)[:, None]
        other = emis * (target / C.FUELEU_BIO_SAVING)[None, :] * premium / C.CO2_PER_T_FUEL
    gross = allowance + other
    pt = rng.uniform(*pass_through_range(row, pass_through), n)[:, None]
    disc = _discount(years, r)
    dd = d[:, 0]

    def pv(x):   # 2026-2035 plus a terminal value: the 2035 amount declines at rate d, perpetuity at rate r
        return (x * disc[None, :]).sum(axis=1) + x[:, -1] * (1 - dd) / (r + dd) * disc[-1]

    # firms raise prices with the opportunity cost of all allowances and with the real cost of SAF / biofuel, so
    # net = cost paid - pass-through x (opportunity cost + other); negative = windfall (free allowances priced in)
    allowance_net = allowance - pt * opportunity
    other_net = other * (1 - pt)
    net = allowance_net + other_net
    return net, gross, pv(net), pv(gross), pv(allowance_net), pv(other_net), pv(allowance), pv(opportunity)


def run(companies: pd.DataFrame, scenarios=None, n=C.N_SIMS, seed=C.SEED, r=C.DISCOUNT_RATE,
        keep_draws_for="Market", price_shocks=None, tpi_decline=None, cal=None,
        mean_correction=None, pass_through=None):
    """Returns (summary table, draws, calibration) where draws[company] holds the Climate VaR and cost/EBITDA
    draws of the scenario `keep_draws_for` (used by Stage 2 to propagate the uncertainty).
    price_shocks / tpi_decline default to config.PRICE_SHOCKS / config.TPI_DECLINE; robustness runs pass them
    explicitly instead of changing the global configuration. `cal` reuses an existing price calibration.
    mean_correction (Market mean path = futures curve) and pass_through (replacement for config.PASS_THROUGH) are
    likewise explicit overrides for the robustness runs."""
    price_shocks = C.PRICE_SHOCKS if price_shocks is None else price_shocks
    tpi_decline = C.TPI_DECLINE if tpi_decline is None else tpi_decline
    cal = cp.calibrate() if cal is None else cal
    scenarios = scenarios or cp.scenario_names()
    rows, draws = [], {}
    for s in scenarios:
        rng = np.random.default_rng(seed)                  # same random numbers in every scenario (common shocks)
        years, prices = cp.simulate_paths(s, n, rng, cal, shocks=price_shocks, mean_correction=mean_correction)
        k = list(years).index(C.KEY_YEAR)
        for _, row in companies.iterrows():
            out = simulate_ets_firm(row, years, prices, rng, r=r, tpi_decline=tpi_decline, pass_through=pass_through)
            net, gross, pv, pv_gross, pv_allow, pv_other, pv_paid, pv_opp = out
            ratio = net[:, k] / row["ebitda_eur"]
            # stranded-asset indicator: first year the median path of net cost / EBITDA crosses the threshold,
            # and probability that it crosses in any year 2026-2035
            path = net / row["ebitda_eur"]
            med_path = np.median(path, axis=0)
            cross = np.where(med_path > C.STRANDED_THRESHOLD)[0]
            stranded_year = int(years[cross[0]]) if len(cross) else np.nan
            p_stranded = float((path > C.STRANDED_THRESHOLD).any(axis=1).mean())
            # credit exposure: pro-forma leverage in 2030 after the net carbon cost
            nd = row.get("net_debt_ebitda", np.nan) * row["ebitda_eur"]
            if pd.notna(nd):
                denom = row["ebitda_eur"] - net[:, k]
                lev = np.where(denom > 0, nd / np.where(denom > 0, denom, 1.0), np.inf)
                lev_now = float(row["net_debt_ebitda"])
                lev_p50 = float(np.median(lev))
                # probability that carbon costs push a firm now below the covenant above it (n/a if already above)
                p_breach = float((lev > C.LEVERAGE_COVENANT).mean()) if lev_now <= C.LEVERAGE_COVENANT else np.nan
            else:
                lev_p50 = p_breach = lev_now = np.nan
            cvar = pv / row["value_base_eur"]
            # predicted equity elasticity to the carbon price: only the allowance part moves with the EUA price
            # (SAF and FuelEU premia do not)
            equity_hit = pv_allow / row["mcap_eur"]
            # EV-based metrics are meaningless where EV is distorted (e.g. Jet2: customer prepayments counted as cash,
            # EV/EBITDA 1.4). They are left empty so that no table, ranking or portfolio uses them.
            ev_ok = row["company"] not in C.EXCLUDE_FROM_REGRESSION
            nan = float("nan")
            rows.append({
                "scenario": s, "company": row["company"], "sector": row["sector"],
                "cost2030_meur_p50": q(net[:, k], 50) / 1e6,
                "gross2030_meur_p50": q(gross[:, k], 50) / 1e6,
                "cost_ebitda_p5": q(ratio, 5), "cost_ebitda_p50": q(ratio, 50), "cost_ebitda_p95": q(ratio, 95),
                "cvar_p5": q(cvar, 5) if ev_ok else nan, "cvar_p50": q(cvar, 50) if ev_ok else nan,
                "cvar_p95": q(cvar, 95) if ev_ok else nan,
                "cvar_mean": float(cvar.mean()) if ev_ok else nan,
                "cvar_gross_p50": q(pv_gross / row["value_base_eur"], 50) if ev_ok else nan,
                "pv_net_meur_p50": q(pv, 50) / 1e6,
                "pv_allowance_meur_p50": q(pv_allow, 50) / 1e6,
                "pv_other_meur_p50": q(pv_other, 50) / 1e6,
                "equity_elasticity_p50": q(equity_hit, 50),
                # for the market-implied pass-through: price-linked cost = paid - pass-through x opportunity
                "pv_paid_meur_p50": q(pv_paid, 50) / 1e6, "pv_opp_meur_p50": q(pv_opp, 50) / 1e6,
                "mcap_meur": row["mcap_eur"] / 1e6,
                "stranded_year_p50": stranded_year, "p_stranded_2035": p_stranded,
                "net_debt_ebitda_now": lev_now, "net_debt_ebitda_2030_p50": lev_p50,
                "p_pushed_over_covenant_2030": p_breach,
            })
            if s == keep_draws_for:
                draws[row["company"]] = {"cvar": cvar, "cost_ebitda": ratio, "equity_elasticity": equity_hit}
    return pd.DataFrame(rows), draws, cal
