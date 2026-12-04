"""Stage 1: Monte Carlo of each company's carbon-regulation cost, its share of EBITDA and its Climate VaR.

For ETS sectors (aviation, shipping, cement), year t in 2026-2035:
    net cost_t = E_2025 * (1 - d)^(t-2025) * paid_share_t * P_t * (1 - pass_through)
  E_2025 = verified EU ETS emissions (registry), d = emission decline rate, P_t = EUA price path,
  paid_share_t = 1 for aviation and shipping, 1 - free_alloc_ratio * CBAM factor_t for cement.
For cars, 2030-2034 (no cost before: pools are on track for 2025-2027 according to the ICCT monitor):
    net cost_t = max(0, CO2_t - target_2030) * 95 EUR * compliance price share * registrations * (1 - pass_through)
  CO2_t = ICE intensity * (1 - BEV share_t), BEV share follows the EU market from the firm's 2025 position.

Shipping also pays for FuelEU Maritime compliance (biofuel blending to meet the GHG-intensity target).
Climate VaR = present value of net costs (with a terminal value after 2035 for ETS sectors) / enterprise value
(equity value for carmakers, whose industrial EV is near zero).
"""
import numpy as np
import pandas as pd

from . import config as C
from . import carbon_price as cp


def _pass_through_range(row) -> tuple[float, float]:
    if row["sector"] == "shipping":
        return C.PASS_THROUGH[C.SHIPPING_SEGMENT[row["company"]]]
    return C.PASS_THROUGH[row["sector"]]


def _discount(years, r):
    return 1.0 / (1.0 + r) ** (years - C.BASE_YEAR)


def simulate_ets_firm(row, years, prices, rng, r=C.DISCOUNT_RATE):
    n = prices.shape[0]
    lo, mode, hi = C.EMISSION_DECLINE[row["sector"]]
    d = rng.triangular(lo, mode, hi, n)[:, None]
    emis = row["e2025_t"] * (1 - d) ** (years - C.BASE_YEAR)[None, :]
    if row["sector"] == "cement":
        cbam = np.array([C.CBAM_FREE_ALLOC_FACTOR[y] for y in years])
        paid = 1 - row["free_alloc_ratio_2025"] * cbam
    else:
        paid = np.ones(len(years))
    gross = emis * paid[None, :] * prices                                # EUR per year
    if row["sector"] == "shipping":
        # FuelEU Maritime: cost of blending enough biofuel to meet the GHG-intensity target (same scope as the ETS)
        target = np.array([max(v for k, v in C.FUELEU_TARGET.items() if k <= y) for y in years])
        premium = rng.uniform(*C.FUELEU_PREMIUM_EUR_T, n)[:, None]
        gross = gross + emis * (target / C.FUELEU_BIO_SAVING)[None, :] * premium / C.CO2_PER_T_FUEL
    pt = rng.uniform(*_pass_through_range(row), n)[:, None]
    net = gross * (1 - pt)
    disc = _discount(years, r)
    pv = (net * disc[None, :]).sum(axis=1)
    # terminal value: the 2035 cost keeps declining at rate d, price held flat, perpetuity at rate r
    terminal = net[:, -1] * (1 - d[:, 0]) / (r + d[:, 0]) * disc[-1]
    pv_gross = (gross * disc[None, :]).sum(axis=1) + gross[:, -1] * (1 - d[:, 0]) / (r + d[:, 0]) * disc[-1]
    return net, gross, pv + terminal, pv_gross


def simulate_car_firm(row, years, n, rng, policy=C.CAR_POLICY, r=C.DISCOUNT_RATE):
    b30_eu = rng.triangular(*C.EU_BEV_SHARE_2030, n)
    step = (b30_eu - C.EU_BEV_SHARE_2025) / (C.KEY_YEAR - C.BASE_YEAR)        # market pace, pp per year
    gross = np.zeros((n, len(years)))
    compliance_price = C.CAR_PENALTY_EUR_PER_G * rng.uniform(*C.CAR_COMPLIANCE_PRICE_SHARE, n)
    gaps = {}
    for j, y in enumerate(years):
        if y < C.KEY_YEAR or y > C.KEY_YEAR + 4:          # 2030-2034 target period only
            continue
        b = np.clip(row["bev_share_2025"] + step * (y - C.BASE_YEAR), 0, 0.98)
        co2 = row["ice_intensity"] * (1 - b)
        gaps[y] = np.maximum(co2 - row["target_2030"], 0.0) if policy == "current_law" else co2 - row["target_2030"]
    for j, y in enumerate(years):
        if y not in gaps:
            continue
        if policy == "current_law":
            g = gaps[y]
        else:  # Commission proposal: compliance on the 2030-2032 average, so early shortfalls can be offset
            window = [k for k in (2030, 2031, 2032) if k in gaps] if y <= 2032 else [y]
            g = np.maximum(np.mean([gaps[k] for k in window], axis=0), 0.0)
        gross[:, j] = g * compliance_price * row["registrations"]
    pt = rng.uniform(*C.PASS_THROUGH["automotive"], n)[:, None]
    net = gross * (1 - pt)
    disc = _discount(years, r)
    return net, gross, (net * disc[None, :]).sum(axis=1), (gross * disc[None, :]).sum(axis=1)


def run(companies: pd.DataFrame, scenarios=None, n=C.N_SIMS, seed=C.SEED, r=C.DISCOUNT_RATE,
        car_policy=C.CAR_POLICY, keep_draws_for="Market"):
    """Returns (summary table, draws) where draws[company] holds the Climate VaR and cost/EBITDA draws of the
    scenario `keep_draws_for` (used by Stage 2 to propagate the uncertainty)."""
    cal = cp.calibrate()
    scenarios = scenarios or cp.scenario_names()
    rows, draws = [], {}
    for s in scenarios:
        rng = np.random.default_rng(seed)                  # same random numbers in every scenario (common shocks)
        years, prices = cp.simulate_paths(s, n, rng, cal)
        k = list(years).index(C.KEY_YEAR)
        for _, row in companies.iterrows():
            if row["sector"] == "automotive":
                net, gross, pv, pv_gross = simulate_car_firm(row, years, n, rng, policy=car_policy, r=r)
            else:
                net, gross, pv, pv_gross = simulate_ets_firm(row, years, prices, rng, r=r)
            ratio = net[:, k] / row["ebitda_eur"]
            cvar = pv / row["value_base_eur"]
            equity_hit = pv / row["mcap_eur"]                 # predicted equity elasticity to the carbon price
            q = lambda x, p: float(np.percentile(x, p))
            rows.append({
                "scenario": s, "company": row["company"], "sector": row["sector"],
                "cost2030_meur_p50": q(net[:, k], 50) / 1e6,
                "gross2030_meur_p50": q(gross[:, k], 50) / 1e6,
                "cost_ebitda_p5": q(ratio, 5), "cost_ebitda_p50": q(ratio, 50), "cost_ebitda_p95": q(ratio, 95),
                "cvar_p5": q(cvar, 5), "cvar_p50": q(cvar, 50), "cvar_p95": q(cvar, 95),
                "cvar_mean": float(cvar.mean()),
                "cvar_gross_p50": q(pv_gross / row["value_base_eur"], 50),
                "pv_net_meur_p50": q(pv, 50) / 1e6,
                "equity_elasticity_p50": q(equity_hit, 50),
            })
            if s == keep_draws_for:
                draws[row["company"]] = {"cvar": cvar, "cost_ebitda": ratio, "equity_elasticity": equity_hit}
    return pd.DataFrame(rows), draws, cal
