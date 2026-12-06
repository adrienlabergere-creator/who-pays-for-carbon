"""Stage 2: does the market price the carbon exposure, and which companies look mispriced?

Test. Climate VaR is the present value of net carbon costs divided by the OBSERVED enterprise value. If the market
fully priced the bill, EV = EV_free - PV, so EV_free = EV (1 + CVaR) and EV / EV_free = 1 / (1 + CVaR). In logs:
    log(EV/EBITDA)_i = controls_i + theta * z_i + e_i,   z_i = -log(1 + CVaR_i),
with theta = 1 under full pricing and theta = 0 if the market ignores the cost. (An earlier version used
log(1 - CVaR), which is the right transform only if CVaR is measured against the carbon-free value; it is undefined
for CVaR >= 1 and understates the adjustment.) Controls: sector fixed effects,
net debt / EBITDA, analysts' 3-year revenue growth forecast, European headquarters.

Mispricing score (sector-neutral, in log points of the multiple):
    MS_i = residual of the controls-only model_i - (z_i - mean of z in the sector),  z_i = -log(1 + CVaR_i)
MS > 0: the company trades richer than its peers and controls justify once its above-average carbon bill is
deducted (short candidate); MS < 0: cheaper (long candidate). MS is computed for every Monte Carlo draw of the
Climate VaR, which gives it an interval.
"""
import logging
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import PatsyError
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

from . import config as cfg

CONTROLS = "C(sector, Treatment('aviation')) + lev + growth + europe_hq"   # sectors: aviation, cement, shipping
log = logging.getLogger(__name__)


def prepare(companies: pd.DataFrame, stage1: pd.DataFrame, scenario="Market", multiple="ev_ebitda",
            lev_col="net_debt_ebitda", growth_col="revenue_growth_fcst") -> pd.DataFrame:
    """multiple='ev_ebitda' is the Bloomberg forward multiple; 'ev_ebitda_ttm' the trailing one (robustness)."""
    s1 = stage1[stage1["scenario"] == scenario].set_index("company")
    d = companies.set_index("company").join(s1[["cvar_p50", "cost_ebitda_p50"]])
    d = d.drop(index=[c for c in cfg.EXCLUDE_FROM_REGRESSION if c in d.index])
    d = d[~d["sector"].isin(cfg.EXCLUDE_SECTORS_FROM_REGRESSION)]
    d["y"] = np.log(d[multiple])
    d["lev"] = d[lev_col].fillna(0).clip(-2, 10)
    d["growth"] = d[growth_col]
    d["z"] = -np.log1p(d["cvar_p50"])
    d["cost_ebitda"] = d["cost_ebitda_p50"]
    return d.reset_index()


def fit_models(d: pd.DataFrame) -> dict:
    """A: controls only; B: + -log(1 + Climate VaR) (theta); C: + cost/EBITDA; D: theta by sector. HC3 s.e."""
    return {
        "A_controls": smf.ols(f"y ~ {CONTROLS}", d).fit(cov_type="HC3"),
        "B_climate_var": smf.ols(f"y ~ {CONTROLS} + z", d).fit(cov_type="HC3"),
        "C_cost_ebitda": smf.ols(f"y ~ {CONTROLS} + cost_ebitda", d).fit(cov_type="HC3"),
        "D_by_sector": smf.ols(f"y ~ {CONTROLS} + z:C(sector)", d).fit(cov_type="HC3"),
    }


def regression_table(models: dict) -> pd.DataFrame:
    rows = []
    for name, res in models.items():
        for var in res.params.index:
            rows.append({"model": name, "variable": var, "coef": res.params[var], "se_hc3": res.bse[var],
                         "p_value": res.pvalues[var]})
        rows.append({"model": name, "variable": "N", "coef": res.nobs})
        rows.append({"model": name, "variable": "adj_R2", "coef": res.rsquared_adj})
    return pd.DataFrame(rows)


class InsufficientDrawsError(RuntimeError):
    """Too many bootstrap / Monte Carlo re-estimations failed for the intervals to be trusted."""


# Errors a re-estimation on a resampled data set can raise (singular design, a dropped category). Anything else is a
# bug and is not caught.
FIT_ERRORS = (np.linalg.LinAlgError, ValueError, PatsyError)
MIN_VALID_SHARE = 0.95      # below this share of successful draws the run stops with an explicit error


def check_draws(label: str, n_valid: int, n_requested: int, min_share: float = MIN_VALID_SHARE) -> None:
    """Log the number of valid draws and fail clearly if there are too few."""
    msg = f"{label}: {n_valid}/{n_requested} valid draws"
    if n_valid < n_requested:
        log.warning("%s (%d failed fits)", msg, n_requested - n_valid)
    else:
        log.info(msg)
    if n_requested and n_valid < min_share * n_requested:
        raise InsufficientDrawsError(f"{msg}: fewer than {min_share:.0%} succeeded, results would be unreliable")


def _fit(formula: str, data: pd.DataFrame):
    """OLS fit on a resampled data set. Returns (result, rank_deficient). A resample can make a control constant
    (e.g. no non-European firm drawn), so its coefficient is not identified; statsmodels then returns the
    minimum-norm solution and warns. We keep those draws, as the original code did, but count them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        res = smf.ols(formula, data).fit()
    return res, bool(res.model.rank < res.model.exog.shape[1])


def _theta(data: pd.DataFrame) -> tuple[float, bool]:
    res, deficient = _fit(f"y ~ {CONTROLS} + z", data)
    value = res.params["z"]
    if not np.isfinite(value):
        raise ValueError("non-finite theta")
    return float(value), deficient


def bootstrap_theta(d: pd.DataFrame, n_boot=2000, seed=cfg.SEED, min_share=MIN_VALID_SHARE,
                    diagnostics: dict | None = None) -> np.ndarray:
    """Pairs bootstrap, resampling within sectors so every sector dummy stays identified.
    Failed fits are counted, not hidden: the run stops if fewer than `min_share` of the draws succeed.
    `diagnostics` (optional dict) receives the requested, valid and rank-deficient draw counts."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby("sector")]
    out, n_deficient = [], 0
    for _ in range(n_boot):
        b = pd.concat([g.sample(len(g), replace=True, random_state=rng.integers(1e9)) for g in groups])
        try:
            value, deficient = _theta(b)
        except FIT_ERRORS as err:
            log.debug("bootstrap fit failed: %s", err)
            continue
        out.append(value)
        n_deficient += deficient
    if diagnostics is not None:
        diagnostics.update(requested=n_boot, valid=len(out), rank_deficient=n_deficient)
    if n_deficient:
        log.info("theta bootstrap: %d draws with a non-identified control (kept)", n_deficient)
    check_draws("theta bootstrap", len(out), n_boot, min_share)
    return np.array(out)


def propagate(d: pd.DataFrame, draws: dict, n_use=1000, seed=cfg.SEED, min_share=MIN_VALID_SHARE,
              diagnostics: dict | None = None):
    """Re-estimate theta and the mispricing scores for Monte Carlo draws of every company's Climate VaR.
    `diagnostics` (optional dict) receives the draw counts, as in bootstrap_theta."""
    rng = np.random.default_rng(seed)
    n_avail = len(next(iter(draws.values()))["cvar"])
    idx = rng.choice(n_avail, size=min(n_use, n_avail), replace=False)
    sectors = d["sector"].to_numpy()
    groups = [g for _, g in d.groupby("sector")]
    thetas, ms = [], []
    n_fallback = n_deficient = 0
    for k in idx:
        z = -np.log1p([draws[c]["cvar"][k] for c in d["company"]])
        dk = d.assign(z=z)
        thetas.append(_theta(dk)[0])
        # parameter uncertainty of the controls model: refit on a within-sector bootstrap sample,
        # then take every company's residual against that fit (the full-sample fit if the resample fails)
        b = pd.concat([g.sample(len(g), replace=True, random_state=rng.integers(1e9)) for g in groups])
        try:
            fit_a, deficient = _fit(f"y ~ {CONTROLS}", b)
            n_deficient += deficient
        except FIT_ERRORS as err:
            log.debug("controls refit failed: %s", err)
            n_fallback += 1
            fit_a = smf.ols(f"y ~ {CONTROLS}", d).fit()
        resid_a = (d["y"] - fit_a.predict(d)).to_numpy()
        zc = z - pd.Series(z).groupby(sectors).transform("mean").to_numpy()
        ms.append(resid_a - zc)
    if diagnostics is not None:
        diagnostics.update(requested=len(idx), valid=len(idx) - n_fallback, rank_deficient=n_deficient)
    if n_deficient:
        log.info("mispricing propagation: %d controls refits with a non-identified control (kept)", n_deficient)
    check_draws("mispricing propagation (controls refit)", len(idx) - n_fallback, len(idx), min_share)
    return np.array(thetas), np.array(ms)


def mispricing_table(d: pd.DataFrame, ms_draws: np.ndarray) -> pd.DataFrame:
    t = d[["company", "sector", "ev_ebitda", "cvar_p50", "cost_ebitda_p50"]].copy()
    # decomposition of the score: valuation residual (non-carbon) and carbon adjustment (-(z - sector mean))
    t["residual_controls"] = smf.ols(f"y ~ {CONTROLS}", d).fit().resid.to_numpy()
    t["carbon_adjustment"] = -(d["z"] - d.groupby("sector")["z"].transform("mean")).to_numpy()
    t["ms_p50"] = np.median(ms_draws, axis=0)
    t["ms_p5"] = np.percentile(ms_draws, 5, axis=0)
    t["ms_p95"] = np.percentile(ms_draws, 95, axis=0)
    t["prob_overvalued"] = (ms_draws > 0).mean(axis=0)
    # sector-neutral long/short: in each sector, short the highest score and long the lowest,
    # only when the 90% interval of the score excludes zero
    t["signal"] = "neutral"
    for _, g in t.groupby("sector"):
        hi, lo = g["ms_p50"].idxmax(), g["ms_p50"].idxmin()
        if t.loc[hi, "ms_p5"] > 0:
            t.loc[hi, "signal"] = "short"
        if t.loc[lo, "ms_p95"] < 0:
            t.loc[lo, "signal"] = "long"
    return t.sort_values(["sector", "ms_p50"], ascending=[True, False])
