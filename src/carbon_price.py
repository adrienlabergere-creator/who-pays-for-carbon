"""EU ETS price history and simulated price paths."""
import numpy as np
import pandas as pd

from . import config as C


def load_prices() -> pd.DataFrame:
    """Daily EU ETS primary-market price from ICAP (one row per day, with its year)."""
    files = sorted(C.RAW.glob("icap-graph-price-data-*.csv"))
    if not files:
        raise FileNotFoundError(f"ICAP price file missing: expected {C.RAW / 'icap-graph-price-data-*.csv'}")
    icap = pd.read_csv(files[-1], header=1)
    daily = pd.DataFrame({"date": pd.to_datetime(icap["Date"]),
                          "price": icap.iloc[:, 4].fillna(icap.iloc[:, 9])}).dropna()   # until 2018 / from 2019
    daily["year"] = daily["date"].dt.year
    return daily


def weekly_eua() -> pd.Series:
    """Front-December EUA future, weekly (Bloomberg MO1 Comdty), 2018-2026."""
    from .data_processing import load_weekly
    return load_weekly()["EUA futures continuous"].dropna()


def futures_curve(years) -> np.ndarray:
    """Dec futures settlement per year; after the last listed year, the 2030-2032 growth rate continues."""
    curve = C.EUA_FUTURES_CURVE
    last = max(curve)
    g = (curve[last] / curve[C.KEY_YEAR]) ** (1 / (last - C.KEY_YEAR)) - 1
    return np.array([curve[y] if y in curve else curve[last] * (1 + g) ** (y - last) for y in years])


def calibrate():
    daily = load_prices()
    annual = daily.groupby("year")["price"].mean()
    lo, hi = C.PRICE_VOL_WINDOW
    sigma_annual_changes = np.diff(np.log(annual.loc[lo:hi].to_numpy())).std(ddof=1)
    eua = weekly_eua()
    sigma = np.log(eua).diff(52).dropna().std(ddof=1)        # overlapping 52-week log changes
    sigma_weekly_scaled = np.log(eua).diff().dropna().std(ddof=1) * np.sqrt(52)
    # Student-t fitted (location 0) to the same 52-week log changes, for the fat-tailed robustness run
    from scipy.stats import t as student
    t_df, _, t_scale = student.fit(np.log(eua).diff(52).dropna().to_numpy(), floc=0)
    return {"t_df": float(max(t_df, 2.5)), "t_scale": float(t_scale), "annual": annual, "sigma": sigma,
            "sigma_annual_changes": sigma_annual_changes,
            "sigma_weekly_scaled": sigma_weekly_scaled, "n_52w": int(np.log(eua).diff(52).notna().sum()),
            "p_base": annual.loc[C.BASE_YEAR], "p_last": float(eua.iloc[-1]), "last_date": eua.index[-1],
            "eua_weekly": eua}


def scenario_centre(level_2030: float, p_start: float, years: np.ndarray) -> np.ndarray:
    """Linear path from the 2026 futures price to the 2030 level, then +2%/year."""
    out = []
    for y in years:
        if y <= C.KEY_YEAR:
            w = (y - C.FIRST_YEAR) / (C.KEY_YEAR - C.FIRST_YEAR)
            out.append(p_start + w * (level_2030 - p_start))
        else:
            out.append(level_2030 * (1 + C.POST_2030_PRICE_GROWTH) ** (y - C.KEY_YEAR))
    return np.array(out)


def simulate_paths(scenario: str, n: int, rng: np.random.Generator, cal: dict,
                   shocks: str | None = None, mean_correction: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (years, prices[n, T]). Log-normal shocks with the post-2018 volatility, cumulated over time
    (a random walk in logs around the scenario centre, so the spread widens with the horizon).
    shocks: "normal" (main) or "student" (fat-tailed robustness); None uses config.PRICE_SHOCKS.
    mean_correction: if True, the mean path (not the median) follows the centre;
    None uses config.PRICE_MEAN_CORRECTION."""
    shocks = C.PRICE_SHOCKS if shocks is None else shocks
    mean_correction = C.PRICE_MEAN_CORRECTION if mean_correction is None else mean_correction
    if shocks not in ("normal", "student"):
        raise ValueError(f"unknown price shock distribution: {shocks!r}")
    years = np.arange(C.FIRST_YEAR, C.LAST_YEAR + 1)
    if scenario == "Market":
        centre = futures_curve(years)                          # the market's own forward price for each year
    else:
        centre = scenario_centre(C.PRICE_SCENARIOS[scenario], C.EUA_FUTURES_CURVE[C.FIRST_YEAR], years)
    # random walk in logs: the variance grows with the time to each December (1 month for Dec 2026)
    horizon = (years - C.FIRST_YEAR) + 1 / 12
    step_var = np.diff(np.concatenate([[0.0], horizon]))
    if shocks == "student":
        z = rng.standard_t(cal["t_df"], size=(n, len(years))) * cal["t_scale"]
    else:
        z = rng.normal(0.0, 1.0, size=(n, len(years))) * cal["sigma"]
    log_dev = (z * np.sqrt(step_var)[None, :]).cumsum(axis=1)
    # mean-zero in logs means the median path follows the centre (the mean path is then above it)
    # (the correction applies to the Market scenario only: the 50/100/150 scenarios are defined by their centre)
    if mean_correction and scenario == "Market" and shocks == "normal":
        log_dev = log_dev - 0.5 * cal["sigma"] ** 2 * np.cumsum(step_var)[None, :]     # mean path = centre
    return years, centre[None, :] * np.exp(log_dev)


def scenario_names():
    return ["Market"] + list(C.PRICE_SCENARIOS)


def backtest(min_weeks=104, horizon=52, level=0.90):
    """Out-of-sample check of the price model (back-test on weekly data): at each week t, the model predicts
    a log-normal 52-week-ahead distribution centred on the current price with the volatility estimated on data up to
    t only. Returns the share of realised prices inside the central 90% interval and inside the 50% interval."""
    from scipy.stats import norm
    from scipy.stats import t as student
    lp = np.log(weekly_eua())
    hits = {"normal": ([], []), "student": ([], [])}
    for t in range(min_weeks, len(lp) - horizon):
        past = lp.iloc[: t + 1].diff(52).dropna().to_numpy()
        x = lp.iloc[t + horizon] - lp.iloc[t]
        sig = past.std(ddof=1)
        hits["normal"][0].append(abs(x) <= norm.ppf(0.5 + level / 2) * sig)
        hits["normal"][1].append(abs(x) <= norm.ppf(0.75) * sig)
        df, _, sc = student.fit(past, floc=0)
        df = max(df, 2.5)
        hits["student"][0].append(abs(x) <= student.ppf(0.5 + level / 2, df) * sc)
        hits["student"][1].append(abs(x) <= student.ppf(0.75, df) * sc)
    out = {"n": len(hits["normal"][0]), "first_forecast": lp.index[min_weeks].date().isoformat()}
    for k, (h90, h50) in hits.items():
        out[f"coverage90_{k}"] = float(np.mean(h90))
        out[f"coverage50_{k}"] = float(np.mean(h50))
    return out
