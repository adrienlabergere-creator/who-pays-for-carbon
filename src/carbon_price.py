"""EU ETS price history and simulated price paths (reuses the Lab 5 price model)."""
import numpy as np
import pandas as pd

from . import config as C


def load_prices() -> pd.DataFrame:
    """Daily EU ETS primary-market price from ICAP -> yearly mean, plus the last observed price."""
    f = next(C.RAW.glob("icap-graph-price-data-*.csv"))
    icap = pd.read_csv(f, header=1)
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
    return {"annual": annual, "sigma": sigma, "sigma_annual_changes": sigma_annual_changes,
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


def simulate_paths(scenario: str, n: int, rng: np.random.Generator, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (years, prices[n, T]). Log-normal shocks with the post-2018 volatility, cumulated over time
    (a random walk in logs around the scenario centre, so the spread widens with the horizon)."""
    years = np.arange(C.FIRST_YEAR, C.LAST_YEAR + 1)
    if scenario == "Market":
        centre = futures_curve(years)                          # the market's own forward price for each year
    else:
        centre = scenario_centre(C.PRICE_SCENARIOS[scenario], C.EUA_FUTURES_CURVE[C.FIRST_YEAR], years)
    # random walk in logs: the variance grows with the time to each December (1 month for Dec 2026)
    horizon = (years - C.FIRST_YEAR) + 1 / 12
    step_var = np.diff(np.concatenate([[0.0], horizon]))
    shocks = (rng.normal(0.0, 1.0, size=(n, len(years))) * np.sqrt(step_var)[None, :] * cal["sigma"]).cumsum(axis=1)
    # mean-zero in logs means the median path follows the centre
    return years, centre[None, :] * np.exp(shocks)


def scenario_names():
    return ["Market"] + list(C.PRICE_SCENARIOS)
