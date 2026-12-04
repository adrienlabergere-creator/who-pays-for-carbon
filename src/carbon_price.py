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


def calibrate():
    daily = load_prices()
    annual = daily.groupby("year")["price"].mean()
    lo, hi = C.PRICE_VOL_WINDOW
    sigma = np.diff(np.log(annual.loc[lo:hi].to_numpy())).std(ddof=1)
    p_base = annual.loc[C.BASE_YEAR]                         # 2025 average
    p_last = daily["price"].iloc[-1]                         # latest observation (Oct 2026)
    return {"annual": annual, "sigma": sigma, "p_base": p_base, "p_last": p_last,
            "last_date": daily["date"].iloc[-1]}


def scenario_centre(level_2030: float, p_start: float, years: np.ndarray) -> np.ndarray:
    """Linear path from the base-year price to the 2030 level, then +2%/year."""
    out = []
    for y in years:
        if y <= C.KEY_YEAR:
            w = (y - C.BASE_YEAR) / (C.KEY_YEAR - C.BASE_YEAR)
            out.append(p_start + w * (level_2030 - p_start))
        else:
            out.append(level_2030 * (1 + C.POST_2030_PRICE_GROWTH) ** (y - C.KEY_YEAR))
    return np.array(out)


def simulate_paths(scenario: str, n: int, rng: np.random.Generator, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (years, prices[n, T]). Log-normal shocks with the post-2018 volatility, cumulated over time
    (a random walk in logs around the scenario centre, so the spread widens with the horizon)."""
    years = np.arange(C.FIRST_YEAR, C.LAST_YEAR + 1)
    if scenario == "Market":
        centre = np.full(len(years), cal["p_last"])            # no drift: today's price is the best guess
    else:
        centre = scenario_centre(C.PRICE_SCENARIOS[scenario], cal["p_base"], years)
    shocks = rng.normal(0.0, cal["sigma"], size=(n, len(years))).cumsum(axis=1)
    # mean-zero in logs means the median path follows the centre
    return years, centre[None, :] * np.exp(shocks)


def scenario_names():
    return ["Market"] + list(C.PRICE_SCENARIOS)
