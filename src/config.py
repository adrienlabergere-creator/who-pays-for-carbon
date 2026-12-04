"""Paths, assumptions and scenario definitions shared by the whole pipeline.

Every number that is a modelling choice (and not data) lives here, with its source or its justification,
so that a reader can change one assumption and rerun `python main.py`.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MAPPINGS = ROOT / "data" / "mappings"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"

SEED = 42
N_SIMS = 5_000

# ---------------------------------------------------------------- dates
BASE_YEAR = 2025                    # last year with complete EU ETS data
FIRST_YEAR, LAST_YEAR = 2026, 2035  # explicit simulation horizon (then a terminal value for ETS sectors)
KEY_YEAR = 2030                     # year used for the "cost / EBITDA" exposure metric
MARKET_DATE = "2026-12-04"          # snapshot of market data (stockanalysis.com, S&P Global Market Intelligence)

# ---------------------------------------------------------------- FX (ECB reference rates, 3 Dec 2026, units per EUR)
FX_PER_EUR = {"EUR": 1.0, "USD": 1.0827, "GBP": 0.8340, "NOK": 10.6770, "DKK": 7.4733,
              "CHF": 0.9187, "SEK": 11.2225, "KRW": 1430.79, "JPY": 173.61}
BLOOMBERG_FILE = "bloomberg_export_2026-12-04.xlsx"   # snapshot (forward multiples) + weekly total returns in EUR

# ---------------------------------------------------------------- valuation
DISCOUNT_RATE = 0.08                # flat cost of capital used to discount carbon costs (sensitivity 6-10%)
DISCOUNT_RATE_RANGE = (0.06, 0.10)

# ---------------------------------------------------------------- carbon price scenarios (EUR/t)
# ICE EUA December futures, settlement of 3 Dec 2026 (Bloomberg CT, MO1 Comdty). The "Market" scenario is centred
# on this curve (the market's own price for each year), extended after 2032 at the 2030-2032 growth rate.
EUA_FUTURES_CURVE = {2026: 85.34, 2027: 88.54, 2028: 91.90, 2029: 95.49, 2030: 99.19, 2031: 102.99, 2032: 107.99}
# The course asks for a 50-150 /t sensitivity. Each deterministic scenario moves linearly from the 2025 average
# price to its 2030 level, then grows 2%/year. The "Market" scenario is a driftless lognormal random walk from the
# latest observed price, i.e. the Lab 5 price model.
PRICE_SCENARIOS = {"Low (50 EUR/t in 2030)": 50.0,
                   "Central (100 EUR/t in 2030)": 100.0,
                   "High (150 EUR/t in 2030)": 150.0}
POST_2030_PRICE_GROWTH = 0.02
PRICE_VOL_WINDOW = (2018, 2025)     # annual log-changes (Lab 5 estimate, kept as a cross-check)
# Main volatility estimate: standard deviation of overlapping 52-week log changes of the EUA front-December future,
# weekly Bloomberg data 2018-2026 (about 415 observations instead of 7 annual changes).

# ---------------------------------------------------------------- regulation
# CBAM: share of free allocation kept by CBAM sectors (cement), Regulation (EU) 2023/956, art. 31 / ETS Dir. art. 10a(1a)
CBAM_FREE_ALLOC_FACTOR = {2025: 1.0, 2026: 0.975, 2027: 0.95, 2028: 0.90, 2029: 0.775, 2030: 0.515,
                          2031: 0.39, 2032: 0.265, 2033: 0.14, 2034: 0.0, 2035: 0.0}
# Maritime: share of verified emissions to surrender (40% for 2024, 70% for 2025, 100% from 2026)
MARITIME_PHASE_IN = {2024: 0.40, 2025: 0.70}
# Aviation: free allocation ends in 2026 (full auctioning); the 20 M SAF allowances are ignored.

# Cars: fleet targets, Regulation (EU) 2019/631 as amended by 2023/851 (93.6 g/km 2025-29, 49.5 g/km 2030-34)
CAR_TARGET_2025 = 93.6
CAR_TARGET_2030 = 49.5
CAR_PENALTY_EUR_PER_G = 95.0        # excess emissions premium per g/km per new car
EU_CAR_REGISTRATIONS = 10.8e6       # EEA provisional 2025 (EU + NO + IS)
EU_BEV_SHARE_2025 = 0.189           # EEA provisional 2025
ICE_REFERENCE_G_KM = 125.0          # to back out a BEV-equivalent share where it is not published (Volvo Cars, Ford)

# FuelEU Maritime, Regulation (EU) 2023/1805: GHG-intensity reduction of the energy used on board vs 2020
FUELEU_TARGET = {2025: 0.02, 2030: 0.06, 2035: 0.145}     # applies until the next step
FUELEU_BIO_SAVING = 0.80          # a drop-in biofuel cuts well-to-wake intensity by about 80%
FUELEU_PREMIUM_EUR_T = (300.0, 800.0)   # extra cost of biofuel per tonne of fuel equivalent, Uniform
CO2_PER_T_FUEL = 3.15             # tCO2 per tonne of marine fuel (VLSFO/MGO emission factor)

# ---------------------------------------------------------------- uncertain inputs (Monte Carlo distributions)
# Triangular (low, mode, high) for the annual decline of regulated emissions, by sector. Judgement calls anchored on
# 2021-2025 registry trends: cement -7%/yr over 2021-25 (demand-driven), aviation +2.5%/yr after COVID,
# shipping too short to estimate. The mode assumes slower decarbonisation than the 2021-25 cement fall.
EMISSION_DECLINE = {"aviation": (-0.01, 0.01, 0.03),
                    "shipping": (0.00, 0.02, 0.05),
                    "cement": (0.01, 0.025, 0.05)}

# Uniform (low, high) share of the carbon cost passed on to customers. Justification in the paper (section 3.3).
PASS_THROUGH = {"aviation": (0.30, 0.80),     # partial: low-cost competition, non-EU hubs
                "shipping_container": (0.50, 1.00),  # explicit ETS surcharges
                "shipping_tanker": (0.60, 1.00),     # time-charter clauses put the ETS cost on the charterer
                "shipping_roro": (0.40, 0.90),       # ferries and car carriers: surcharges, more competition
                "cement": (0.20, 0.70),       # CBAM protects margins from 2026 but exports are exposed
                "automotive": (0.00, 0.50)}   # penalty mostly absorbed in margins / discounts on EVs

SHIPPING_SEGMENT = {"Maersk": "shipping_container", "Hapag-Lloyd": "shipping_container", "ZIM": "shipping_container",
                    "Wallenius Wilhelmsen": "shipping_roro", "Hoegh Autoliners": "shipping_roro",
                    "DFDS": "shipping_roro", "Stolt-Nielsen": "shipping_tanker",
                    "d'Amico International Shipping": "shipping_tanker", "TORM": "shipping_tanker",
                    "Odfjell": "shipping_tanker"}

# Cars: EU battery-electric share in 2030 ~ Triangular; firms keep their 2025 gap to the market average.
EU_BEV_SHARE_2030 = (0.35, 0.50, 0.70)
# Cost of compliance per g/km and car as a share of the 95 EUR penalty (pooling credits are cheaper than fines).
CAR_COMPLIANCE_PRICE_SHARE = (0.40, 1.00)
# Car policy scenarios: current law (annual 2030 target) or the Dec. 2025 Commission proposal (2030-2032 averaging)
CAR_POLICY = "current_law"

# Companies excluded from the regression, with the reason
EXCLUDE_FROM_REGRESSION = {
    "Jet2": "EV/EBITDA of 1.4 (forward): customer prepayments are counted as cash, so EV is not comparable",
}
# Carmakers stay in Stage 1 but not in the valuation regression: their EV/EBITDA mixes industrial EV with
# captive-finance EBITDA (Bloomberg forward multiple of -0.5 for Volkswagen, 0.2 for Renault).
EXCLUDE_SECTORS_FROM_REGRESSION = ["automotive"]
