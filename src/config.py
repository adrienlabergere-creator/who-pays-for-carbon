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

# ReFuelEU Aviation, Regulation (EU) 2023/2405: minimum SAF share of fuel supplied at EU airports, and its synthetic
# (e-fuel) sub-mandate. Applied to the fuel behind each airline's EU ETS emissions (a lower bound: the mandate also
# covers fuel for flights leaving the EU). SAF is zero-rated in the ETS, so the blended share saves allowances.
SAF_SHARE = {2025: 0.02, 2030: 0.06, 2032: 0.06, 2035: 0.20}               # step function, as FUELEU_TARGET
SAF_SYNTH_SHARE = {2025: 0.0, 2030: 0.012, 2032: 0.02, 2035: 0.05}
# UK SAF Mandate (2% in 2025 rising linearly to 10% in 2030 and 15% in 2035), applied to UK ETS fuel
UK_SAF_SHARE = {2025: 0.02, 2030: 0.10, 2035: 0.15}
# Premium over fossil jet fuel, EUR per tonne of SAF, Uniform. EASA reference prices 2025: aviation biofuel 1,925 vs
# jet 640 EUR/t (premium ~1,285); Platts premium 1,100-1,800 USD/t in 2026. eSAF: EASA reference 7,695 EUR/t in
# 2024 (a premium near 7,000), expected to fall with scale; the range assumes a premium of 2,000-5,000 EUR/t over
# 2030-2035.
SAF_BIO_PREMIUM_EUR_T = (800.0, 1600.0)
SAF_SYNTH_PREMIUM_EUR_T = (2000.0, 5000.0)
CO2_PER_T_JET = 3.16              # tCO2 per tonne of jet fuel (ETS emission factor)

# UK ETS. Price: EUA path times the UKA/EUA ratio. 2026 ratio from the UK ETS Authority 2027 carbon price
# (GBP 59.69, the average 2027 UKA December future over the year to Nov 2026 = 71.6 EUR) / EUA Dec-27 (88.54).
# EU-UK linking talks: the ratio converges to Uniform(0.81, 1.0) by 2029 (1.0 = linked markets).
UKA_EUA_RATIO_2026 = 59.69 / 0.8340 / 88.54
UKA_EUA_RATIO_2029 = (UKA_EUA_RATIO_2026, 1.0)
# UK free allocation: aviation assumed zero from 2026 as in the EU; CBAM sectors (cement) phased out from 2027 and
# aligned with the EU trajectory from 2028 (UK-EU CBAM accord), so the EU CBAM factor is reused.

# ---------------------------------------------------------------- uncertain inputs (Monte Carlo distributions)
# Triangular (low, mode, high) for the annual decline of regulated emissions, by sector. Judgement calls anchored on
# 2021-2025 registry trends: cement -7%/yr over 2021-25 (demand-driven), aviation +2.5%/yr after COVID,
# shipping too short to estimate. The mode assumes slower decarbonisation than the 2021-25 cement fall.
EMISSION_DECLINE = {"aviation": (-0.01, 0.01, 0.03),
                    "shipping": (0.00, 0.02, 0.05),
                    "cement": (0.01, 0.025, 0.05)}

# Uniform (low, high) share of the carbon cost passed on to customers. Justification in the paper (section 3.3).
# Pass-through applies to the opportunity cost of ALL emissions (free allowances included), as in the empirical
# literature: firms price the marginal allowance at the market price whether it was bought or received for free.
# Aviation: Santonja, Teixido & Zaklan (2023) estimate ~100% on ETS routes; network carriers compete with non-EU hubs
# on connecting traffic (CE Delft 2026: up to 85% of an extended ETS cost absorbed on long-haul) -> lower range.
# Cement: 20-40% (CE Delft & Oeko-Institut 2015, ex-post study for the Commission).
PASS_THROUGH = {"aviation": (0.70, 1.00),           # point-to-point short-haul carriers
                "aviation_network": (0.50, 0.90),   # hub carriers: Lufthansa, AF-KLM, IAG, Finnair
                "shipping_container": (0.50, 1.00),  # explicit ETS surcharges
                "shipping_tanker": (0.60, 1.00),     # time-charter clauses put the ETS cost on the charterer
                "shipping_roro": (0.40, 0.90),       # ferries and car carriers: surcharges, more competition
                "cement": (0.20, 0.40),
                "automotive": (0.00, 0.50)}   # penalty mostly absorbed in margins / discounts on EVs

NETWORK_CARRIERS = ["Lufthansa", "Air France-KLM", "IAG", "Finnair"]
# Stranded-asset indicator: a firm is "stranded" in a year when its net carbon cost exceeds this share of EBITDA
# (EBITDA held at the forward consensus); credit exposure: pro-forma net debt / (EBITDA - net carbon cost 2030)
# against a typical bank covenant.
STRANDED_THRESHOLD = 0.25
LEVERAGE_COVENANT = 3.0
PRICE_SHOCKS = "normal"           # main: log-normal shocks with the empirical sigma; "student" = fat-tailed robustness
                                  # (a Student-t fitted to one-year changes covers the one-year back-test better, but
                                  # its tails compound over ten years into implausible prices, >1,000 EUR/t in 2035)
# Firm-specific decline from TPI targets (robustness): intensity CAGR 2025-2030 targeted, minus activity growth
TPI_DECLINE = False              # set by main.py for the robustness run
ACTIVITY_GROWTH = {"aviation": 0.03, "shipping": 0.02, "cement": 0.0}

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
