# Climate Exposure & Mispricing Score for European hard-to-abate sectors

Semester project for *Research and Emerging Topics in Data Science: Climate Risks* (AIDAMS, CentraleSupélec / ESSEC, Fall 2026).
Team: Oscar Moulet, Adrien Labergere, Lucas Magret Delord, Louis Bettelli. Role: **Climate Risk Analyst (finance / quant)**.

> **Research question.** Does the market correctly price carbon-transition risk across sectors, and can we build a
> quantitative mispricing score, with uncertainty estimated by Monte Carlo simulation, to measure it?

Universe: 37 listed companies in aviation (10), shipping (10), cement (8) and cars (9).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py            # full run, about 1 minute
python main.py --quick    # fewer simulations, for a fast check
```

`main.py` is the single entry point. It rebuilds everything in `data/processed/`, `results/tables/`,
`results/figures/` and `paper/tables/` from the raw files. The seed is fixed (`src/config.py`), so the numbers in the
paper are reproduced exactly.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| 1 | `src/data_processing.py` | Reads the EU ETS Union Registry files, recovers complete 2025 emissions, maps registry accounts to listed groups (`data/mappings/operator_to_company.csv`), joins market data (converted to EUR) and ICCT car-fleet data. Writes `data/processed/companies.csv` and the audit trail `operators_matched.csv`. |
| 2 | `src/carbon_price.py` | EUA price history (ICAP), volatility estimate and simulated price paths for 4 scenarios: Market (random walk from the last price) and 50 / 100 / 150 EUR/t in 2030. |
| 3 | `src/exposure.py` | **Stage 1.** Monte Carlo (5,000 draws per scenario) of each firm's net carbon cost 2026-2035: emissions decline, paid share (free allocation and CBAM phase-out for cement), carbon price, pass-through; fleet-target penalties for cars. Outputs cost/EBITDA in 2030 and **Climate VaR** (PV of net costs / EV). |
| 4 | `src/valuation.py` | **Stage 2.** Regression of log EV/EBITDA on log(1 - Climate VaR) with sector effects, leverage, growth and region (theta = 1 means full pricing, 0 means none); bootstrap and Monte Carlo propagation; sector-neutral **mispricing score** with a 90% interval and long/short flags. |
| 5 | `src/visualization.py`, `src/report_tables.py` | Figures (`results/figures/`) and LaTeX tables for the paper (`paper/tables/`). |

All modelling assumptions (distributions, pass-through ranges, CBAM factors, discount rate, scenarios) are in
`src/config.py`, each with its justification.

## Input data (`data/raw/`)

| File | Source | Content |
|---|---|---|
| `verified_emissions_2025_en.xlsx` | European Commission, Union Registry (extract 1 April 2026) | Allocation and verified emissions per installation, aircraft operator and shipping company, 2008-2025 |
| `compliance_2025_code_en.xlsx` | European Commission, Union Registry (October 2026) | Cumulative phase-4 verified emissions (complete), used to recover late 2025 reports |
| `market_data_2026-12-04.csv` | stockanalysis.com (S&P Global Market Intelligence), 4 Dec 2026 | Market cap, EV, EV/EBITDA, debt, cash, 3-year revenue growth forecast |
| `auto_fleet_2025.csv` | ICCT European Market Monitor 2025 and press release (Jan 2026) | Fleet CO2, targets, market share and BEV share by car group |
| `icap-graph-price-data-*.csv` | ICAP Allowance Price Explorer | Daily EUA prices (primary market) |
| `eu-ets-sector-emissions.csv` | EEA, from the EU Transaction Log | Sector totals (used in Lab 5) |

FX: ECB reference rates of 3 December 2026 (`src/config.py`).
The registry files can be downloaded again from the Union Registry page of the European Commission (climate.ec.europa.eu).

## Outputs

* `results/tables/stage1_exposure.csv`: cost/EBITDA and Climate VaR (median, 5% and 95%) by company and scenario. This is the
  exposure table of the role.
* `results/tables/regressions.csv`, `summary.json`, `theta_draws.csv`: pricing test.
* `results/tables/mispricing.csv`: scores, their decomposition (valuation residual and carbon adjustment), intervals and signals.
* `results/tables/sensitivity.csv`: discount rate 6% / 10% and the 2030-2032 car-target averaging.
* `results/tables/coverage.csv`: share of EU ETS emissions covered by the universe.
* `paper/main.tex`: the Overleaf paper (upload the `paper/` folder together with `results/figures/`).

## Main results

* Median Climate VaR (Market scenario): aviation 20.5%, cement 8.7%, shipping 0.9%, cars 0.2% of enterprise value.
  At 150 EUR/t in 2030: aviation 38.1%, cement 17.7%.
* Pricing coefficient theta = 0.55 (HC3 s.e. 0.77, N = 36): neither "no pricing" nor "full pricing" can be rejected.
* Sector-neutral signals whose 90% interval excludes zero: short Ryanair; long Air France-KLM, CEMEX, Volvo Cars, Odfjell; short Ford, Hapag-Lloyd.
  These are research hypotheses, not investment recommendations.

## Known limitations

UK ETS not included; some cement plants unattributed (exposures are lower bounds); EBITDA and EV held constant;
random-walk price with 10-year horizon gives heavy upper tails; 36 observations give a low-power test. See section 5 of the paper.

## Repository layout

```
main.py                 single entry point
src/                    pipeline modules
data/raw/               raw inputs (registry, market, ICCT, ICAP)
data/mappings/          registry account -> listed company mapping, with confidence
data/processed/         generated company table and audit trail
results/                generated tables and figures
paper/                  Overleaf source of the paper
labs/                   Lab 5 notebook (sector-level first version of Stage 1)
```
