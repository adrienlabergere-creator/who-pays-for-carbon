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
| 2 | `src/carbon_price.py` | EUA price history, volatility (overlapping 52-week changes of the EUA future, weekly Bloomberg data) and simulated price paths for 4 scenarios: Market (centred on the ICE EUA futures curve) and 50 / 100 / 150 EUR/t in 2030. |
| 3 | `src/exposure.py` | **Stage 1.** Monte Carlo (5,000 draws per scenario) of each firm's net carbon cost 2026-2035: emissions decline, paid share (free allocation and CBAM phase-out for cement), carbon price, FuelEU Maritime compliance for ships, pass-through; fleet-target penalties for cars. Outputs cost/EBITDA in 2030 and **Climate VaR** (PV of net costs / EV). |
| 4 | `src/valuation.py` | **Stage 2, test 1 (levels).** Regression of log forward EV/EBITDA on log(1 - Climate VaR) with sector effects, leverage, growth and region (theta = 1 means full pricing, 0 means none), overall and by sector; bootstrap and Monte Carlo propagation; sector-neutral **mispricing score** with a 90% interval and long/short flags. |
| 4b | `src/carbon_beta.py` | **Stage 2, test 2 (changes).** Weekly returns 2021-2026: do shares move with the EUA price as much as Stage 1 predicts? Pooled panel with firm-specific market betas, kappa = 1 under full pricing, s.e. clustered by week. |
| 5 | `src/visualization.py`, `src/report_tables.py` | Figures (`results/figures/`) and LaTeX tables for the paper (`paper/tables/`). |

All modelling assumptions (distributions, pass-through ranges, CBAM factors, discount rate, scenarios) are in
`src/config.py`, each with its justification.

## Input data (`data/raw/`)

| File | Source | Content |
|---|---|---|
| `verified_emissions_2025_en.xlsx` | European Commission, Union Registry (extract 1 April 2026) | Allocation and verified emissions per installation, aircraft operator and shipping company, 2008-2025 |
| `compliance_2025_code_en.xlsx` | European Commission, Union Registry (October 2026) | Cumulative phase-4 verified emissions (complete), used to recover late 2025 reports |
| `bloomberg_export_2026-12-04.xlsx` | Bloomberg, 4 Dec 2026 | Forward EV/EBITDA and EBITDA (BF), sales forecasts, EV, net debt, market cap; weekly total-return indices in EUR 2018-2026 for the 37 stocks, Stoxx 600, MSCI World, Stoxx Autos and the EUA future (MO1 Comdty). The EUA futures curve (settlement 3 Dec 2026) is in `src/config.py`. |
| `market_data_2026-12-04.csv` | stockanalysis.com (S&P Global Market Intelligence), 4 Dec 2026 | Trailing multiples, used as a robustness check |
| `auto_fleet_2025.csv` | ICCT European Market Monitor 2025 and press release (Jan 2026) | Fleet CO2, targets, market share and BEV share by car group |
| `icap-graph-price-data-*.csv` | ICAP Allowance Price Explorer | Daily EUA prices (primary market) |
| `eu-ets-sector-emissions.csv` | EEA, from the EU Transaction Log | Sector totals (used in Lab 5) |

FX: ECB reference rates of 3 December 2026 (`src/config.py`).

**Bloomberg data are not in the public repository** (Bloomberg's terms do not allow redistribution). To rerun the pipeline,
put `bloomberg_export_2026-12-04.xlsx` in `data/raw/`: it is produced by `data/bloomberg_request.xlsx` on any Bloomberg
terminal (Refresh, paste as values, save). The derived results are committed in `results/`.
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

* Median Climate VaR (Market scenario, EUA futures curve): aviation 28.7%, cement 12.6%, shipping 1.5% of enterprise value,
  cars 0.6% of equity value. At 50 / 150 EUR/t in 2030: aviation 15.8% / 38.4%, cement 6.0% / 17.4%.
* Test 1 (levels, 27 firms, forward multiples): theta = 0.46 (HC3 s.e. 0.29); bootstrap 90% interval [-0.04, 1.01].
* Test 2 (weekly returns, 2021-2026, 11,372 firm-weeks): kappa = -0.05 (s.e. 0.06). Full pricing (kappa = 1) is rejected
  (p < 0.001) overall and in every sector: share prices do not move with the carbon price.
* Sector-neutral flags (90% interval excluding zero): long Air France-KLM, Vicat, ZIM; short Hapag-Lloyd.
  Research hypotheses, not investment recommendations.

## Known limitations

No energy factor (Brent, TTF) in test 2; UK ETS not included; some cement plants unattributed (exposures are lower bounds);
EBITDA and EV held constant; a 10-year random walk gives heavy upper tails; test 1 has 27 observations. See section 5 of the paper.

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
