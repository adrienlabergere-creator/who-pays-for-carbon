# Who pays for carbon? Climate exposure and market-implied pass-through in European hard-to-abate sectors

Semester project for *Research and Emerging Topics in Data Science: Climate Risks* (AIDAMS, CentraleSupélec / ESSEC, Fall 2026).
Team: Oscar Moulet, Adrien Labergere, Lucas Magret Delord, Louis Bettelli. Role: **Climate Risk Analyst (finance / quant)**.

> **Research question.** Does the market price carbon-transition risk across sectors, and where does it not? The key
> quantity is the pass-through: the share of the carbon cost that firms recover from customers. We measure each firm's
> exposure by Monte Carlo and infer from weekly returns the pass-through that the market prices.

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
| 1 | `src/data_processing.py`, `src/uk_ets.py`, `src/tpi.py` | Reads the EU ETS and UK ETS registry files, recovers complete 2025 emissions, maps accounts to listed groups (`data/mappings/operator_to_company.csv`), joins market data (EUR), ICCT car fleets and TPI company targets. |
| 1b | `src/validation.py` | Cross-check of cement emissions and plant ownership against Climate TRACE. |
| 2 | `src/carbon_price.py` | EUA price model: log-normal random walk with the volatility of 52-week changes of the EUA future (Student-t shocks as a robustness check), centred on the futures curve or on 50 / 100 / 150 EUR/t in 2030; out-of-sample back-test. |
| 3 | `src/exposure.py` | **Stage 1.** Monte Carlo (5,000 draws) of net carbon cost 2026-2035: EU and UK allowances, free allocation and CBAM, ReFuelEU / UK SAF mandates, FuelEU Maritime, car fleet penalties, and pass-through of the opportunity cost of all allowances (calibrated on ex-post studies). Outputs cost/EBITDA 2030 and **Climate VaR** (PV / EV). |
| 4 | `src/valuation.py` | Test 1 (levels): log forward EV/EBITDA on log(1 - Climate VaR) with controls; bootstrap and Monte Carlo propagation. |
| 4b | `src/carbon_beta.py` | Test 2 (weekly returns 2021-2026): pooled carbon-beta test (kappa), **market-implied pass-through by sector**, pricing gap, sector-neutral long/short portfolio. Firm-specific market, Brent and TTF loadings; s.e. clustered by week. |
| 5 | `src/visualization.py`, `src/report_tables.py` | Figures (`results/figures/`) and LaTeX tables for the paper (`paper/tables/`). |

All modelling assumptions (distributions, pass-through ranges with their sources, CBAM factors, SAF premia, discount
rate, scenarios) are in `src/config.py`.

## Input data (`data/raw/`)

| File | Source | Content |
|---|---|---|
| `verified_emissions_2025_en.xlsx` | European Commission, Union Registry (extract 1 April 2026) | Allocation and verified emissions per installation, aircraft operator and shipping company, 2008-2025 |
| `compliance_2025_code_en.xlsx` | European Commission, Union Registry (October 2026) | Cumulative phase-4 verified emissions (complete), used to recover late 2025 reports |
| `bloomberg_export_2026-12-04.xlsx` | Bloomberg, 4 Dec 2026 | Forward EV/EBITDA and EBITDA (BF), sales forecasts, EV, net debt, market cap; weekly total-return indices in EUR 2018-2026 for the 37 stocks, Stoxx 600, MSCI World, Stoxx Autos and the EUA future (MO1 Comdty). The EUA futures curve (settlement 3 Dec 2026) is in `src/config.py`. |
| `data/mappings/universe.csv` | Our sample definition | The 37 companies, their sector and headquarters country |
| `auto_fleet_2025.csv` | ICCT European Market Monitor 2025 and press release (Jan 2026) | Fleet CO2, targets, market share and BEV share by car group |
| `icap-graph-price-data-*.csv` | ICAP Allowance Price Explorer | Daily EUA prices (primary market) |
| `eu-ets-sector-emissions.csv` | EEA, from the EU Transaction Log | Sector totals (used in Lab 5) |
| `uk_ets_compliance_2026.xlsx`, `uk_ets_oha_allocations_2025.xlsx` | UK ETS Registry public reports | UK verified emissions 2024-2025 and free allocation by account |
| `climatetrace_cement_europe.tsv` | Climate TRACE API v6, 4 Dec 2026 | European cement plants, owners and estimated emissions (validation) |
| `tpi/` (not in the repository) | TPI Centre (LSE), downloaded 5 Dec 2026 under its terms of use | Carbon Performance and Management Quality assessments |

FX: ECB reference rates of 3 December 2026 (`src/config.py`).

**Bloomberg and TPI data are not in the public repository** (Bloomberg's terms do not allow redistribution). To rerun the pipeline,
put `bloomberg_export_2026-12-04.xlsx` in `data/raw/`: it is produced by `data/bloomberg_request.xlsx` on any Bloomberg
terminal (Refresh, paste as values, save). The derived results are committed in `results/`.
The registry files can be downloaded again from the Union Registry page of the European Commission (climate.ec.europa.eu).

## Outputs

* `results/tables/stage1_exposure.csv`: cost/EBITDA, Climate VaR (median, 5% and 95%), stranded-asset probability and
  year, pro-forma leverage, by company and scenario. This is the exposure table of the role (also shown in an interactive
  dashboard built from these CSVs).
* `results/tables/implied_pass_through.csv`, `pricing_gap.csv`: market-implied pass-through by sector and pricing gap by firm.
* `results/tables/regressions.csv`, `summary.json`, `theta_draws.csv`: pricing test.
* `results/tables/mispricing.csv`: scores, their decomposition (valuation residual and carbon adjustment), intervals and signals.
* `results/tables/sensitivity.csv`: discount rate 6% / 10% and the 2030-2032 car-target averaging.
* `results/tables/coverage.csv`: share of EU ETS emissions covered by the universe.
* `paper/main.tex`: the Overleaf paper (upload the `paper/` folder together with `results/figures/`).

## Main results

* Median Climate VaR (Market scenario): aviation 13.3%, cement 14.6%, shipping 1.5% of enterprise value, cars 0.6% of
  equity value. Cement rises from 5.7% at 50 EUR/t to 20.6% at 150 EUR/t; airlines barely move, because they pass most
  of the allowance cost on and their remaining exposure is the SAF premium.
* Stranded assets (net carbon cost > 25% of EBITDA in a year before 2035): at 150 EUR/t five cement producers have a
  probability above 50% (Buzzi 79%, crossing in 2032 on the median path); no airline above 35%.
* Credit: carbon costs raise net debt / EBITDA by at most 0.3x at 150 EUR/t; no firm below a 3.0x covenant crosses it
  with more than 5% probability.
* Market-implied pass-through (weekly returns 2021-2026): aviation 0.90 (90% CI 0.87-0.93), close to ex-post estimates
  of about 1; shipping 1.08 (0.99-1.17); cement 0.74 (0.68-0.81), against 20-40% measured on cement prices.
* Pricing gap (value resting on pass-through above the evidence): median 25% of market cap in cement (Buzzi 36%, Titan
  31%, Heidelberg 26%) and 21-38% for network airlines (Air France-KLM, Finnair, Lufthansa); 4-7% for Ryanair and easyJet.
* Test 1 (27 firms): theta = 1.17 (s.e. 1.01), uninformative. Pooled kappa = -0.25 (0.09). Long/short high-minus-low
  Climate VaR: -5.4% a year since 2021 (t = -1.3).
* Robust to fat-tailed (Student-t) carbon-price shocks, energy factors, the 2018-2026 sample, discount rate 6-10%, the car-target averaging proposal and firms
  meeting their TPI targets (which need 2-3 times the intensity cuts achieved since 2019).

## Known limitations

Anything that makes high-exposure firms gain when the EUA rises (activity, CBAM protection) is read as pass-through: an
event study on ETS and CBAM announcements would isolate it. No demand response to higher prices; static EBITDA and EV;
shipping coverage 8%; test 1 has 27 observations. See section 5 of the paper.
