# Who pays for carbon? Climate exposure and market-implied pass-through in European hard-to-abate sectors

Semester project for *Research and Emerging Topics in Data Science: Climate Risks* (AIDAMS, CentraleSupélec / ESSEC, Fall 2026).
Team: Adrien Labergere, Oscar Moulet, Lucas Magret Delord, Louis Bettelli. Role: **Climate Risk Analyst (finance / quant)**.

**Project site (interactive figures and explorer):** https://who-pays-for-carbon.streamlit.app · **Paper:** [`paper/main.pdf`](paper/main.pdf)

> **Research question.** Does the market price carbon-transition risk across sectors, and where does it not? The key
> quantity is the pass-through: the share of the carbon cost that firms recover from customers. We measure each firm's
> exposure by Monte Carlo and infer from weekly returns the pass-through that the market prices.

Universe: 28 listed companies in aviation (10), shipping (10) and cement (8), the sectors that pay for EU ETS allowances.
Carmakers, announced in the project definition, were left out: their CO2 fines do not depend on the carbon price.

## Quick start

Requirements: Python 3.10 to 3.13.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt                    # exact versions (or requirements.txt for ranges)
python main.py --check-data    # checks every input file, sheet, column and mapping; computes nothing
python main.py                 # full pipeline, about 1 minute
python main.py --quick         # reduced run, written to results/quick/ (git-ignored)
streamlit run app/streamlit_app.py   # the project site, on http://localhost:8501
python -m pytest               # tests (no private data needed: market data are synthetic)
ruff check . && ruff format --check .
```

`main.py` is the single entry point. It rewrites `data/processed/`, `results/tables/`, `results/figures/` and
`paper/tables/`. The seed is fixed (`src/config.py`), so the same inputs give the same numbers.

* **Viewing** the results needs nothing but the repository: they are committed (`results/tables`, `results/figures`,
  `paper/main.pdf`), and the site reads them.
* **Recomputing** needs the licensed Bloomberg export in `data/raw/` (see "Input data"); TPI is optional (without
  it the TPI robustness run is skipped). Recomputing does not recompile the PDF: compile `paper/main.tex` after a
  run (the LaTeX rows in `paper/tables/` are updated by it).

| File | Content |
|---|---|
| `requirements.txt` | Pipeline dependencies (version ranges) |
| `app/requirements.txt` | Site dependencies, pinned (installed by Streamlit Community Cloud) |
| `requirements-dev.txt` | Both, plus pytest and ruff |
| `requirements-lock.txt` | Exact versions of everything; installed by the CI |
| `pyproject.toml` | Configuration of ruff and pytest |

## Project site

The project site is a Streamlit app (`app/streamlit_app.py`), deployed on Streamlit Community Cloud at
https://who-pays-for-carbon.streamlit.app. It follows the paper: overview with the main figure, data, method with
the equations, an explorer of the exposure results (filters by sector, company and scenario, intervals, CSV
export), what share prices imply (implied pass-through, carbon betas, pricing gap and a calculator for one
company's bill), conclusions and limitations, and the paper itself with its citation.

* Every number comes from `results/tables/*.csv`, `summary.json`, `data/mappings/universe.csv`, the registry
  columns of `data/processed/companies.csv`, or the assumptions in `src/config.py`; no figure is typed into the
  interface. Interpretive sentences are shown only when the results support them (`_reading` in `app/steps.py`).
* The pipeline is never run by the site, and raw licensed files are never read or offered for download.
* A missing or malformed result file produces an explicit message on the page concerned; nothing is invented.
* `docs/index.html` (GitHub Pages) redirects to the site.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| 0 | `src/inputs.py` | Checks files, sheets and columns, then identifiers, matches between tables and finite values, before anything is written (`python main.py --check-data`). |
| 1 | `src/data_processing.py`, `src/uk_ets.py`, `src/tpi.py` | Reads the EU ETS and UK ETS registry files, recovers complete 2025 emissions, maps accounts to listed groups (`data/mappings/operator_to_company.csv`), joins Bloomberg market data (EUR) and TPI company targets. |
| 1b | `src/validation.py` | Cross-check of cement emissions and plant ownership against Climate TRACE. |
| 2 | `src/carbon_price.py` | EUA price model: log-normal random walk with the volatility of 52-week changes of the EUA future (Student-t shocks as a robustness check), centred on the futures curve or on 50 / 100 / 150 EUR/t in 2030; out-of-sample back-test. |
| 3 | `src/exposure.py` | **Stage 1.** Monte Carlo (5,000 draws) of net carbon cost 2026-2035: EU and UK allowances, free allocation and CBAM, ReFuelEU / UK SAF mandates, FuelEU Maritime, and pass-through of the opportunity cost of all allowances used (calibrated on ex-post studies). Outputs cost/EBITDA 2030 and **Climate VaR** (PV / EV). |
| 4 | `src/valuation.py` | Test 1 (levels): log forward EV/EBITDA on -log(1 + Climate VaR) with controls; bootstrap and Monte Carlo propagation. |
| 4b | `src/carbon_beta.py` | Test 2 (weekly returns 2021-2026): pooled carbon-beta test (kappa), **market-implied pass-through by sector**, pricing gap, sector-neutral long/short portfolio. Firm-specific market, Brent and TTF loadings; s.e. clustered by week. |
| 4c | `src/robustness.py` | Firm-level implied pass-through, leave-one-out and heterogeneity test, martingale-consistent price drift, cost model at the market-implied pass-through. Runs from the committed outputs: `python -m src.robustness`. |
| 5 | `src/visualization.py`, `src/report_tables.py` | Figures (`results/figures/`) and LaTeX tables for the paper (`paper/tables/`). |

All modelling assumptions (distributions, pass-through ranges with their sources, CBAM factors, SAF premia, discount
rate, scenarios) are in `src/config.py`.

## Input data (`data/raw/`)

| File | Source | Content |
|---|---|---|
| `verified_emissions_2025_en.xlsx` | European Commission, Union Registry (extract 1 April 2026) | Allocation and verified emissions per installation, aircraft operator and shipping company, 2008-2025 |
| `compliance_2025_code_en.xlsx` | European Commission, Union Registry (October 2026) | Cumulative phase-4 verified emissions (complete), used to recover late 2025 reports |
| `bloomberg_export_2026-12-04.xlsx` | Bloomberg, 4 Dec 2026 | Forward EV/EBITDA and EBITDA (BF), sales forecasts, EV, net debt, market cap; weekly total-return indices in EUR 2018-2026 for the 28 stocks, Stoxx 600, MSCI World, Stoxx Autos and the EUA future (MO1 Comdty). The EUA futures curve (settlement 3 Dec 2026) is in `src/config.py`. |
| `data/mappings/universe.csv` | Our sample definition | The 28 companies, their sector and headquarters country |
| `icap-graph-price-data-*.csv` | ICAP Allowance Price Explorer | Daily EUA prices (primary market) |
| `uk_ets_compliance_2026.xlsx`, `uk_ets_oha_allocations_2025.xlsx` | UK ETS Registry public reports | UK verified emissions 2024-2025 and free allocation by account |
| `climatetrace_cement_europe.tsv` | Climate TRACE API v6, 4 Dec 2026 | European cement plants, owners and estimated emissions (validation) |
| `tpi/` (not in the repository) | TPI Centre (LSE), downloaded 5 Dec 2026 under its terms of use | Carbon Performance and Management Quality assessments |

FX: ECB reference rates of 3 December 2026 (`src/config.py`).

**Bloomberg and TPI data are not in the public repository** (Bloomberg's terms do not allow redistribution).
Bloomberg is required to recompute; TPI is optional. To rerun the pipeline,
put `bloomberg_export_2026-12-04.xlsx` in `data/raw/`: it is produced by `data/bloomberg_request.xlsx` on any Bloomberg
terminal (Refresh, paste as values, save). The derived results are committed in `results/`.
The registry files can be downloaded again from the Union Registry page of the European Commission (climate.ec.europa.eu).

## Outputs

* `results/tables/stage1_exposure.csv`: cost/EBITDA, Climate VaR (median, 5% and 95%), stranded-asset probability and
  year, pro-forma leverage, by company and scenario. This is the exposure table of the role (also shown in an interactive
  dashboard built from these CSVs).
* `results/tables/implied_pass_through.csv`, `pricing_gap.csv`: market-implied pass-through by sector and pricing gap by firm.
* `results/tables/firm_pass_through.csv`, `pass_through_sector_ivw.csv`, `pass_through_leave_one_out.csv`, `robustness_variants.csv`: firm-level pass-through and robustness variants (`src/robustness.py`).
* `results/tables/regressions.csv`, `summary.json`, `theta_draws.csv`: pricing test.
* `results/tables/mispricing.csv`: scores, their decomposition (valuation residual and carbon adjustment), intervals and signals.
* `results/tables/sensitivity.csv`: discount rate 6% / 10%.
* `results/tables/coverage.csv`: share of EU ETS emissions covered by the universe.
* `paper/main.tex`: the Overleaf paper (upload the `paper/` folder together with `results/figures/`).

## Main results

* Median Climate VaR (Market scenario, EV-based): aviation 20.5%, cement 14.6%, shipping 1.5% of enterprise value (Jet2
  excluded: its EV is distorted). Cement rises from 5.7% at 50 EUR/t to 20.6% at 150 EUR/t. Airlines move from 15.2% to
  24.7%: the Climate VaR of airlines is mostly the SAF premium plus the share of allowances they cannot pass on.
* Stranded assets (net carbon cost > 25% of EBITDA in a year before 2035): at 150 EUR/t five cement producers have a
  probability above 50% (Buzzi 79%, crossing in 2032 on the median path); the most exposed airline is Finnair (41%).
* Credit: carbon costs raise net debt / EBITDA by at most 0.33x at 150 EUR/t; no firm below a 3.0x covenant crosses it
  with more than 3.3% probability (Finnair).
* Market-implied pass-through (weekly returns 2021-2026, firm-level estimates averaged with inverse-variance weights;
  the pooled regression of the previous version gave 0.74 for cement and 1.08 for shipping): aviation 1.02 (about 1 on
  ETS routes in ex-post studies), cement 0.73 (every cement firm's 90% interval is above 0.5, against 20-40% measured on cement prices).
  Shipping (1.08) is not identified: DFDS carries 96% of the weight and the other nine firms give 1.74 (s.e. 0.19).
* Pricing gap (value resting on pass-through above the cost-model midpoint): median 24% of market cap in cement (Buzzi
  35%, Titan 31%, Heidelberg 25%). For airlines the gap only measures how far our own assumed ranges (0.5-1.0) sit below
  the market-implied value; it is not evidence of mispricing.
* The Climate VaR depends on the pass-through assumed: at the market-implied value the net cost is about zero (airlines
  -2.4%, cement -2.6%). If the Market scenario's mean price path (not its median) is pinned to the futures curve, the
  cement median falls from 14.6% to 7.9% and no firm has a better-than-even stranding probability at the market path.
* Test 1 (27 firms): theta = 1.67 (s.e. 1.08), uninformative. Pooled kappa = -0.23 (0.09), i.e. the firms our model sees
  as most exposed do not fall when the EUA price rises.
* Discount rate matters: the cement median is 21.1% at 6% and 10.8% at 10% (aviation figures are in
  `results/tables/sensitivity.csv`).
* Not refreshed here (they need the Bloomberg weekly file): long/short portfolio and the Student-t run for aviation.
  Run `python main.py` to refresh `summary.json` entries that use weekly returns.

## Known limitations

Anything that makes high-exposure firms gain when the EUA rises (activity, CBAM protection) is read as pass-through: an
event study on ETS and CBAM announcements would isolate it. No demand response to higher prices; static EBITDA and EV;
shipping coverage 8%; test 1 has 27 observations. See section 5 of the paper.
