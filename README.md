# Second Derivative

Second Derivative measures stock-market risk from about 170 configured indicators, tracks how that
risk changes from week to week, and tests every claim it makes against history before showing it.

It covers the US market, 15 sectors, past declines that resemble today, portfolio drawdowns and
S&P 500 volatility. All of it runs from a point-in-time data store: a score for any past date uses
only what had been published by that date.

> **Not investment advice.** This is a research project in private use. It gives no buy or sell
> signals, does not predict crash dates, and never says which option to trade.

**Contents:**
[Screenshots](#screenshots) ·
[Status](#status) ·
[What it computes](#what-it-computes) ·
[What the tests found](#what-the-tests-found) ·
[How it works](#how-it-works) ·
[Getting started](#getting-started) ·
[Commands](#commands) ·
[Data sources](#data-sources) ·
[Repository layout](#repository-layout) ·
[Development](#development) ·
[Documentation](#documentation) ·
[Security and privacy](#security-and-privacy) ·
[Licence and data terms](#licence-and-data-terms)

## Screenshots

The local web app, on 2026-12-25. Two things have changed since. Correction Risk is now called the
Conditions index, and Bear Risk no longer has a row of its own. Recession Risk is now a chance in
percent, from the yield curve alone. In these pictures every score is a rank against its own
history, not a probability.

**Dashboard:** each score's level, how fast it is moving, and whether that is speeding up.

![Dashboard with Correction Risk's level, slope and acceleration, and a table of all five scores](docs/images/dashboard.png)

**Time machine:** the dashboard as it stood in any past week, from what had been published by then.
Here, the Friday before the crash of 19 October 1987.

![Time machine on 16 October 1987, with Correction Risk at 74.2](docs/images/time-machine.png)

**Volatility outlook:** the forecast beside what options are pricing. It has no tested skill beyond
option prices, and the page says so.

![Volatility outlook with forecast, implied and realised volatility by window](docs/images/volatility-outlook.png)

**Level calculator:** the chance of the S&P 500 closing at a level by a date, from the model and as
priced by options.

![Level calculator with a fan chart and a table of chances by level and date](docs/images/level-calculator.png)

## Status

As of 2026-12-30. The engines are built and run from the command line. A first version of the web
app runs on the owner's machine only; [`design/`](design/) holds the designs of all pages. Current position and next steps:
[`docs/PROGRESS.md`](docs/PROGRESS.md).

| Phase | What | State |
|---|---|---|
| 1 | Data store, labels, validation module, Correction and Bear Risk | Done, gate not met |
| 2 | Scheduled jobs, other market scores, regime, first candidate indicators | Done, gate met |
| 3 | Analog engine | Done, gate not met |
| 3b | Sector scores | Done, gate not met |
| 3c-i | Portfolio engine and model portfolios | Done, gate met |
| 3c-ii | Personal portfolio risk (owner's private use only) | Open |
| 3d | Volatility outlook | Done, gate not met |
| 4 | Freeze the system and open the holdout once | In progress: dry run |
| 5 | Web app, accounts, alerts | Web app started: local, 6 kinds of page |
| 6 | Live tracking | Not started |

A gate is a pass mark written down before the test is run. When one is not met, the result is
reported and the feature is relabelled or hidden. It is not tuned until it passes. The gates and
the kill criteria are in [`docs/buildplan.md`](docs/buildplan.md) §13.

## What it computes

**Market scores**, weekly:

| Score | Question | Target |
|---|---|---|
| Correction Risk, shown as the Conditions index | How unusual are conditions that might precede a sharp drop? | S&P 500 falls 10% or Nasdaq falls 15% within 12 months |
| Bear Risk, computed but not shown on its own | Could it become a bear market? | S&P 500 falls 20% or Nasdaq falls 30% within 12 months |
| Recession Risk | Is the economy rolling over? | An NBER recession starts within 12 months |
| Bottoming | Has the selloff done most of its damage? | The low is in, or arrives within about 3 months |
| Rebound | Has a new uptrend started? | No lower low in 12 months, and the S&P 500 higher 6 and 12 months out |

Each score comes with its normal level, 4- and 13-week change, 13-week slope and acceleration (how
the slope itself is changing). Beside it stands how often its event followed in the past.

The scores are shown as **percentiles of their own history, not probabilities**, with one
exception. A reading of 80 means the score is higher than in about 80% of past weeks. It does not
mean an 80% chance of a fall. These scores did not earn a probability display; see
[below](#what-the-tests-found). Beside the Conditions index stands how often a fall followed in the
past, which is an average and not a forecast.

The exception is **Recession Risk**: the chance that a recession starts within 12 months, from the
yield curve alone. It passed its test on 1970 to 1999, but those years held only four
recessions and the curve was already known to do well in them. It is marked "one input, not yet
tested after 1999" wherever it is shown.

**Around the scores:**

- **Analog engine.** Finds the weeks in past declines that look most like a given week, by category
  scores (Mahalanobis distance) and by the path of the scores (dynamic time warping), then shows
  what followed. Presented as history, beside an equal-weight benchmark.
- **Sector scores.** Six scores for each of 15 sectors, built from market, generic-sector and
  sector-specific layers. Computed and logged, but hidden.
- **Portfolio Risk.** Simulates a portfolio's worst drop over 1, 3, 6 and 12 months by filtered
  historical simulation, including margin loans and forced liquidation. Runs on fixed model
  portfolios, or privately on your own Interactive Brokers positions.
- **Volatility outlook.** Forecasts S&P 500 realised volatility over 9, 30 and 93 days, compares it
  with implied volatility, and gives the chance of touching a level by a date.
- **Regime.** A state machine: expansion, late cycle, decline, capitulation, recovery. Computed and
  logged, but hidden.

## What the tests found

Most of what was tested did not work, and the repository keeps the record. These are results on
pre-2000 data. The holdout (US 2000–2026 and 8 of 15 international markets) has **not been
opened**, so nothing here is an out-of-sample result.

| Tested | Result | Report |
|---|---|---|
| 113 pre-registered market indicators | 10 earned a C, 87 were rejected, 16 could not be tested | [`scorecards_v2.md`](reports/scorecards_v2.md) |
| 76 tests of sector indicators | None earned a grade | [`v1`](reports/sector_scorecards_v1.md), [`v2`](reports/sector_scorecards_v2.md) |
| Recession Risk from the yield curve | Beats the base rate on 1970 to 1999. The curve was already known to do well in those years | [`recession_v1.md`](reports/recession_v1.md) |
| Chance of a fall within 1 or 3 months, from volatility | Fails at both, so no such chance is shown | [`ladder_v1.md`](reports/ladder_v1.md) |
| Ranking of sectors by risk | Orders the sectors' worst falls against the market over the next year better than a fixed list does (rank correlation 0.28 against 0.16). The idea came from the same data, so this is not independent evidence. Not in the app yet | [`sector_ranking_v1.md`](reports/sector_ranking_v1.md) |
| Correction Risk and Bear Risk * | Neither beats both the base rate and a volatility-only estimate | [`phase1_gate.md`](reports/phase1_gate.md) |
| Recession Risk as an average of indicators, Bottoming, Rebound * | None beats both of its baselines. The recession average did not beat the yield curve alone, which replaced it | [`scores_v1.md`](reports/scores_v1.md) |
| Analog forecast * | The 80% ranges cover 78.0% of outcomes, but the forecast is less accurate than weighting every past episode week equally | [`phase3_gate.md`](reports/phase3_gate.md) |
| Sector Correction Risk * | Beats its baselines in 0 of 13 tested sectors | [`phase3b_gate.md`](reports/phase3b_gate.md) |
| Portfolio drawdown engine * | Passes all 32 coverage tests, but slightly understates losses in stock-heavy portfolios | [`phase3c_gate.md`](reports/phase3c_gate.md) |
| Volatility outlook * | Beats both benchmarks at 9 days only. The 93-day range missed 52% of windows and is withheld | [`volatility_gate.md`](reports/volatility_gate.md) |

\* Run on 19 December 2026, before the tests were corrected from 23 to 30 December, and not repeated
since.

C is the highest grade possible before the holdout. Of the ten market indicators that earned one:

- four warn of a recession: `permits`, `near_term_forward_spread`, `curve_10y3m`, `cpi_yoy`
- four were tested on detecting a recession that has begun, not on warning of one:
  `uv_recession_classifier`, `sahm`, `chauvet_piger`, `cfnai_ma3`
- two warn of a market correction: `cpi_reaccel`, `new_orders_shipments`

The corrected tests also took grades away: `mood_safe_haven`, `coppock_curve` and one sector
indicator had one before.

## How it works

```mermaid
flowchart LR
    A[Data sources] --> B[Ingestion jobs]
    B --> C[("Point-in-time store<br/>DuckDB")]
    C -->|"asof(series, date)"| D[Indicators]
    D --> E[Market and sector scores]
    E --> F[Analog engine]
    C --> G[Portfolio engine]
    C --> H[Volatility engine]
    E --> I[Validation, gates and reports]
    F --> I
    G --> I
    H --> I
```

1. **Ingest.** Every value is stored with the time it became public. FRED series use ALFRED
   vintages where they exist; other sources use a documented publication lag
   ([`config/publication_lags.yaml`](config/publication_lags.yaml)). Stored rows never change; a
   revision is a new row.
2. **Read as of a date.** Engine code reads the store only through `asof(series_id, as_of)`.
   Backtests and live readings take the same path and differ only in the date.
3. **Turn data into indicators.** Each indicator is one YAML file in
   [`config/indicators/`](config/indicators/) with its source, transform, hypothesis and a sign
   fixed before any test. The value is a percentile against the indicator's own past.
4. **Combine into scores.** Indicators are averaged within a category first, then the categories
   are weighted, so no single indicator dominates. The Recession Risk shown in the app is the
   exception: it uses the yield curve alone.
5. **Validate.** Each indicator is tested against surrogate data, corrected for multiple testing
   and graded A, B, C or U (unproven); a grade above C has to be earned on the held-out years.
   Every scorecard run includes negative and positive controls.

### Rules the code is held to

- **No look-ahead.** A property test checks that adding or removing future data never changes a
  past score ([`tests/test_no_lookahead.py`](tests/test_no_lookahead.py)).
- **Signs are fixed first.** Fitting may change the size of an effect, never its direction.
- **Test designs come before results.** Each is written in
  [`spec/decisions.md`](spec/decisions.md) before the run.
- **The holdout is opened once,** after the whole system is frozen, and the opening is logged.
- **Live readings are append-only.** The live log is hash-chained, so an edit is detectable.

The full standard is in [`spec/10-validation.md`](spec/10-validation.md).

## Getting started

**You need:** Linux or WSL2, Git, [uv](https://docs.astral.sh/uv/), and a free
[FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html). uv installs Python 3.12 if it is
missing. `make` is optional.

```bash
git clone https://github.com/RodeanAzari/second-derivative.git
cd second-derivative
make install            # uv sync, then installs the pre-commit hook
cp .env.example .env    # then set FRED_API_KEY
```

Only `FRED_API_KEY` is needed to start. The other settings are for failure emails and private
brokerage positions, and are explained in the file.

Check the installation. The tests need no data and no network:

```bash
uv run sd --help
bash scripts/check.sh   # lint, types and all but the slowest tests, under 2 minutes
```

Then download the data and try the engines that need nothing else:

```bash
uv run sd ingest                                 # every configured dataset
uv run sd report data-readiness                  # what arrived, with history and gaps
uv run sd portfolio outlook --as-of 1999-12-31   # simulated drawdowns of the model portfolios
```

The repository contains no market data. The owner's store is 0.9 GB, plus 2.3 GB of raw downloads.
`sd ingest` stores what it can and exits with an error if any dataset failed.

## Commands

Everything runs through `uv run sd <command>`; add `--help` for options. Log lines are JSON mixed
into the output; filter them with `| grep -v '^{'`.

**Data**

| Command | Does |
|---|---|
| `sd ingest [--source S] [--dataset D]` | Download sources into the store |
| `sd jobs run daily` / `weekly` | Run a scheduled job with health checks and a run record |
| `sd jobs status` | Recent runs, and whether the last 14 days were green |
| `sd vol-data [--update]` | Volatility inputs and the CPI, jobs-report and FOMC calendar |

**Engines**

| Command | Does |
|---|---|
| `sd readouts` | Weekly market scores and trends; also builds the score cache other commands need |
| `sd regime` | Regime states over the training weeks |
| `sd analog --as-of DATE [--sector ID]` | Closest past matches for one pre-2000 week |
| `sd sector-scores` | The six scores of each tested sector |
| `sd portfolio history` / `outlook` / `replay` `--as-of DATE` | Model portfolios: past returns, simulated drawdowns, past declines replayed. Dates to 1999 only while the holdout is closed |
| `sd vol --as-of DATE [--level PCT --by DATE]` | Volatility forecast, and the chance of touching a level |
| `sd positions ...` | Your own brokerage positions, encrypted and read-only |

**Web app**

| Command | Does |
|---|---|
| `sd ui-data` | Bring the app's files up to date (the scheduled jobs do this too) |
| `sd serve` | Show the app at http://127.0.0.1:8800, on this machine only |

**Tests and reports**

| Command | Does |
|---|---|
| `sd scorecards`, `sd sector-scorecards` | Test and grade every pre-registered indicator (hours of computing) |
| `sd composite`, `sd scores` | Score composites and their walk-forward tests |
| `sd gate`, `phase2-gate`, `phase3-gate`, `phase3b-gate`, `phase3c-gate`, `volatility-gate` | Phase gate reports |
| `sd recession`, `sd ladder`, `sd sector-ranking` | The checks of the yield curve, the fall forecast and the sector ranking |
| `sd report ...` | Data readiness, event library, markets, baselines |
| `sd m7` | Simulation study that checks the tests themselves (about 6 hours of computing) |
| `sd freeze-check` | Is the checkout ready to be frozen? |
| `sd holdout-run --dry-run` | Rehearse the holdout run on training data |

`sd holdout-run` **without** `--dry-run` opens the holdout. That happens once, on the frozen commit,
with the owner's approval.

`sd analog`, `sd sector-scores` and most gate reports need the score cache. If a command says no
cache matches the current code, run `sd readouts` first. The store accepts one writer at a time, so
don't run long reports while a scheduled job is due.

To schedule the daily and weekly jobs, see [`docs/operations.md`](docs/operations.md).

## Data sources

166 datasets from 27 sources, all free to download. The main ones:

| Source | Used for |
|---|---|
| FRED and ALFRED | Rates, credit, employment, inflation and activity, with vintages (103 datasets) |
| Yahoo Finance | S&P 500 and Nasdaq prices (prototype only) |
| Cboe | VIX and related volatility indices |
| Ken French Data Library | Daily industry returns from 1926, factors |
| Robert Shiller | Prices, earnings and CAPE from 1871 |
| Federal Reserve | Excess bond premium, yield curve, financial conditions |
| FINRA | Margin debt |
| EIA, BLS, OECD, World Bank, NOAA and others | Energy, labour, global and candidate indicators |

Some indicators need paid or licensed data. They were not bought and stay marked "not tested".
Every indicator considered, built or not, has a row in
[`research/indicator_registry.csv`](research/indicator_registry.csv) (674 in all).

## Repository layout

```
config/                  indicator and sector YAMLs, weights, publication lags, frozen thresholds
design/                  page designs for the web app
docs/                    architecture, build plan, progress, operations, security, standards
ops/                     job runner and Windows Task Scheduler setup
reports/                 generated results; do not edit by hand
research/                indicator registry, candidate lists, simulations
scripts/                 quick check, docs limits
spec/                    the specification, by section, and the decisions log
src/second_derivative/
  ingest/                downloads, parsing, publication dates, health checks, scheduled jobs
  store/                 DuckDB schema and asof(), the only way to read data
  conventions/           NYSE calendar, freshness rules
  indicators/            YAML schema, transforms, normalisation
  scores/                composites, trends, read-outs, regime
  analog/                event library, matching, forecast
  sectors/               sector inputs, labels and scores
  portfolio/             simulation engine, margin, model portfolios
  positions/             private brokerage positions
  volatility/            models, forecasts, implied volatility, level calculator
  validation/            metrics, surrogates, bootstrap, grading
  backtest/              labels, baselines, gates, reports, holdout guard
  cli.py                 the sd command
tests/                   pytest and hypothesis
```

`web/` is the local web app. `accounts/`, `api/` and `rules/` are empty placeholders. `data/` is created on first
use and is never committed.

## Development

| Task | Command |
|---|---|
| Quick check | `bash scripts/check.sh` |
| Full test suite (about 17 minutes) | `uv run pytest` |
| Tests with the coverage floor (80%) | `make test` |
| Lint and format check | `make lint` |
| Types (mypy, strict) | `make typecheck` |
| Dependency vulnerabilities, licences | `make audit`, `make licences` |

- One branch and pull request per step; conventional commit messages; nothing goes straight to
  `main`.
- **CI is currently switched off,** so a pull request is merged only after ruff, mypy and the full
  test suite pass locally on its head commit.
- Changing a score definition or a frozen threshold needs the owner's approval, and an entry in
  `spec/decisions.md`.
- Tests use no network and give the same result every time.

**To add an indicator:** give it a row in `research/indicator_registry.csv`, then write
`config/indicators/<id>.yaml` with its hypothesis and sign *before* testing it. The schema is in
[`docs/architecture.md`](docs/architecture.md) §6. A new data source also needs an entry in
`config/publication_lags.yaml`.

[`CLAUDE.md`](CLAUDE.md) holds the full working rules. The project is built with Claude Code, which
reads that file at the start of each session.

## Documentation

Section numbers such as "§9c" are global: each lives in one file, whichever document cites it. The
full map is in [`docs/buildplan.md`](docs/buildplan.md) §0.

| To learn about | Read |
|---|---|
| The product and the thinking behind it | [`spec/01-overview.md`](spec/01-overview.md) |
| Architecture, the store and the indicator schema | [`docs/architecture.md`](docs/architecture.md) |
| Scores and indicators | [`spec/07-scores.md`](spec/07-scores.md), [`spec/08-indicators.md`](spec/08-indicators.md) |
| Analogs and sectors | [`spec/09-analog-engine.md`](spec/09-analog-engine.md), [`spec/09b-sectors.md`](spec/09b-sectors.md) |
| Portfolio Risk and volatility | [`spec/09c-portfolio-risk.md`](spec/09c-portfolio-risk.md), [`spec/20-volatility.md`](spec/20-volatility.md) |
| How everything is tested | [`spec/10-validation.md`](spec/10-validation.md) |
| Data sources | [`spec/11-data.md`](spec/11-data.md) |
| Why a choice was made | [`spec/decisions.md`](spec/decisions.md) |

## Security and privacy

- Secrets live only in `.env`, which is gitignored.
- Brokerage access is read-only. No order or trade function is ever called.
- Positions are encrypted under `data/private/` on your machine and can be erased with
  `sd positions delete`. Downloading price histories for them sends their tickers to Yahoo. What is
  stored, and why, is listed in [`docs/data-inventory.md`](docs/data-inventory.md).
- To report a vulnerability, follow [`SECURITY.md`](SECURITY.md). Please don't open a public issue.

## Licence and data terms

No licence has been granted: all rights are reserved.

The data belongs to its providers. Free to download does not mean free to redistribute: ICE, S&P,
Cboe, Yahoo and others set their own terms, and `sd ingest` downloads under yours. Do not commit or
publish raw data. See [`spec/14-legal.md`](spec/14-legal.md).
