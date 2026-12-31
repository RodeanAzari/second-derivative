# Architecture, store and indicator schema

Section numbers are global (map in `docs/buildplan.md` §0). Holds §4, §5 and §6. The layout in §4 is the target: some modules are planned, not built.

## 4. Architecture

```
1. Data sources  →  2. Ingestion jobs  →  3. Point-in-time store  →  4. Indicator engine
   →  5. Score engine (12 categories → market scores + sector scores + trend + regime)  →  6. Analog engine
   →  7. Portfolio Risk engine (user positions × factor model × conditioned scenarios)
   →  8. Volatility engine (realised-volatility forecast × implied volatility × level calculator, §20)
   →  outputs: Dashboard · Sectors · Volatility · Portfolio · Alerts · Backtest harness (same engines replayed over history)
```

### Tech stack
| Layer | Tool |
|---|---|
| Language | Python 3.11+ |
| Packaging/env | `uv` (or poetry) with `pyproject.toml` |
| Storage | DuckDB + Parquet to start; PostgreSQL/TimescaleDB later if needed |
| Data access | `fredapi` / direct FRED & ALFRED API, `requests`, `pandas`, `yfinance` (prototype only); Ken French CSV zips read directly (no `pandas-datareader`) |
| Math | pandas, NumPy, SciPy (Mahalanobis), statsmodels / scikit-learn (logistic calibration, PCA) |
| DTW | `dtaidistance` or `tslearn` |
| Scheduling | GitHub Actions (cron) or Prefect |
| API | FastAPI |
| UI v1 | FastAPI + Jinja2 templates + htmx, charts as server-rendered inline SVG, built to match `design/` (the designs are plain HTML, so templates can follow them closely). Streamlit only for internal research views in phases 1–4. Next.js/React later if needed |
| Calendars, statistics | `exchange_calendars` (NYSE trading days), `arch` (bootstraps, SPA, MCS) |
| Tests/lint | pytest, hypothesis (property tests), ruff, mypy; Playwright and axe for the web app (phase 5) |
| Accounts and security | `argon2-cffi` (passwords), server-side sessions, `pydantic-settings` (configuration), `structlog` (logs), `pip-audit` and gitleaks in CI; the payment provider's hosted checkout (§0 decision 9). Standards in §15b |
| Alerts | email first; push later |

### Repository layout
```
second-derivative/             # repo name (hyphen); Python package is second_derivative (underscore)
  CLAUDE.md
  pyproject.toml
  .env.example                 # FRED_API_KEY=..., etc. Never commit secrets.
  config/
    indicators/*.yaml          # one file per indicator (schema in §6)
    categories.yaml            # category list + weights per score (§7)
    scores.yaml                # score targets/labels, calibration limits
    regime.yaml                # state machine thresholds (placeholders until frozen)
    events_manual.yaml         # append-only manual event flags and press-sourced numbers (§5 conventions)
    publication_lags.yaml      # lags for series without vintages
    model_portfolios.yaml      # fixed public portfolios (§19.3)
    volatility.yaml            # windows, model ladder, parameter limits, calculator grid (§20)
    glossary.yaml              # one-sentence definition of every term shown on a page (§19.7)
    events.yaml                # generated event library metadata (or parquet)
    sectors/*.yaml             # one file per sector (§9b): series/basket rule, history proxy, threshold, layers, exposures
  src/second_derivative/
    ingest/                    # fred.py, alfred.py, ebp.py, shiller.py, finra.py, cftc.py,
                               # aaii.py, naaim.py, ici.py, french.py, prices.py, cboe.py
    store/                     # schema.py, asof.py (the ONLY way to read data)
    indicators/                # registry.py, transforms.py, normalize.py
    scores/                    # category.py, composite.py, calibrate.py, trend.py, regime.py
    analog/                    # events.py, library.py, snapshot.py, trajectory.py, forecast.py, diff.py
    sectors/                   # registry.py, baskets.py (point-in-time membership), labels.py, model.py (3-layer panel), analog.py
    backtest/                  # harness.py, labels.py, metrics.py, baselines.py, report.py
    validation/                # §10b/§10c: metrics.py, bootstrap.py, tests.py, events.py, grade.py, report.py,
                               # montecarlo.py, surrogates.py, cv.py, score.py, power_study.py, simulation_study.py, compare.py, discovery.py
    portfolio/                 # §9c: adapters/, positions.py, factor_model.py, simulate.py, margin.py, report.py
    volatility/                # §20: realised.py, models.py, forecast.py, implied.py, touch.py, evaluate.py, report.py
    web/                       # the local web app: build.py (`sd ui-data`), app.py (`sd serve`), pages.py, volatility.py, analogs.py, portfolios.py, evidence.py, sectors.py, charts.py (SVG), templates/, static/
    api/                       # JSON API (phase 5)
    alerts/
    accounts/                  # sign-up, sessions, plans, billing webhooks, data export and deletion (§15b)
    rules/                     # member-written rules and their triggers (§19.4)
  spec/                        # detailed specification by section (map in §0), decisions log
  research/                    # indicator_registry.csv (all ids), candidate basket (§8.4), simulations
  design/                      # page designs (.dc.html), visual spec only (§12)
  notebooks/                   # exploration only; nothing production lives here
  reports/                     # backtest outputs, frozen-commit records
  data/                        # gitignored (raw/, parquet/, second_derivative.duckdb)
  tests/
  docs/                        # data-inventory.md, generated OpenAPI document
  CHANGELOG.md, SECURITY.md
  .github/workflows/           # ingest-daily.yml, ingest-weekly.yml, ci.yml
```

## 5. Point-in-time store

Single table for raw observations:

```sql
CREATE TABLE observations (
  series_id      TEXT,        -- e.g. 'fred:T10Y3M', 'finra:margin_debt'
  period_date    DATE,        -- the period the value describes
  available_at   TIMESTAMP,   -- when it became public (vintage date or period_date + lag)
  value          DOUBLE,
  vintage        DATE,        -- ALFRED realtime_start where applicable, else NULL
  source         TEXT,
  ingested_at    TIMESTAMP,
  PRIMARY KEY (series_id, period_date, available_at)
);
```

- `asof(series_id, as_of_date)` returns, for each `period_date`, the latest value with `available_at <= as_of_date`. **All engine code reads through this function.**
- Derived tables (indicator values, scores, analog outputs) are cached per as-of date with the code version.
- Revised series (e.g., Fed EBP revises its whole history monthly): store every download as a new vintage.
- The store keeps timestamps as naive UTC (no daylight-saving ambiguity) and `asof()` returns them in America/New_York. Writes never change a stored row: re-sending the same row is a no-op, a different value for the same key is an error.

### Conventions (apply everywhere)
- **Clock and calendar.** All timestamps in America/New_York. Trading days come from the NYSE calendar. "Weekly" means the last NYSE trading day of the week (usually Friday). "As of date D" means data with `available_at` ≤ 18:00 ET on D; a release after 18:00 counts for the next day.
- **Prices.** Market labels and market indicators use index closing prices (price return). Sector labels, Relative Risk and all portfolio work use total-return series (adjusted closes; French industry returns are total returns). Never mix the two inside one calculation. The Nasdaq Composite starts in 1971; before that the Correction and Bear Risk labels use the S&P 500 alone.
- **Missing and stale data.** Each indicator has `max_staleness_days` (default 3× its normal release gap). Age is counted in calendar days from the first publication of the newest period (New York date), so a revision of an old period never makes a stopped series look fresh. Within that limit the last value is carried forward; beyond it the indicator is dropped from its category for that date and the others are reweighted. A category with no usable indicator is dropped and the remaining categories renormalised. Every score stores `coverage` = the share of prior weight that was present and fresh: below 70% the score shows "reduced inputs", below 50% it is not published for that date. The backtest follows the same rules (indicators enter when their history starts), so past scores have the coverage they would really have had.
- **Model-based series with look-ahead.** Indices that are re-estimated over their whole history (NFCI, EBP, CFNAI, GSCPI, any PCA- or factor-based index) contain future information for dates before their stored vintages begin. Mark them `lookahead_risk: true`. They may be used, but their training grade is capped at B, their scorecards say so, and every gate report shows the composite both with and without them.
- **Company filings.** Values from SEC filings (capex, cash flow, revenue retention) take `available_at` from the filing's acceptance time (EDGAR submissions / `companyfacts` API), never the fiscal period end.
- **Manual event flags** (policy events, capex guidance, regulatory actions) live in one append-only file, `config/events_manual.yaml`: `event_date`, `entered_at`, `sectors`, `direction`, `rule_id`, `source_url`, `entered_by`. `available_at` = `entered_at`. Entries added with hindsight carry `backfilled: true` and are excluded from every test, so flag-based indicators start at grade U and can only earn a grade from flags entered in real time. The rule for what counts as an event is written in the indicator's YAML before the first entry.
- **Press-sourced numbers** (prime-broker leverage, fund-manager cash) use the same file; `available_at` = the article's publication date. Expect grade U for a long time.

## 6. Indicator specification (YAML)

Every indicator is one YAML file. Required fields:

```yaml
id: hy_oas_off_trough
name: High-yield spread widening off its 12-month low
category: credit                       # one of the 12 categories in §7
source:
  provider: fred                       # fred | alfred | fed_ebp | shiller | finra | cftc | aaii | naaim | ici | french | prices | cboe | sec | manual
  series: BAMLH0A0HYM2
  frequency: daily
  vintages: false
  publication_lag_days: 1
  history_start: 1996-12-31            # note: FRED now serves only ~3 years of ICE series; see license note
transform:
  type: distance_from_rolling_min      # see transform list below
  window_days: 252
scope: market                          # market | sector_generic | sector_specific
sectors: []                            # for sector_specific: e.g. [semis, ai_infra]; empty for market/sector_generic
feeds:                                 # FIXED signs; calibration cannot flip them
  correction_risk: +1
  recession_risk: +1
sector_feeds: {}                       # optional per-sector signs, e.g. {energy: {sector_correction_risk: -1}}; overrides `feeds` for that sector
thresholds:
  - {name: warning, value: 0.75, unit: pct_points, note: "rising off a very low trough"}
phase_tags: [top, decline]
min_history_months: 60                 # excluded from scores until this much history exists
max_staleness_days: 5                  # carry-forward limit (§5 conventions); default 3× the normal release gap
resting_value: 0.0                     # optional: the value held when it says nothing; tests rank it as a fixed 50
lookahead_risk: false                  # true for re-estimated model-based series (§5 conventions)
evidence: "Credit spreads widened before all 8 major S&P peaks since 1997 (median lead 7 months)."
citation: "Eco3min HY spread dataset; Investing.com on bear markets vs corrections"
license_note: "ICE data: raw values may not be redistributed without ICE permission."
status: mvp                            # mvp | phase2 | experimental | paid
tier: A                                # A published | B plausible | C wild | P combination | M meta (§10b.10)
family: credit                         # testing family for FDR control
hypothesis: "Spreads widen as lenders price rising default risk before equity peaks; CRS +."   # written BEFORE testing
combination: null                      # for tier P: {form: ratio|spread|zproduct|and_quintile|divergence|conditional|meta, components: [...], rule: "..."}
primary_target: {score: correction_risk, horizon_months: 12, statistic: auc}   # §10c.2: the only target the headline Accuracy Score uses
timing: leading                        # leading | coincident (§10c.2); coincident ones are graded on detecting a recession, not on forecasting it
role: trigger                          # vulnerability | trigger | confirmation; default = its category's role (§7)
```

Category ids (§7): `credit`, `liquidity`, `monetary`, `valuation`, `earnings`, `leverage`, `breadth`, `sentiment`, `theme`, `macro`, `consumer_global`, `insiders`. File name = `config/indicators/<id>.yaml`, with ids from `research/indicator_registry.csv`.

Supported transforms (implement in `transforms.py`): `level`, `change` (N periods), `pct_change`, `yoy`, `distance_from_rolling_min`, `distance_from_rolling_max`, `drawdown`, `zscore_rolling`, `above_ma` (price vs N-day MA), `ma_cross_count`, `ratio` (two series), `spread` (two series), `excess_over` (e.g., margin-debt yoy minus S&P yoy), `streak`, `count_in_window` (e.g., 90% down days in 30 days), `detrend` (for short interest), `custom` (named Python function for complex ones: GSADF, absorption ratio, VRP, industry run-up, sentiment PLS).

Normalization (`normalize.py`): expanding-window percentile of the transformed value vs that indicator's own history **up to the as-of date**, oriented so 100 = more of what the score measures. Also emit binary threshold flags.
