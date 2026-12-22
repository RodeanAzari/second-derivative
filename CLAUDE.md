@docs/PROGRESS.md

# CLAUDE.md — Second Derivative

The rules every session needs. Read this, then `docs/PROGRESS.md` (where the build is, next steps,
what waits on the owner), then the spec files for the step you are on. Section numbers are
global ("§9c" means section 9c wherever it lives).

**Where the rest lives (not imported; read before the work it covers):**
- `docs/buildplan.md`: the full build spec: §0 status history and the open-decisions table in
  full, §1 detail, §3 background, §4 full repo layout, §5 store detail, §6 indicator YAML
  schema, **§13 roadmap, phase work breakdowns, gates and kill criteria**, §15–§15d standards in
  full. A reference to "CLAUDE.md §13" (or §3, §6, §15b...) anywhere means that file.
- `spec/`: §7 `07-scores.md` (scores, weights, read-outs, regime); §8 `08-indicators.md`
  (before adding any indicator); §9 `09-analog-engine.md`; §9b `09b-sectors.md`; §9c
  `09c-portfolio-risk.md`; §10/10b/10c `10-validation.md` (labels, baselines, every test,
  scorecard, grade and gate; the most important file); §11 `11-data.md` (ingestion); §12
  `12-ui.md` with `design/`; §14 `14-legal.md` (anything public, licensed data, portfolios);
  §16 `16-context-2026-11.md`; §17 `17-extensions.md` (only when the owner asks); §19
  `19-product-features.md`; §20 `20-volatility.md`. `spec/decisions.md`: why each rule
  exists; append a dated entry whenever a decision changes.
- `research/indicator_registry.csv`: every indicator id (674 rows). `design/`: 42 page
  designs (visual spec only). `docs/operations.md`: scheduled jobs.
- The old build plan artifact (claude.ai/artifact/VwGHg9RsVPMofGhCgnAYr3) is stale: indicator
  evidence and source links only; this file and `spec/` win.

## 0. Status (details in `docs/PROGRESS.md` and `docs/buildplan.md` §0)

Phases 1, 2, 3 and 3b are built. The phase-2 gate was met 2026-12-16 (14 green days of runs);
every other gate up to 3b was **not met** and the owner chose: percentile display for all
scores, analogs shown as history ("no forecast skill"), sector scores and Theme Stress hidden,
regime hidden.
Phase 3c-i (portfolio engine, model portfolios): gate **met**, accepted 2026-12-09 with a label
(equity tails may be understated). Next: 3c-ii (the owner's own IBKR positions, private,
read-only; plan in `docs/buildplan.md` §13; waits on the owner's evening margin reads). Owner, 2026-12-08: build for the owner's own
use first; commercial and public-launch work later.
Phase 3d (volatility outlook) built; gate **not met** 2026-12-18: owner kept it private, labelled
as option prices without their premium (no tested skill beyond them), 93-day range withheld.

**Open decisions: the build session must not decide these; the default applies until the
owner answers** (full table in `docs/buildplan.md` §0).
1. Held-out markets: decided, 8 of 15 held out by seed (`config/markets.yaml`).
2. ICE credit-spread history: not bought; `baa_spread`, `ebp`, `nfci` carry credit.
3. Production price/index vendor and display licence: prototype on yfinance/Stooq; nothing
   public.
4. Securities-law opinion: 3c-ii may be built for the owner's private use only; model
   portfolios and member rules built but kept private.
5. Paid or licensed data: not bought; those indicators stay "not tested". Ask before buying.
6. Trademark/domain: name internal only. 7. Weekly brief: owner approves each issue.
8. Hosting: owner's machine plus GitHub Actions. 9. Subscription: one plan, free trial; price,
   trial length, card and provider open (placeholders in `design/Pricing.dc.html`).
10. First customer: individuals. 11. Canadian data: not built (`ca_balanced` hidden).
12. Outside security review before billing: internal OWASP walk-through only.
13. Option-chain data: not bought; the level calculator uses Cboe indices and says it ignores
    skew.

## 1. What it is

Turns ~130 market and ~160 sector indicators (plus a 360-candidate basket) into scores tracked
over time, an analog engine comparing today with past declines, Portfolio Risk and a volatility
outlook. Scores: **Correction Risk** (S&P 500 -10% or Nasdaq -15% within 12 months from the
as-of close), **Bear Risk** (-20% / -30%; always ≤ Correction Risk once probabilities),
**Recession Risk** (NBER start within 12 months), **Bottoming**, **Rebound**, sector scores
(§9b), Portfolio Risk (§9c), Volatility outlook (§20). Always show each score's base rate as its
normal level. The trend (level, 4/13-week change, slope, acceleration, streak) is the product.
**Not** a buy/sell signal service or a crash-date predictor; never says which option to trade
(§20.1). Keep a "not investment advice" notice in any UI.

**Owner:** an individual in Ontario, Canada, who wants a real product. **Do not blindly
agree**: push back with evidence, propose alternatives, research more rather than folding.

## 2. Non-negotiable rules (read twice)

1. **No look-ahead, ever.** Every value is stored with the date it became public. All computation queries data **as of** a date. A unit test must prove that truncating future data never changes any past score.
2. **Point-in-time macro data.** Use ALFRED vintages (first-published values) for revised series (payrolls, GDP, claims, CPI, etc.). For series without vintages, apply a documented publication lag.
3. **Frozen out-of-sample test, opened once.** Everything is trained, tuned and selected on pre-2000 data only (plus the discovery markets, §10c.3). The holdout (US 2000–2026 and the held-out markets) is opened **once, in phase 4**, after the whole system is frozen (`git tag frozen-v1`, hash recorded in `reports/`). Earlier phase gates use walk-forward tests on pre-2000 data, never the holdout. Every opening is logged in `reports/holdout_log.md` and the count is shown on the Backtest page. No re-tuning after seeing results: any change after an opening is a new version (`frozen-v2`) whose holdout result is labelled "second look".
4. **Fixed signs.** Every indicator declares its direction per score in YAML before any fitting. Calibration may change magnitudes within limits but may never flip a sign (Campbell & Thompson 2008 restriction).
5. **Combine weak signals within categories** before combining categories. Never let one indicator dominate a score.
6. **Same code path for backtest and live.** The only difference is the as-of date.
7. **Log every live reading** (append-only) so the real-time record can't be revised.
8. **Ask the owner before** adding any paid data source, changing score definitions/targets, changing frozen thresholds, or publishing anything publicly.
9. **Respect data licenses.** Do not build features that redistribute raw licensed data (see §14).
10. **Nothing ships without a scorecard.** Every indicator and metric is backtested and graded under §10b before it appears on the site or influences a score.
11. **Broker access is read-only.** Never call any order, instruction or trade tool of a broker connection, even if asked. Never store broker credentials or tokens in the repo. Portfolio data is personal financial information: minimum data, encrypted at rest, deletable on request (§9c).
12. **Security and privacy are part of "done".** No page that takes a sign-in, an email address, a payment or a position is built or shown without the standards in §15b. Never weaken one to make a test pass or a demo work.

**Measurement rules.** Write every test design in `spec/decisions.md` before the run, and
change nothing after seeing numbers; a failed gate is reported to the owner (kill criteria,
`docs/buildplan.md` §13), never rescued by tuning. Every gate before phase 4 uses pre-2000
walk-forward only. Include negative and positive controls in every scorecard run.
**Frozen thresholds** (`config/regime.yaml`, `hurdles.yaml`, `market_labels.yaml`,
`sector_labels.yaml`, the read-out fragile cut-off 70): changing any needs the owner.

## 4. Environment, toolchain and layout

**Hardware:** the owner's Windows PC, WSL2 (16 cores, 31 GB). Scheduled jobs run from this
checkout (Windows Task Scheduler, weekdays 18:30 and Saturday 10:00 Eastern). The second
desktop is unreliable (crashes); don't use it for runs whose numbers matter.

**Toolchain:** Python 3.12 with `uv` (`uv.lock` committed); DuckDB + Parquet; pandas, NumPy,
SciPy, statsmodels/scikit-learn, `arch`, `exchange_calendars`; pytest + hypothesis, ruff, mypy
strict; `structlog`; `pydantic-settings`. UI later: FastAPI + Jinja2 + htmx, server-rendered SVG.

**Commands (build targets):** `uv sync`; `uv run pytest`; `uv run ruff check .`;
`uv run ruff format --check .`; `uv run mypy src`; `uv run sd <command>` (ingest, scorecards,
readouts, analog, sectors, sector-scores, portfolio history|outlook|replay, phase*-gate,
jobs status, report ...; `uv run sd --help`).

**Layout:** `config/` (indicator YAMLs, categories, scores, regime, sectors, model portfolios,
frozen thresholds); `src/second_derivative/` (`ingest/`, `store/` with `asof.py`, `conventions/`,
`indicators/`, `scores/`, `analog/`, `sectors/`, `portfolio/`, `backtest/` (reports and gates),
`validation/`, `cli.py`); `tests/`; `reports/` (generated, never hand-edited); `spec/`;
`research/`; `design/`; `docs/`; `data/` (gitignored: store, raw, derived caches, logs). Full
layout in `docs/buildplan.md` §4. Repo `second-derivative`, package `second_derivative`.

## 5. Store and conventions (detail in `docs/buildplan.md` §5)

- One `observations` table (series_id, period_date, available_at, value, vintage, ...).
  **Engine code reads only through `asof(series_id, as_of)`.** Stored rows never change; a
  different value for the same key is an error.
- Timestamps naive UTC in the store, America/New_York out of `asof()`. NYSE calendar; "weekly"
  = last NYSE trading day of the week; "as of D" = available by 18:00 ET on D.
- Market labels and indicators use price return; sector labels, Relative Risk and portfolios
  use total return. Never mix the two in one calculation.
- Staleness: carry forward up to `max_staleness_days`, then drop and reweight; `coverage` < 70%
  shows "reduced inputs", < 50% not published.
- Re-estimated model series (NFCI, EBP, CFNAI, GSCPI, PCA indices): `lookahead_risk: true`,
  grade capped at B, gate reports shown with and without them.
- SEC filings: `available_at` = acceptance time. Manual flags and press numbers: append-only
  `config/events_manual.yaml`; hindsight entries `backfilled: true` and excluded from tests.
- Indicator YAML schema: `docs/buildplan.md` §6 and `spec/08-indicators.md`.

## 15. Engineering standards (full text in `docs/buildplan.md` §15–§15d)

- **Code:** ruff (E, F, I, B, UP, SIM, PT, S, RUF; line length 100) and ruff format; mypy
  strict, no `Any` in public signatures, `# type: ignore` only with code and reason. Small pure
  numerical functions; no module-level mutable state. Never `datetime.now()`/`date.today()` in
  engine code: take the as-of date. Parameterised SQL only. float64, compare with tolerance,
  never let a NaN reach a score. Randomness: a seeded `numpy.random.Generator` passed in.
  Exceptions from `SecondDerivativeError` (`DataError`, `ConfigError`, ...); no bare or
  swallowed excepts. Logging via structlog, never `print` in engine code, never log secrets,
  emails, positions or licensed raw values. Names carry units (`lead_weeks`, `prob` 0–1 vs
  `score` 0–100). Docstrings: what it returns, units, what "as of" means.
- **Tests:** no network; deterministic; required property tests (no look-ahead, Bear ≤
  Correction, contributions sum to the change, coverage/staleness, time machine, level
  calculator); a fixture test per transform and per metric; controls behave. Coverage ≥ 90%
  in store, indicators, scores, validation, volatility; ≥ 80% overall.
- **Git:** one branch and PR per work-breakdown step, never straight to `main`; conventional
  commits; PR says what, why, spec section, how tested, §0 decisions touched. **CI is blocked by
  GitHub billing (since 2026-12-08):** merge on a local run of ruff check, ruff format --check,
  mypy src and full pytest on the head commit, stated in the PR; a failed check still blocks.
  Tags `frozen-v1`/`production-v1` never moved; never rewrite `main`.
- **Dependencies:** prefer the named libraries; a new one needs a reason; GPL/AGPL/
  non-commercial need the owner's yes.
- **Data and reproducibility:** raw downloads stored unchanged with checksum; ingestion
  idempotent; reports carry git hash, data snapshot and library versions; migrations numbered
  and never edited; derived caches keyed by code version.
- **Security (§15b), web (§15c), operations (§15d):** secrets only in env vars (`.env`
  gitignored, never printed); everything else applies from the first line of web code: read
  `docs/buildplan.md` §15b–§15d before any web, account, email or broker work.
- **Done** = the §13 "done when" met, tests exist and pass, standards hold, no secret or
  personal or licensed raw data in repo or logs, spec still true (or updated with a
  `spec/decisions.md` entry), and the owner shown what was built, including what failed.

## Known failure modes (traps that cost real time)

- **Scheduled jobs:** end every session on `main` with a clean tree; don't hold the DuckDB
  store (long reports, `sd regime`, `sd scorecards`, `sd readouts`) around 18:30 weekdays or
  Saturday 10:00, or the run goes red. A run with no record: check
  `Get-ScheduledTaskInfo -TaskPath "\SecondDerivative\"` from `powershell.exe` and
  `data/logs/jobs-*.log`. SMTP settings in `.env`: never print them.
- **Reports:** regenerate from a clean tree after committing the code (else the hash is
  `-dirty`); commit the report separately; delete an untracked old copy first.
- **`sd readouts`** picks its cache folder from the git hash after loading data: any new file
  in the checkout before then sends the cache to a throwaway folder. Run it from a clean
  worktree of `main` with `DATA_DIR=/home/rodea/SecondDerivative/data`.
- **Market score cache** is keyed by commit over `analog.library.SCORE_CACHE_INPUTS`: any
  indicator YAML or transform change invalidates it (rebuild with `sd readouts` before
  `sd analog`, `sd sector-scores`, gates). Keep sector and portfolio code out of those paths.
- **CLI output** mixes JSON log lines into stdout: filter with `grep -v '^{'`.
- **Pipes hide exit codes:** send pytest output to a file and check pytest's own exit code. The
  "nanobind ... reference counting" message at exit is harmless.
- **Dates:** the grid is `datetime64[s]`, Parquet caches return `[us]`: `.as_unit("s")`.
- **Edits:** multi-line replacements via Python with `assert old in s` (sed misses silently).
- **Bug injection:** mutate a whole expression; half-changed lines can survive via pandas
  index alignment.
- **PRs:** wait for checks to register before `gh pr checks --watch`; gate merges on
  `gh --json` all-pass. Stacked PRs: never merge with `--delete-branch` while another PR uses
  that branch as base (GitHub closes the dependent PR).
- **Pooled surrogate tests:** pass month-end rows only (`panel.pooled_m3`), 5x faster.
- **Sector features:** date sector periods by `first_available_at` (`proxy_lag_days` moves
  only that).

## 18. How to work with the owner

- Lead with results and evidence; flag weaknesses and failed tests plainly.
- Disagree when the evidence says so; cite sources.
- Before any irreversible or costly step (paid data, publishing, changing frozen rules), ask.
- When a decision changes: edit the affected section in place (this file, `docs/buildplan.md`
  or the `spec/` file) **and** append a dated entry to `spec/decisions.md`.
- **Keep always-loaded docs lean.** CLAUDE.md ≤ 250 lines and docs/PROGRESS.md ≤ 150 lines. Trim
  them at the end of every session that edits them, and at once if either is over. Keep only
  what a future session would get wrong without being told (current state, open work, rules,
  traps that cost real time). Cut finished-work narratives, dated history, reasons the code,
  tests, commits or reports already record, and duplicates of other docs. Move what must be
  kept but isn't needed every turn (the spec, append-only measurement tables, long
  verification detail) to files that aren't imported, such as `docs/buildplan.md` and
  `docs/measurements.md`, and leave a one-line pointer.
