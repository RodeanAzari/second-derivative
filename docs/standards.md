# Engineering, web and operations standards

Section numbers are global (map in `docs/buildplan.md` §0). Holds §15, §15c and §15d; §15b is `docs/security.md`.

## 15. Engineering standards

These are part of "done". A step that works but breaks one of them is not finished.

### 15.1 Environment and commands
- Python 3.12 (3.11 minimum), managed with `uv`; `uv.lock` is committed. Nothing is installed globally.
- One command each, also wired into `make` and CI: `uv sync` (install), `uv run pytest` (tests), `uv run ruff check .` and `uv run ruff format --check .` (lint, format), `uv run mypy src` (types), `uv run sd <command>` (the project CLI: `ingest`, `score --as-of`, `vol --as-of`, `backtest`, `report`, `serve`).
- `pre-commit` runs ruff, format, mypy, the docs limits (`scripts/check-docs.sh`) and the secret scan before every commit.
- Configuration comes from environment variables read through one `pydantic-settings` class; `.env.example` lists every variable with a comment and no real values. YAML config is validated by pydantic models on load: a bad file stops the run with the file, field and reason.

### 15.2 Code
- **Style.** ruff with rule sets E, F, I, B, UP, SIM, PT, S (security), RUF; line length 100; ruff format. mypy in strict mode, no `Any` in public signatures, `# type: ignore` only with the error code and a reason.
- **Shape.** Small pure functions for anything numerical: data in, data out, no hidden state. No module-level mutable state, no wildcard imports, no mutable default arguments. One responsibility per module, following the layout in §4.
- **Time.** Never call `datetime.now()`, `date.today()` or `time.time()` in engine code: take the as-of date or an injected clock. All dates and calendars go through the conventions module (§5). Timestamps are timezone-aware.
- **Data access.** Engine code reads observations only through `asof()` (§5). SQL is always parameterised; never build a query by joining strings.
- **pandas and numbers.** Explicit dtypes; no chained assignment; never `inplace=True`; index by date explicitly. float64 throughout; compare with a tolerance, never `==`. Missing values follow the staleness rules (§5): never fill silently, never let a NaN reach a score.
- **Randomness.** A seeded `numpy.random.Generator` is passed in as an argument. No global seed, no unseeded draws.
- **Errors.** One exception hierarchy (`SecondDerivativeError` → `DataError`, `ConfigError`, `LicenceError`, `ValidationError`). Fail loudly on bad data. No bare `except`, no swallowed exceptions; catch only what you can handle, and log the rest with context.
- **Logging.** `structlog`, JSON, one event per line with the run id, as-of date and code hash. No `print`. Never log secrets, tokens, emails, positions, rule text or licensed raw values.
- **Names and units.** Names say the unit where it could be confused: `spread_pct_points`, `lead_weeks`, `prob` (0–1) against `score` (0–100). Ids match `research/indicator_registry.csv`.
- **Docstrings.** Every public function: one line on what it returns, the units, and what "as of" means for it. Comments explain why, not what.

### 15.3 Tests
- pytest. No network in tests: ingestion is tested against recorded responses. Tests are deterministic (fixed seeds) and independent of order and of today's date.
- **Required property tests** (hypothesis): (1) no look-ahead: for random dates t1 < t2, scores as of t1 are identical whether or not data after t1 exists; (2) Bear Risk ≤ Correction Risk on every date; (3) category contributions sum to the change in the score; (4) coverage and staleness rules; (5) the time machine equals the cached as-of outputs (§19.1); (6) the level calculator: the chance of touching a level is never below the chance of finishing beyond it, falls as the level moves away and rises with the date (§20.7).
- **Required unit tests.** One fixture test per transform; every metric and bootstrap against a hand-computed fixture; every indicator's YAML validates; positive controls pass and negative controls fail (§10c).
- **Required web tests** (phase 5): each template renders with the fixture store; an automated accessibility check (axe) on every page; Playwright smoke tests for sign-up, sign-in, cancel, delete account, the time machine and a rule trigger; authorisation tests proving one member can never read another's data.
- **Coverage.** At least 90% of lines in `store`, `indicators`, `scores`, `validation`, `volatility`; at least 80% overall. Coverage is a floor, not the goal.
- Test data is synthetic or public and small. Never commit licensed raw data, real portfolio data or real email addresses.

### 15.4 Git, review and CI
- One branch and one pull request per step in the work breakdown (§13); nothing goes straight to `main`. Conventional commit messages (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- Every pull request says: what and why, the spec section it implements, how it was tested, and any §0 decision it touches. Update `CHANGELOG.md` for anything a reader of the site could notice.
- CI on every pull request: ruff, format, mypy, pytest with coverage, `pip-audit`, a secret scan (gitleaks), and a licence check on dependencies. A red check is never merged. While the checks cannot run (account billing since 2026-12-08; workflow disabled 2026-12-22; owner), a pull request may be merged on a local run of the same checks on its head commit (`ruff check`, `ruff format --check`, `mypy src`, full `pytest`, all passing), stated in the pull request; a check that ran and failed still blocks. Actions are pinned by commit hash and run with the least permissions that work.
- Tags `frozen-v1`, `production-v1` and their successors are never moved or deleted (§2 rule 3). Never rewrite history on `main`.

### 15.5 Dependencies
- Prefer the libraries named in §4. A new dependency needs one line of reason in the pull request.
- Licences: MIT, BSD, Apache-2.0, ISC, PSF, MPL-2.0 and NCSA (a BSD-style licence; `arch` uses it) are fine. Anything GPL, AGPL or "non-commercial" needs the owner's yes first.
- Versions are pinned through `uv.lock`; one update pull request a week; `pip-audit` findings are fixed or documented within 7 days.

### 15.6 Data and reproducibility
- Raw downloads are stored unchanged with a checksum and the download time; ingestion is idempotent (running it twice changes nothing).
- Reports are generated files in `reports/` carrying the git hash, the data snapshot date and the library versions. A report is never edited by hand.
- Schema changes are numbered migration files, applied in order and never edited after merging.
- Derived tables are cached by as-of date and code version; a code change invalidates the cache, never silently reuses it.
- Nightly encrypted backup of the store and the live log; a restore is tested every quarter and the result noted in `reports/`.

### 15.7 Performance
- The daily job (ingest, indicators, scores, analogs) finishes within 15 minutes on the owner's machine.
- Pages are served from cached outputs: 300 ms at the 95th percentile on the server; under 300 KB per page without fonts. Charts are server-rendered SVG. No client-side framework; htmx only where a page needs partial updates.

### 15.8 Definition of done
A step is done when: the "done when" line in §13 is met; tests exist and CI is green; the standards in §15–§15c hold; no secret, personal data or licensed raw value is in the repo or the logs; the affected spec section is still true (or was updated, with an entry in `spec/decisions.md`); and the owner has been shown what was built, including what failed.

## 15c. Web, accessibility and API standards

- **Accessibility.** WCAG 2.2 level AA. Semantic HTML first (headings in order, real buttons and links, labelled form fields, tables with header cells); everything works by keyboard with a visible focus ring; text contrast at least 4.5:1; nothing depends on colour alone (signs, words or shapes carry the meaning as well); respect `prefers-reduced-motion`. Every chart has a text summary and a link to its numbers as a table.
- **Colour-blind readers and light use.** The coral and aqua pair is checked in simulated red-green colour blindness at the phase-5 gate; if two states cannot be told apart without colour, fix the design. A light theme is required for the Weekly brief and How it works (reading in daylight and printing) and follows `prefers-color-scheme` elsewhere once its tokens are approved by the owner.
- **Browsers and sizes.** The last two versions of Chrome, Safari, Firefox and Edge; iOS Safari 16 and later. Layouts from 360 px to 1920 px with no sideways scrolling of the page (§12 phone rules).
- **Words and numbers.** English, sentence case, the wording rules of §12. Times are Eastern and say so. Numbers use the formats in §12 (64.0; +1.75 /wk; 2026-11-06 in logs).
- **Public pages** (home, how it works, evidence, weekly brief, past declines, pricing): a unique title and description, one canonical address, a sitemap entry, structured data where it fits. Account pages are marked `noindex`.
- **API.** FastAPI under `/api/v1`. Every read takes `as_of` and goes through the same engine as the pages. Requests and responses are pydantic models; errors are `application/problem+json` with a stable `type`; lists are paginated; responses carry an `ETag`; requests are rate-limited. The OpenAPI document is generated and checked into `docs/`. Licensed raw values are never returned (§14).
- **Email.** Table-based HTML with a plain-text part, tested in the major mail clients, charts as images with alt text.

## 15d. Operations and live monitoring
- **v1 is single-user (the owner).** Owner's machine or one small VM; scheduled jobs in GitHub Actions; DuckDB + Parquet with a nightly copy to object storage; secrets only in environment variables or Actions secrets. Before any second user: everything under "Before real users" in §15b.
- Every job writes a run record (start, end, rows, source status, code hash). Failures email the owner.
- **Monitoring from launch**, reported monthly: (1) data drift: population stability index of each indicator's last 52 weeks against its training distribution, flagged above 0.25; (2) calibration drift: running live Brier and log loss against the range the backtest implies (CUSUM alarm); (3) jump check: a day-to-day score move above 8 points is held for a data-error check before it is published; (4) revision check: recompute the last 52 weeks with the latest vintages and report the gap to the as-published values; (5) baseline check: live score against the volatility-only estimate.
- **Post-decline review** within 14 days of every 10% S&P 500 decline, and of every expired warning (§19.8).
- Model changes only at the January refit (§10 protocol 7); every change goes in the public changelog (§12 screen 12).
