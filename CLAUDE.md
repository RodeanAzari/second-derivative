# CLAUDE.md — Second Derivative
@docs/PROGRESS.md

Section numbers are global: "§9c" (or "CLAUDE.md §13") means that section wherever the "Where to
look" table puts it. Code, tests and reports cite them, so never renumber.

## 0. Open decisions
**The build session must not decide these; the default applies until the owner answers** (full
table in `docs/buildplan.md` §0).
1. Held-out markets: decided, 8 of 15 by seed (`config/markets.yaml`).
2. ICE credit-spread history: not bought; `baa_spread`, `ebp`, `nfci` carry credit.
3. Production price vendor and display licence: prototype on yfinance/Stooq; nothing public.
4. Securities-law opinion: 3c-ii for the owner's private use only; model portfolios and member
   rules built but kept private.
5. Paid or licensed data: not bought, those indicators stay "not tested". Ask before buying.
6. Trademark/domain: name internal only. 7. Weekly brief: owner approves each issue.
8. Hosting: owner's machine plus GitHub Actions. 9. Subscription: one plan, free trial; price,
   trial length, card and provider open. 10. First customer: individuals. 11. Canadian data:
   not built. 12. Outside security review before billing: internal OWASP walk-through only.
13. Option chains: not bought; the level calculator uses Cboe indices and says it ignores skew.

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

**Owner:** an individual in Ontario, Canada, who wants a real product.

**Overrides of the global CLAUDE.md:** (a) build for the owner's own use first, so don't push for
outside users (global Rule 14) until the owner reopens it; (b) decisions go in the single log
`spec/decisions.md`, not `docs/decisions/`; (c) the specification is `spec/`, not `docs/spec.md`.

## 2. Non-negotiable rules (read twice)
1. **No look-ahead, ever.** Every value is stored with the date it became public. All computation queries data **as of** a date. A unit test must prove that truncating future data never changes any past score.
2. **Point-in-time macro data.** Use ALFRED vintages (first-published values) for revised series (payrolls, GDP, claims, CPI, etc.). For series without vintages, apply a documented publication lag.
3. **Frozen out-of-sample test, opened once.** Everything is trained, tuned and selected on pre-2000 data only (plus the discovery markets, §10c.3).
   The holdout (US 2000–2026 and the held-out markets) is opened **once, in phase 4**, after the whole system is frozen (`git tag frozen-v1`, hash
   recorded in `reports/`). Earlier phase gates use walk-forward tests on pre-2000 data, never the holdout. Every opening is logged in
   `reports/holdout_log.md` and the count is shown on the Backtest page. No re-tuning after seeing results: any change after an opening is a new
   version (`frozen-v2`) whose holdout result is labelled "second look".
4. **Fixed signs.** Every indicator declares its direction per score in YAML before any fitting. Calibration may change magnitudes within limits but may never flip a sign (Campbell & Thompson 2008 restriction).
5. **Combine weak signals within categories** before combining categories. Never let one indicator dominate a score.
6. **Same code path for backtest and live.** The only difference is the as-of date.
7. **Log every live reading** (append-only) so the real-time record can't be revised.
8. **Ask the owner before** adding any paid data source, changing score definitions/targets, changing frozen thresholds, or publishing anything publicly.
9. **Respect data licenses.** Do not build features that redistribute raw licensed data (see §14).
10. **Nothing ships without a scorecard.** Every indicator and metric is backtested and graded under §10b before it appears on the site or influences a score.
11. **Broker access is read-only.** Never call any order, instruction or trade tool of a broker connection, even if asked. Never store broker credentials or tokens in the repo. Portfolio data is personal financial information: minimum data, encrypted at rest, deletable on request (§9c).
12. **Security and privacy are part of "done".** No page that takes a sign-in, an email address, a payment or a position is built or shown without the standards in §15b (`docs/security.md`). Never weaken one to make a test pass or a demo work.

**Measurement rules.** Write every test design in `spec/decisions.md` before the run, and
change nothing after seeing numbers; a failed gate is reported to the owner (kill criteria,
`docs/buildplan.md` §13), never rescued by tuning. Every gate before phase 4 uses pre-2000
walk-forward only. Include negative and positive controls in every scorecard run.
**Frozen thresholds** (`config/regime.yaml`, `hurdles.yaml`, `market_labels.yaml`,
`sector_labels.yaml`, the read-out fragile cut-off 70): changing any needs the owner.

## 4. Commands and code map
WSL2 on the owner's PC (16 cores, 31 GB). Python 3.12, `uv`; DuckDB + Parquet. The second desktop
crashes: don't use it for runs whose numbers matter.
- Setup, once per clone: `make install` (`uv sync`, then installs the pre-commit hook).
- Quick check: `bash scripts/check.sh` (lint, types, all but the slowest tests; under 2 minutes).
- Full tests: `uv run pytest` (~17 min; add `--cov` for the coverage floor).
- Lint and types: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
- Docs limits: `bash scripts/check-docs.sh`. CLI: `uv run sd --help`.

`src/second_derivative/`: `ingest/`, `store/` (`asof.py`), `conventions/`, `indicators/`,
`scores/`, `analog/`, `sectors/`, `portfolio/`, `positions/` (the owner's holdings), `volatility/`,
`backtest/` (reports, gates, holdout), `validation/`, `web/` (local app: `sd ui-data`, then
`sd serve`), `cli.py`. `config/`: indicator YAMLs,
weights, frozen thresholds. `reports/`: generated. `research/indicator_registry.csv`: every
indicator id. `design/`: 42 page designs. `data/`: gitignored store, caches, logs.

## 5. Store and conventions
Engine code reads only through `asof(series_id, as_of)`; stored rows never change. Price return
for market labels and indicators, total return for sectors and portfolios, never mixed. The rest
loads from `.claude/rules/engine.md` with the code; full text in `docs/architecture.md` §5.

## 15. Definition of done and git
A step is done when its "done when" is met and shown, tests exist and pass, the standards hold
(`docs/standards.md`), no secret, personal or licensed raw data is in the repo or logs, the spec
is still true (or updated with a `spec/decisions.md` entry), and the owner has seen what was
built, including what failed. `scripts/check.sh` must pass; the Stop hook enforces it.
- Coverage ≥ 90% in store, indicators, scores, validation, volatility; ≥ 80% overall. Tests: no
  network, deterministic, any order.
- One branch and PR per step, never straight to `main`; conventional commits; the PR says what,
  why, spec section, how tested, §0 decisions touched.
- **CI is switched off (owner; back on with `gh workflow enable ci`), so nothing runs the slow
  tests for you:** merge only on a
  local ruff check, ruff format --check, mypy and full pytest on the head commit, stated in the PR; a
  failed check still blocks.
- Secrets live only in `.env`: never print them.
- Tags `frozen-v1`/`production-v1` never move; never rewrite `main`.
- A new dependency needs a reason; GPL/AGPL/non-commercial needs the owner's yes.

## Known failure modes (traps that cost real time)
- **Scheduled jobs** run from this checkout (weekdays 18:30, Saturday 10:00 Eastern) and log its
  commit: be on `main` with a clean tree then and at session end, and don't hold the DuckDB store
  (long reports, `sd regime`, `sd scorecards`, `sd readouts`). No run record: check
  `Get-ScheduledTaskInfo -TaskPath "\SecondDerivative\"` in `powershell.exe`, `data/logs/jobs-*.log`.
- **`sd readouts`** picks its cache folder from the git hash after loading data: a new file in the
  checkout sends the cache to a throwaway folder. Run it from a clean worktree of `main` with
  `DATA_DIR=/home/rodea/SecondDerivative/data`.
- **Market score cache** is keyed by commit over `analog.library.SCORE_CACHE_INPUTS`: an indicator
  YAML or transform change invalidates it (rebuild with `sd readouts` before the next
  18:30 job, since `sd vol-daily` needs it, and before `sd analog`, `sd sector-scores`, gates). Keep sector and portfolio code out of those paths.
- **CLI output** mixes JSON log lines into stdout: filter with `grep -v '^{'`.
- **Pipes hide exit codes:** send pytest output to a file and check its own exit code. The
  "nanobind ... reference counting" message at exit is harmless.
- **Edits:** multi-line replacements via Python with `assert old in s` (sed misses silently).
- **PRs:** gate merges on `gh --json` all-pass once checks have registered. Never merge a stacked
  PR's base with `--delete-branch` (GitHub closes the dependent PR).
- **Stop hook:** `scripts/check.sh` over 300 s counts as a failure, which a long run using most
  cores can cause. Say so; don't weaken the check. Pause your own jobs meanwhile (`kill -STOP`).
- **`/tmp` is in memory:** put store copies and other large files under `data/`.

## How we work (build loop)
**Each session and step**
1. Check the repo matches "Verified state" in PROGRESS.md; report any difference first.
2. Read the current phase file (`docs/phases/`) in full and the spec sections it names. Build only
   its steps, in order. Never invent a requirement or a result: look it up or ask.
3. Small steps: change, run the relevant tests, commit with its tests.
4. After each completed step rewrite PROGRESS.md; it is never a log. Worktree and subagent
   sessions report back instead of writing it.

**Subagents** (the owner wants them used): use them to speed the build when parts are independent,
such as separate repairs, or a review by someone who did not write the code. Not for small lookups.
- Give each one a narrow brief: goal, spec section, files, done-when, and the §2 rules that apply.
  One that edits gets its own worktree and branch; no two edit the same files.
- They never merge, tag, open the holdout, touch the live store or holdings, or change a frozen
  threshold or test design. Agree who may run long jobs: they share this machine's cores and memory.
- **Verify before using their work:** a report is a claim, not evidence. Read the whole diff
  against the spec, run the tests and checks yourself on their commit, inject a bug to see their
  tests catch it, and recompute any number you will quote. The PR says what a subagent did and how
  it was verified.

**End of each phase**
5. Go through the phase file's done-when list and show the evidence for each item.
6. `/code-review` and `/simplify`; `/security-review` if `positions/`, `accounts/`, `alerts/`,
   secrets or web code changed. Fix or record the findings.
7. Check code against spec and `docs/architecture.md`; update or flag differences.
8. Update the index in `docs/buildplan.md` §13, archive the phase file, prune the traps above,
   check the kill criteria, then write the next phase file and get the owner's OK.

**Session end**
9. A changed decision: edit the section in place **and** append a dated `spec/decisions.md` entry.
10. Add traps that cost time, fix wrong claims here, run `scripts/check-docs.sh`. Trim by moving.

## 18. How to work with the owner
- Lead with results and evidence; flag weaknesses and failed tests plainly.
- **Do not blindly agree:** push back with evidence and sources, propose alternatives, research
  more rather than folding.
- Before any irreversible or costly step (paid data, publishing, changing frozen rules), ask.

## Where to look
| Before you… | Read |
|---|---|
| start a step | the phase file in `docs/phases/` |
| plan a phase, check a gate or kill criteria (§13) | `docs/buildplan.md`, which also has the full § map |
| explain the product or its framework (§1, §3) | `spec/01-overview.md` |
| change modules, store or YAML schema (§4-§6) | `docs/architecture.md` |
| change scores, indicators, analogs, sectors, portfolio (§7-§9c) | `spec/07-scores.md` to `spec/09c-portfolio-risk.md` |
| label, test, grade or gate anything (§10-§10c) | `spec/10-validation.md` |
| ingest data (§11); run or fix jobs (§15d) | `spec/11-data.md`; `docs/operations.md` |
| build UI or features (§12, §15c, §19) | `spec/12-ui.md`, `spec/19-product-features.md`, `design/` |
| touch sign-in, email, payment, broker data (§15b) | `docs/security.md` |
| publish anything or use licensed data (§14) | `spec/14-legal.md` |
| touch volatility or options (§20) | `spec/20-volatility.md` |
| question a past choice | `spec/decisions.md` |
