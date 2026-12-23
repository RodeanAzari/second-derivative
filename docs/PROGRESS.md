# Progress — updated 2026-12-22

Rewritten after each completed step, never appended to. Decisions go in `spec/decisions.md`, traps
in CLAUDE.md, phase detail in `docs/phases/`.

## Current phase
**Phase 4 (freeze and holdout), step 2 of 7** (`docs/phases/04-freeze-and-holdout.md`): every
holdout component is built and has had its own dry run; the full dry run is next.
**Phase 3c-ii** (`docs/phases/03c-ii-personal-portfolio.md`) is open in parallel: only the owner's
margin reads and the gate report are left.

## Active constraints
- The `frozen-v1` tag and the one holdout opening each need the owner's separate yes, given after
  the full dry run. Nothing touches holdout data before that.
- All five market scores are shown as percentiles: none beats its baselines before 2000.
- Analogs (market and sector) are shown as history, labelled "no forecast skill", beside the
  equal-weight benchmark. Sector scores, Theme Stress and the regime are computed and logged, but
  hidden.
- Portfolio drawdown forecasts always carry the exceedance note (`portfolio_gate.exceedance_note`).
  The conditioned variant was not adopted.
- Volatility outlook: private, labelled as option prices without their premium; 93-day range
  withheld.
- Any change under `src/` or `config/` makes every report stale for `sd freeze-check`.
- Caches `sector_scores` and `analog_gate` are stale: rebuilt at the freeze, not used by the
  scheduled jobs.
- Holdings never enter the conversation: the owner runs `sd positions ...` in their own terminal.

## Verified state
- Branch: `main`, with the docs restructure and enforcement merged (PR #145).
- Last passing checks: full pytest (1414 tests), ruff, format and mypy on the head of PR #145.
- CI: the `ci` workflow is disabled on GitHub (owner, 2026-12-22: Actions usage ran out). Turn it
  back on with `gh workflow enable ci` once usage is available.
- **Known red test, on `main` too:** `tests/test_vol_realised.py::test_no_look_ahead` can fail by rounding (relative
  7e-11 against 1e-12; replay seed=1358091, position=360, days=9, weekend_shift=2). Not look-ahead:
  `volatility/realised.py:188` subtracts running sums. Fix the sum on its own branch with this case as a regression
  test; don't loosen the tolerance. It blocks the merge of `docs/research-improvements` (1413 of 1414 passed at 2311353).
- In flight: the improvement research (Handoff 1-3); no job running.
- Daily job: red on 2026-12-18 and 2026-12-21 (EIA, below). The live log's first entry is 2026-12-18; it
  includes the 93-day range, written before that was withheld.

## Handoff
**First, at the start of the next session: finish the improvement research** (owner, 2026-12-22: "dig deep, be
creative and ambitious"). Branch `docs/research-improvements`, worktree `/home/rodea/SecondDerivative-research`.
1. Read `research/researchimprovements.md` (Part 1 with its corrections in §1.7, then the design in §2.1) and the six
   reports in `research/agent-reports/`.
2. **Check two reported faults first,** in the code and with your own numbers: the surrogate test passes price-based
   Bottoming/Rebound indicators in markets with no skill (`few-events-statistics.md`), and on/off flags are ranked
   by drift, which would cost `coppock_curve` its A (`indicator-audit.md`). Then the recession-week labels and the
   75-day industry lag. Report to the owner; a fix changes graded results, so it needs their yes.
3. Amend §2.1 with the simulated-market null, commit, then run experiments A-F (**none has been run**). Report every
   test as §2.2. Then write Part 3: the best ideas from the reports, ranked, with a plan. Short summary to the owner.
4. **Freeze: recommended on hold.** The pipeline has about 0% power (`reports/m7_v1.md`) and only two graded
   indicators would enter the one opening, both now in doubt (point 2). The owner has not answered; ask, don't run the ~22 h dry run before.
   If they go ahead anyway, settle the open questions in the phase-4 file first.
5. **EIA key.** Ask the owner to register the free key (https://www.eia.gov/opendata/register.php) and add
   `EIA_API_KEY=...` to `.env`. The daily job is red because www.eia.gov blocks our client site-wide (HTTP 403).
   Fix: move the five EIA series to api.eia.gov v2, and check the API values equal the stored rows before merging.

**Then, if the freeze goes ahead:**
6. The full dry run (all 7 components, ~22 h), in a slot clear of 18:30 weekdays and Saturday
   10:00. After it, the freeze steps of the phase file.
7. Show the owner what has not been shown yet: the phase-2 gate report, the graveyard and the
   operations step; the 3c-i equity-tail weakness (below); the first live volatility read
   (2026-12-17: 30-day forecast 15.8% against VIX 23.8; the 1990s fit sits low).
8. 3c-ii step 10 (gate report), once the margin reads are in.
9. Volatility: upcoming CPI and jobs-report dates for live readings are not built.

## Waiting on the owner
- **3c-ii:** about 5 evening margin reads over 2-3 weeks; one live `sd positions fetch` (Flex
  token); whether any ETF held is leveraged or inverse. How-to in the phase file.
- **Phase 4:** the open questions in the phase file, including the trigger-tag review.
- **Price quotes** for sector volume and option data (CRSP, Cboe DataShop): drafts given to the
  owner; nothing sent by Claude.
- **Upcoming catalysts** (§19.14, phase 5): earnings-date source open; needs sector membership
  lists (§0 decision 3).
- **Second desktop** memory test (it crashed three times on deterministic jobs).
- Smaller: re-stamp NOAA rows stored before 2026-11-26 (suggested: leave them); add
  `sd jobs test-email` (offered); basket power after Benjamini-Hochberg; 171 publication lags
  shorter than ALFRED delays; baselines review.

## Results that shape later work
- Only `mood_safe_haven` (Bottoming) and `coppock_curve` (Rebound) earned a market grade; 86
  rejected (`reports/graveyard_v1.md`). Sector: one grade C (`sector_drawdown_52_week_high`,
  Sector Bottoming), everything else U.
- **3c-i weakness:** every stock-heavy cell is exceeded more often than 10% (12-16% at the 90th
  percentile, ~7% at the 95th): the engine slightly understates equity tails, and only the Holm
  correction keeps those tests from rejecting (`reports/phase3c_gate.md`).
- Volatility: `vol_implied` fails to beat `vol_garch` at 30 days and both benchmarks at 93; the
  93-day range misses 52% of windows; grades C, U, U (`reports/volatility_gate.md`).
- Sector Correction Risk tracks market Correction Risk (correlation 0.90).
- `us_equity_150` was never liquidated in its 16 pre-2000 declines (the monthly reset to 1.5x
  sells stock after each down month).
- ALFRED rule widened 2026-12-01: market reports made before then would differ slightly on rerun.
