# Progress — updated 2026-12-25 (afternoon)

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
- `main` holds test repairs 1 (PR #149), 3 (PR #150), 2 (market PR #155, sector PR #160), the month-average lag
  fix (PR #158) and the fix for revised industry data (branch `fix/revised-panels`, `spec/decisions.md` 2026-12-24).
  `sd sector-scorecards` has not been run in full with its paths: the regrade is the first time.
- The full suite takes ~5 min instead of ~17 when split by test id over 10-14 processes, one thread and one
  `--basetemp` each, as `scripts/check.sh` does by file. Check for other projects' jobs first: they share the cores.
- CI: the `ci` workflow is disabled on GitHub (owner, 2026-12-22: Actions usage ran out). Turn it
  back on with `gh workflow enable ci` once usage is available.
- In flight: items 0, 1 (worktree `~/sd-holdout-paths`) and 2 (`~/sd-rehearsal`, stacked on 1) below. Every report,
  scorecard and score cache predates the repairs: stale until the regrade.
- Daily job: red from 2026-12-18 to 2026-12-22 because of one EIA file, now replaced (`spec/decisions.md` 2026-12-23).
  The 2026-12-23 and
  2026-12-24 daily runs were green; check the 2026-12-26 weekly one. The live log's first entry is 2026-12-18; it
  includes the 93-day range, written before that was withheld.

## Handoff
**Owner, 2026-12-23: "go for it"** on the plan in `research/researchimprovements.md` Part 3: repair the test and regrade;
Recession Risk from the yield curve alone; sector risk ranking and horizon ladder; freeze on hold. Designs go in
`spec/decisions.md` before each run. One PR per repair. **Next, in this order:**
0. **Speed-up (owner's request, 2026-12-25): first part done,** PR #163 (worktree `~/sd-perf`; numbers in the PR). Weekly
   features of revised monthly series 7-24x faster, a sector card's surrogate test 2.2x, its skill 1.6x; same results.
   No whole run is timed. **Next to profile:** the simulated paths (about 10 h of the regrade), with `build.py` then
   `ppath.py` in `data/checkpoints/perf/` (on a copy of the store). **Then,
   before the regrade: leave-one-out reuses one set of surrogates** (owner's yes): first settle the open points in
   `spec/decisions.md` (2026-12-25).
1. **Repair 2 on the holdout: built and tested; check (c) has finished. Start here.** Branch
   `feat/holdout-simulated-markets` at 037141c: full suite passes, paths equal the pipeline's own reading on the real
   store, 1975-1999. The dry run ended 07:18, both parts exit 0 (scorecards 8,054 s,
   sector simulation 5,883 s); its report `data/holdout_dry/scorecards.md` is **not read yet.** Then: read it (check 2 on
   the full cards, paths left out, times), PR, merge.
   PR notes: `sum_of_parts` percentile up to 0.42 points off (training approximation); rounding ties under 0.03 points;
   `vol_touch_prob` differs from 1990 because paths have no VIX. All files are in `data/checkpoints/repair2-holdout/`
   (`pt.py N [tests]` splits tests over N processes).
   In the regrade the training paths run once per code version: about 4 h market, 6 h sector, 14 workers (before the speed-up).
2. **Holdout rehearsal (owner's yes, 2026-12-25): design committed (585fbc3, `spec/decisions.md` on `feat/holdout-rehearsal`),
   no code yet.** `sd holdout-run --rehearse`: real 2000-2026 dates, values made from pre-2000 history run backwards. To
   build: `backtest/rehearsal.py` (scratch store), a store path passed into `cli._holdout_component`, small counts passed to
   `holdout_run.scorecards` and `sector_scorecards`, and a wrapper on `heldout_markets.stored_source`. Main test: changing
   every value from 2000 on in the source store must not change the scratch store. Details the design needs: S&P return on
   day k = return of the k-th last day, as in the French files (levels start one period back); open, high, low and close
   share the close's last level. Run it once when built (without `volatility`: stale score cache), again before the tag.
3. **Repair 4,** false-discovery families per score and one test over all pre-2000 years; then **repair 5,** the industry lag
   (one day only with a live same-day source). Scan the sector indicators for undeclared resting values.
   **Coincident indicators** (`sahm`, `cfnai_ma3`, `chauvet_piger`, `sos_indicator`, `state_labor_stress`,
   `uv_recession_classifier`) are to be graded
   on how fast they detect a recession (owner, 2026-12-23). Write the test and its null in `spec/decisions.md` first:
   today the hurdle p is the leading AUC (`validation/scorecard.py`, `run_card`), and `statistic: detection_speed` is not read.
4. Rerun the power study, then regrade everything. Expect no graded Bottoming or Rebound indicator.
5. Then Recession Risk from the curve, the sector ranking and the ladder, each pre-registered.
   **Freeze stays on hold:** no ~22 h dry run before the regrade.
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
- **Under a corrected test neither graded market indicator holds** (2026-12-23, §1.8 of the research file).
  The one sector grade below is price-based too and has not been rechecked.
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
