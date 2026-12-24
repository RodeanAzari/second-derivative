# Progress — updated 2026-12-24 (evening)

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
- In flight: branch `feat/holdout-simulated-markets` (worktree `~/sd-holdout-paths`, item 1 below). Every report, scorecard and score cache predates the repairs: stale until the regrade.
- Daily job: red from 2026-12-18 to 2026-12-22 because of one EIA file, now replaced (`spec/decisions.md` 2026-12-23).
  The 2026-12-23 and
  2026-12-24 daily runs were green; check the 2026-12-26 weekly one. The live log's first entry is 2026-12-18; it
  includes the 93-day range, written before that was withheld.

## Handoff
**Owner, 2026-12-23: "go for it"** on the plan in `research/researchimprovements.md` Part 3: repair the test and regrade;
Recession Risk from the yield curve alone; sector risk ranking and horizon ladder; freeze on hold. Designs go in
`spec/decisions.md` before each run. One PR per repair. **Next, in this order:**
1. **Repair 2 on the holdout: design committed, code written, not tested. Start here.** Branch
   `feat/holdout-simulated-markets`; design in its last `spec/decisions.md` entry. Done: lint, types, and training paths
   bit-identical on the real store (`digest.py` against `digest_before.txt`). **Left:** (a) tests on a made-up market with a
   frozen window (path reads as the pipeline, before and after the first redrawn day; larger p in card, leave-one-out and
   noise line; full against descriptive path counts; grade U without paths or on a failed size check; report lines), with
   injected bugs; (b) the design's checks on the real store at 1975-1999; (c) `sd holdout-run --dry-run --component
   scorecards`, and the sector simulation alone; (d) full suite, PR, merge. Helpers in `data/checkpoints/repair2-holdout/`
   (`pt.py N [tests]` splits tests over N processes).
   In the regrade (item 3) the training paths run once per code version: about 4 h market, 6 h sector, 14 workers.
2. **Repair 4,** false-discovery families per score and one test over all pre-2000 years; then **repair 5,** the industry lag
   (one day only with a live same-day source). Scan the sector indicators for undeclared resting values.
   **Coincident indicators** (`sahm`, `cfnai_ma3`, `chauvet_piger`, `sos_indicator`, `state_labor_stress`,
   `uv_recession_classifier`) are to be graded
   on how fast they detect a recession (owner, 2026-12-23). Write the test and its null in `spec/decisions.md` first:
   today the hurdle p is the leading AUC (`validation/scorecard.py`, `run_card`), and `statistic: detection_speed` is not read.
3. Rerun the power study, then regrade everything. Expect no graded Bottoming or Rebound indicator.
4. Then Recession Risk from the curve, the sector ranking and the ladder, each pre-registered.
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
- **Phase 4:** the open questions in the phase file, including the trigger-tag review. **New, 2026-12-24:** the dry run
  ends in 1999, so it cannot show a crash caused by later data (one was found, now fixed). Suggested: one rehearsal on
  2000-2026 with the real dates but made-up values, before the opening. Yes or no?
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
