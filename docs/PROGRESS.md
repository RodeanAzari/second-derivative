# Progress — updated 2026-12-28

Rewritten after each completed step, never appended to. Decisions go in `spec/decisions.md`, traps
in CLAUDE.md, phase detail in `docs/phases/`.

## Current phase
**Phase 4 (freeze and holdout), step 2 of 7** (`docs/phases/04-freeze-and-holdout.md`): every
holdout component is built and has had its own dry run; the full dry run is next.
**Web app, brought forward from phase 5** (owner, 2026-12-25): local, for the owner alone. In progress.
**Phase 3c-ii** (`docs/phases/03c-ii-personal-portfolio.md`) is open in parallel: only the owner's
margin reads and the gate report are left.

## Active constraints
- The `frozen-v1` tag and the one holdout opening each need the owner's separate yes, given after
  the full dry run. No test runs on holdout data before that. The owner chose to see all scores' full
  history in the web app first, so the opening is a "second look" (`spec/decisions.md`
  2026-12-25, on `feat/web-ui`): the app computes no test after 1999, and nothing seen in it changes the system.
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
- `main` holds test repairs 1 to 5, the month-average lag fix and the fix for revised industry data.
  `sd sector-scorecards` has not been run in full with its paths: the regrade is the first time.
- The full suite takes 5 to 9 min instead of ~17 when split by test id over 10-14 processes, one thread and one
  `--basetemp` each: `data/checkpoints/repair2-holdout/pt.py N`. Other projects share the cores.
- `scripts/check.sh` takes ~3 min, over 5 while AlgoVerify runs its tests: then the Stop hook times out.
- **Model portfolios:** first outlook logged for 2026-12-24 (entry 3).
- Holdout: repair 2 (PR #165) and the rehearsal (PR #169) are merged; all six components end `ok` on made-up values.
- Every report, scorecard and score cache predates the repairs: stale until the regrade.
- The market score cache was rebuilt on 2026-12-27 for repair 5.
- Ingestion: daily green to 2026-12-25. Weekly red on 2026-12-19 and 26: the Labor Department refuses the state
  claims file (HTTP 403, `dol:ar539`), used only by `state_claims_dispersion`.
- **`sd vol-daily` failed on 2026-12-23 and 24** (stale score cache, since rebuilt). The live
  volatility log ends at 2026-12-22: missed days are not filled in, since a reading logged late is not a live one.

## Handoff
**Owner, 2026-12-23: "go for it"** on the plan in `research/researchimprovements.md` Part 3: repair the test and regrade;
Recession Risk from the yield curve alone; sector risk ranking and horizon ladder; freeze on hold. Designs go in
`spec/decisions.md` before each run. One PR per repair. **Next, in order:**
0. **Web app:** paused; next is item 3. Built: dashboard, a page per score, time machine, volatility outlook and level
   calculator, analogs, model portfolios, evidence. `uv run sd serve` shows it on 127.0.0.1:8800; `sd ui-data` writes its files
   and is the last step of both scheduled jobs (`docs/operations.md`). Screenshots: `data/ui/shots.sh`.
   - **Check first:** after the Monday 2026-12-28 18:30 run, `data/logs/ui-data.log` must show no error and end
     with "model portfolios: logged, 2026-12-28" and "evidence: 113 indicators, ...", and the volatility and portfolio pages must no longer say their reading
     is behind.
   - Designs: `spec/decisions.md` 2026-12-25 and 26. Past declines (spec/12, 28) is not built.
   - **Evidence:** the "neither would keep its grade" note is tied to the
     scorecard run of 2026-12-20 (`evidence.CHECKED_RUN`): remove it after the regrade.
   - Sectors and regime stay hidden; holdings wait for a sign-in (§2 rule 12).
   - Scores are percentiles: normal is 50 (`regime.yaml`), "Elevated" starts at 60 (spec/12).
   **Before the tag,** run leave-one-out with simulated markets once on made-up data: no real card has reached it yet.
3. **Repair 4:** done (`spec/decisions.md` 2026-12-27, "Repair 4"). No training grade above C before the holdout, so §10b.6 gives at most half weight, and tiers C and P none.
   **Repair 5:** done (`spec/decisions.md` 2026-12-27, "Repair 5"). The 75-day industry lag stays: no live source. Five
   sector indicators declare a resting value. Coincident indicators are tested on detecting a recession (label, family and
   controls of their own); such a grade gives no weight in Recession Risk. The authors knew these recessions, so a pass is no
   independent evidence. Sector scores use a one-day lag with no live source: settle that before any is shown.
   At the regrade, say on the web evidence pages that a coincident grade means detection (the shown run still used the old label).
4. **Start here: the owner decides on the family rule.** The power study on the repaired test (`reports/m7_v2.md`,
   `spec/decisions.md` 2026-12-28) **missed its main target**: 10 to 33% of finds are false (allowed: 10%), because each of 28
   families gets its own 10%. Test size and the grade C target were met. **No regrade, and no change of hurdle or family, before
   the owner's answer.** Suggested: one family over all tests of a run (about 10 to 11%, but fewer useful ones found), and first
   check the international pooled test: useless ones pass tier A at 1.15%, not 0.62%. Either needs its own design entry, then `sd m7` on a
   new seed (~3.5 h on 14 cores). Then the regrade; expect few grades.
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
