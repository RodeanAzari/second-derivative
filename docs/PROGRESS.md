# Progress — updated 2026-12-29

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
- Holdout: repair 2 (PR #165) and the rehearsal (PR #169) are merged; all six components end `ok` on made-up values.
- Every report, scorecard and score cache predates the repairs: stale until the regrade.
- The market score cache was rebuilt on 2026-12-27 for repair 5.
- The evening jobs of 2026-12-29 ran and the web pages are current. **Ingestion is red, daily too since 2026-12-28:** the
  Labor Department refuses the state claims file (HTTP 403, `dol:ar539`), used only by `state_claims_dispersion`.
- The live volatility log has no reading for 2026-12-23 and 24 (stale score cache then): a late reading is not a live one.

## Handoff
**Owner, 2026-12-23: "go for it"** on Part 3 of `research/researchimprovements.md`. Designs go in `spec/decisions.md` before each
run. One PR per repair. **Next, in order:**
0. **Web app:** paused; next is item 3. Built: dashboard, a page per score, time machine, volatility outlook and level
   calculator, analogs, model portfolios, evidence. `uv run sd serve` shows it on 127.0.0.1:8800; `sd ui-data` writes its files
   and is the last step of both scheduled jobs (`docs/operations.md`). Screenshots: `data/ui/shots.sh`.
   - Designs: `spec/decisions.md` 2026-12-25 and 26. Past declines (spec/12, 28) is not built.
   - **Evidence:** the "neither would keep its grade" note is tied to the
     scorecard run of 2026-12-20 (`evidence.CHECKED_RUN`): remove it after the regrade.
   - Sectors and regime stay hidden; holdings wait for a sign-in (§2 rule 12).
   - Scores are percentiles: normal is 50 (`regime.yaml`), "Elevated" starts at 60 (spec/12).
   **Before the tag,** run leave-one-out with simulated markets once on made-up data: no real card has reached it yet.
3. **Repairs 4 and 5:** done (`spec/decisions.md` 2026-12-27). No training grade above C before the holdout, so §10b.6 gives at most
   half weight, and tiers C and P none. The 75-day industry lag stays: no live source. Coincident indicators are tested on detecting
   a recession, and such a grade gives no weight in Recession Risk. Sector scores use a one-day lag with no live source: settle
   that before any is shown. At the regrade, say on the web evidence pages that a coincident grade means detection.
4. **Power study: done.** One Benjamini-Hochberg family over all market and sector tests (owner, 2026-12-28) meets every target:
   5 to 7% false finds, 9 to 10% in the least favourable reading (`reports/m7_v3.md`). The rule is in the scorecards
   (`backtest/family.py`), and the international pooled test, which was too lenient, is repaired. Few useful indicators are found
   (10 to 17%): expect few grades.
   **Start here: the regrade is running** (owner's OK 2026-12-29; restarted 21:14 on bc44dfe after a rare case stopped
   it, PR #188), from the worktree `~/sd-regrade` through `data/checkpoints/regrade/go.sh`: sector runs, market, then the sectors
   again for their reports; about a day. Its log is `go.log` there. It pauses for the scheduled jobs; started again on the same code
   it reuses all saved work. It ends with "all three reports written, one family" or FAILED. Then: show the owner
   every grade won and lost, correct the web evidence pages, bring the reports to `main`, remove the worktree.
5. **Built on branch `feat/recession-curve` (worktree `~/sd-rec`), merged only after the regrade** (designs, results and the owner's
   choices: `spec/decisions.md` there, 2026-12-29). Before 2000, walk-forward: **Recession Risk from the curve** passes; shown as a
   marked chance only if `curve_10y3m` also earns a C in the regrade; page not built. **Sector risk ranking** passes
   (0.28 against 0.16 for a fixed list); page not built. **Horizon ladder** fails at 1 and 3 months: no forecast of falls beats
   the average, so Correction Risk becomes the "Conditions index" on the pages, with how often falls followed beside it.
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
