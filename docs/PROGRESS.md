# Progress — updated 2027-01-02

Rewritten after each completed step, never appended to. Decisions go in `spec/decisions.md`, traps
in CLAUDE.md, phase detail in `docs/phases/`.

## Current phase
**Phase 4 (freeze and holdout), step 5 of 7** (`docs/phases/04-freeze-and-holdout.md`): the full dry run is done (2026-12-31,
3 h 10 min, no fault) and the owner's last four questions are settled. All reports were run again on one version of the code (2027-01-01): no verdict or grade changed. **Tagged `frozen-v1`** (`9c328f0`, 2027-01-02, `reports/frozen_v1.md`). **The holdout was opened on 2027-01-02** (`reports/holdout_v1.md`): Correction and Bear Risk, sector ranking and portfolio pass; Recession Risk, analogs, volatility and sector scores do not; `scorecards` was lost without a result. Next: item 6.
**Web app, brought forward from phase 5** (owner, 2026-12-25): local, for the owner alone. In progress.
**Phase 3c-ii** (`docs/phases/03c-ii-personal-portfolio.md`) is open in parallel: only the owner's
margin reads and the gate report are left.

## Active constraints
- The holdout is open and spent for `frozen-v1`. Nothing is tuned on what it showed: a change to scores or tests is `frozen-v2`, a
  "second look". The owner chose to see all scores' full
  history in the web app first, so the opening is a "second look" (`spec/decisions.md`
  2026-12-25, on `feat/web-ui`): the app computes no test after 1999, and nothing seen in it changes the system.
- Market scores are shown as percentiles: none beats its baselines before 2000. Recession Risk alone is a chance, from the curve,
  marked "one input, not yet tested after 1999".
- Analogs (market and sector) are shown as history, labelled "no forecast skill", beside the
  equal-weight benchmark. Sector scores, Theme Stress and the regime are computed and logged, but
  hidden.
- Portfolio drawdown forecasts always carry the exceedance note (`portfolio_gate.exceedance_note`).
  The conditioned variant was not adopted.
- Volatility outlook: private, labelled as option prices without their premium; 93-day range
  withheld.
- Any change under `src/` or `config/` makes every report stale for `sd freeze-check`.
- Holdings never enter the conversation: the owner runs `sd positions ...` in their own terminal.

## Verified state
- `main` holds test repairs 1 to 5, the month-average lag fix and the fix for revised industry data.
- The full suite takes 5 to 9 min instead of ~17 when split by test id over 10-14 processes, one thread and one
  `--basetemp` each: `data/checkpoints/repair2-holdout/pt.py N`. Other projects share the cores.
- `scripts/check.sh` takes ~3 min, over 5 while AlgoVerify runs its tests: then the Stop hook times out.
- Holdout: repair 2 (PR #165) and the rehearsal (PR #169) are merged; every component ended `ok` on made-up values, the two of 2026-12-30 included.
- All 25 live reports and all caches match the code (`f53d452`): `sd freeze-check` has nothing left but its own run of the tests.
  A change under `src/` or `config/` costs the whole refresh again (~21 h of machine time; scripts in `data/checkpoints/freeze/`).
- The evening jobs of 2027-01-01 ran and the web pages are current. **Ingestion is red, daily too since 2026-12-28:** the
  Labor Department refuses the state claims file (HTTP 403, `dol:ar539`), used only by `state_claims_dispersion`.
- The live volatility log has no reading for 2026-12-23 and 24 (stale score cache then): a late reading is not a live one.

## Handoff
**Owner, 2026-12-23: "go for it"** on Part 3 of `research/researchimprovements.md`. Designs go in `spec/decisions.md` before each
run. One PR per repair. **Next, in order:**
0. **Web app:** paused; next is item 3. Built: dashboard, a page per score, time machine, volatility outlook and level
   calculator, analogs, model portfolios, evidence, sectors in order of risk. `uv run sd serve` shows it on 127.0.0.1:8800; `sd ui-data` writes its files
   and is the last step of both scheduled jobs (`docs/operations.md`). Screenshots: `data/ui/shots.sh`.
   - Designs: `spec/decisions.md` 2026-12-25 and 26. Past declines (spec/12, 28) is not built.
   - Sector scores and regime stay hidden; holdings wait for a sign-in (§2 rule 12).
   - Scores are percentiles: normal is 50 (`regime.yaml`), "Elevated" starts at 60 (spec/12); Recession Risk: its base rate, +10.
3. **Repairs 4 and 5:** done (`spec/decisions.md` 2026-12-27). No training grade above C before the holdout, so §10b.6 gives at most
   half weight, and tiers C and P none. The 75-day industry lag stays: no live source. Coincident indicators are tested on detecting
   a recession, and such a grade gives no weight in Recession Risk. Sector scores use a one-day lag with no live source: settle
   that before any is shown.
4. **Power study: done.** One Benjamini-Hochberg family over all market and sector tests (owner, 2026-12-28) meets every target:
   5 to 6% false finds, up to 9.8% in the least favourable reading (`reports/m7_v3.md`). The rule is in the scorecards
   (`backtest/family.py`), and the international pooled test, which was too lenient, is repaired. Few useful indicators are found
   (10 to 17%): expect few grades.
   **The regrade is done** (2026-12-30); score members and the web evidence pages follow it.
5. **Built and checked before 2000** (designs, results, the owner's choices: `spec/decisions.md` 2026-12-29 and 30): **Recession Risk
   from the curve** passes, `curve_10y3m` earned its C, and its page is built; **sector risk ranking** passes
   (0.28 against 0.16 for a fixed list); **horizon ladder** fails, so Correction Risk is the "Conditions index" on the pages, with how
   often falls followed beside it, and Bear Risk has no row. Both pages are built; the sector prices are about 80 days old.
   Both are holdout components (`recession_curve`, `sector_ranking`), dry-run and rehearsed. The older
   reports were run again on 2026-12-31: no verdict changed (`spec/decisions.md`). **Start here: item 6.**
**Then, if the freeze goes ahead:**
6. Take the chance off the Recession Risk page (decided 2026-12-30); the sector page's note becomes "tested once on 2000 onward". Then the
   owner's choice on `scorecards` as `frozen-v2`, and step 5, the full-history walk-forward.
7. Show the owner what has not been shown yet: the phase-2 gate report, the graveyard and the
   operations step; the 3c-i equity-tail weakness (below); the first live volatility read
   (2026-12-17: 30-day forecast 15.8% against VIX 23.8; the 1990s fit sits low).
8. 3c-ii step 10 (gate report), once the margin reads are in.
9. Volatility: upcoming CPI and jobs-report dates for live readings are not built.

## Waiting on the owner
- **3c-ii:** about 5 evening margin reads over 2-3 weeks; one live `sd positions fetch` (Flex
  token); whether any ETF held is leveraged or inverse. How-to in the phase file.
- **Phase 4:** whether `scorecards` is run again as `frozen-v2`; later, the choice of step 6.
- **Price quotes** for sector volume and option data (CRSP, Cboe DataShop): drafts given to the
  owner; nothing sent by Claude.
- **Upcoming catalysts** (§19.14, phase 5): earnings-date source open; needs sector membership
  lists (§0 decision 3).
- **Second desktop** memory test (it crashed three times on deterministic jobs).
- Smaller: re-stamp NOAA rows stored before 2026-11-26 (suggested: leave them); add
  `sd jobs test-email` (offered); basket power after Benjamini-Hochberg; 171 publication lags
  shorter than ALFRED delays; baselines review.

## Results that shape later work
- **The regrade of 2026-12-30** (`reports/scorecards_v2.md`): ten market indicators have a C (four warn of a recession, four detect
  one, two for Correction Risk). `mood_safe_haven`, `coppock_curve` and the one sector grade are lost.
- **3c-i weakness:** every stock-heavy cell is exceeded more often than 10% (12-16% at the 90th
  percentile, ~7% at the 95th): the engine slightly understates equity tails, and only the Holm
  correction keeps those tests from rejecting (`reports/phase3c_gate.md`).
- Volatility: `vol_implied` fails to beat `vol_garch` at 30 days and both benchmarks at 93; the
  93-day range misses 52% of windows; grades C, U, U (`reports/volatility_gate.md`).
- Sector Correction Risk tracks market Correction Risk (correlation 0.91).
- `us_equity_150` was never liquidated in its 16 pre-2000 declines (the monthly reset to 1.5x
  sells stock after each down month).
- ALFRED rule widened 2026-12-01: market reports made before then would differ slightly on rerun.
