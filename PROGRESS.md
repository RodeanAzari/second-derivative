# Progress and handoff

Read this after CLAUDE.md at the start of every session. It holds only what the next session
needs: where the build is, what to do next, what waits on the owner, and lessons that are not
written anywhere else. Update it at the end of every session: replace stale lines, don't append
a diary. Decisions and their reasons belong in `spec/decisions.md`, not here.

_Last updated: 2026-12-08 (phase 3c-i steps 1-4)._

## Where we are

- **Phase 2:** all six steps built. The gate (`reports/phase2_gate.md`) is **not met yet**,
  only because data health needs two green weeks of scheduled runs. Every scheduled run from
  2026-11-26 to 2026-11-30 was killed mid-run with no record (fixed 2026-11-30, PR #45: hidden
  console, battery allowed). First complete scheduled runs: daily and weekly on 2026-11-30, both
  green (NOAA no longer stale). Earliest pass: the window 2026-11-27 to 2026-12-10, if 6 of the
  8 weekdays 12-01..12-10 run green and Saturday 12-05's weekly run is green.
- **Phase 3 (analog engine):** owner approved starting it while the data-health window runs.
  The plan is CLAUDE.md §13 "Phase 3 work breakdown". **Step 1 (event library v1) built**
  (`analog/library.py`, `sd report events-v1`, `reports/events_v1.md`); its trigger tags wait
  for the owner's review. **Step 2 (snapshot match) built** (`analog/snapshot.py`, PR #46) and
  **step 3 (trendline match) built** (`analog/trendline.py`, PR #48); choices for both in
  `spec/decisions.md` 2026-11-30. **Step 4 (forecast) built** (`analog/forecast.py`,
  `sd analog --as-of`); choices in `spec/decisions.md` 2026-12-01.
  **Step 5 (gate) done: not met** (`reports/phase3_gate.md`, `sd phase3-gate`, PR #52).
  Coverage met (78.9%), skill not: the matching is worse than weighting every episode week
  equally (pinball 2.07 vs 1.91 points, t +3.90). **Owner chose (2026-12-01): show the
  analogs as history, not as a forecast** (spec/09, spec/12 screen 4, `spec/decisions.md`):
  `sd analog` now says "no forecast skill" and prints the equal-weight benchmark beside the
  matches' ranges. Phase 3 is closed.

## Next steps, in order

1. **Phase 3b approved** (owner, 2026-12-01; CLAUDE.md §13 "Phase 3b work breakdown",
   `spec/decisions.md`): French data for research only, T_s from 1950-1999 volatility,
   percentile display by default, and sector analogs added as step 7 (history, no skill claim).
   **Step 1 built** (`sectors/`, `sd sectors`, `reports/sectors_v1.md`; choices in
   `spec/decisions.md` 2026-12-01 build); owner approved it and chose the S&P 500 as the T_s
   reference: **T_s frozen** in `config/sector_labels.yaml` (load with
   `sectors.registry.load_thresholds`). **Step 2 built** (PR #60): 11 pre-registered `config/indicators/sg__*.yaml` (scope
   `sector_generic`), a `sector` provider (`sectors/inputs.py`: the sector's and the French
   market's total-return indexes through `asof(..., proxy_lag_days=1)`), new transforms
   `leadership_break`, `sector_runup`, `sector_runup_accel`, `bsadf` (critical value 0.55).
   `load_indicators()` returns market indicators only; pass `scopes=SECTOR` for the sector ones.
   **Step 3 built** (2026-12-01): 27 sector-specific YAMLs (one sector each, tier B), 14 FRED
   series + World Bank copper + EIA weekly crude stocks ingested, `seasonal_gap` transform,
   registry `history_start` filled for all 166 sector rows (sources and URLs in `note`).
   Choices for both steps in `spec/decisions.md` 2026-12-01 (build, phase 3b steps 2 and 3).
   Owner approved the pre-registration and asked for a second batch (2026-12-01), **built**:
   12 more indicators (WSTS chip billings, NAHB, EIA crack spread and rig counts, French
   industry BE/ME for relative valuation, broad dollar and CRE standards via the new
   `source.splice`); 39 sector-specific, 50 sector indicators in all.
   ALFRED history rule widened (owner, 2026-12-01): periods before a series' first listed
   vintage are history (lag-stamped), except `model_history` indices; FRED re-ingested.
   Market reports made before then used the old dates (CPI before 1971, GDP before 1960, bank
   credit, mortgage rate); rerunning a market scorecard will differ slightly.
   **Step 4 built** (PR #64, 2026-12-01): `validation/panel.py`, `backtest/sector_scorecards.py`,
   `backtest/sector_features.py`, `uv run sd sector-scorecards`; test design in
   `spec/decisions.md` (build, phase 3b step 4), fixed before any real run. The first full run
   (started 2026-12-01, commit 8264136) **crashed on 2026-12-03 12:10** after ~38 h: a CPCV
   fold purged to no training rows raised a numpy error, which stopped the whole run and lost
   every unsaved pooled card. Fixed in PR #69, with: one failing test no longer discards the
   others (they finish and are saved, then the run fails listing every error); spliced
   indicators (broad dollar, CRE lending) are read from the older series before the main one
   starts (they were wrongly "no usable data before 2000"). A tiny-size run of every batch-1
   (101) and batch-2 (84) test went through with no crash before the restart.
   Both batches stop LOEO at the first window with p >= 0.10, most discovery positives first
   (owner, 2026-12-03; same gate, the report names the first breaking window, not the worst).
   **Batch 1 done** (2026-12-04, PR #72, `reports/sector_scorecards_v1.md`): 44 tests, one
   grade C (`sector_drawdown_52_week_high` for Sector Bottoming), every Sector Correction Risk
   and Relative Risk test grade U; controls behave (0 of 46 negatives pass, 3 of 3 positives).
   The full run was at 6feb518; the report was regenerated at c9a31a9 from its saved cards
   after a text fix (PR #71: the 9 live-path features had been listed as "left out"); the CSV
   is byte-identical. Worktree removed. Shown to the owner 2026-12-04.
   **Batch 2 done** (2026-12-07, PR #74, `reports/sector_scorecards_v2.md`): 26 tests, all
   grade U; `dividend_yield_vs_market` passes the tier-A hurdle on Relative Risk, Relative
   Opportunity and Long-run Relative Opportunity (q 0.028) but fails the 1990s replication and
   sits at or below the noise line. Controls behave (0 of 56 negatives, 2 of 2 positives). Run
   on this PC (worktree `/home/rodea/sd-run-sector-scorecards-v2`, removed).
   **Open item resolved (2026-12-07):** the implausible pre-1970 replication p (0.998-1.000)
   of `relative_valuation_vs_market` was a bug in the multivariate IAAFT: an unweighted phase
   vote let a constant column (healthcare and precious miners have one annual value before
   1970) pull every surrogate back to the original. Fixed with the amplitude-weighted vote of
   Schreiber & Schmitz 2000 (`spec/decisions.md` 2026-12-07). Only those 5 pre-1970 p values
   (4 tests + 1 control) were affected, no grade changes; `reports/sector_scorecards_v2.md`
   is left as generated (its 5 values are wrong until any rerun; owner to decide whether a
   ~38 h rerun is worth it).
   **Second desktop:** a copy of batch 2 there crashed three times (two numpy segfaults, one
   impossible index; different points in identical deterministic jobs), while this PC ran
   batches 1 and 2 with no fault. Its 64 results that overlap matched every grade (6 noise
   lines differ, all on the 36-month score: AVX-512 here vs AVX2 there). Likely hardware
   (memory or CPU overclock); owner asked to run a memory test. Don't use it for runs whose
   numbers matter until that checks out.
   **Step 4b** (owner, 2026-12-02; CLAUDE.md §13, `spec/decisions.md` 2026-12-02 and 12-03):
   pre-registered in PR #66 (two Relative Opportunity scores, 12 months/10 points and 36
   months/20 points; five crowding and valuation indicators; new-score signs on relative
   strength and the run-up); data and code in PR #67 (French monthly returns with and without
   dividends; crowding series; `opportunity_label`; `sd sector-scorecards --batch 2`).
   **Step 5 built** (2026-12-08): exposure signs pre-registered (owner; PR #78), then
   `sectors/scores.py`, `uv run sd sector-scores` (13 min), `reports/sector_scores_v1.md`;
   choices in `spec/decisions.md` 2026-12-08. Outputs cached in
   `data/derived/sector_scores/<commit>/<sector>__<score>.parquet` (read with
   `sectors.scores.load`); the market layer reads the market cache rebuilt at b510cd0.
   Relative, Bottoming, Rebound and Opportunity scores sit at 64-70% coverage by design (no
   sector-specific layer). Sector Correction Risk tracks the market's closely (0.90), so
   expect step 6 to find little beyond market Correction Risk x beta.
   **Step 6 done: gate not met** (2026-12-08, `reports/phase3b_gate.md`, `sd phase3b-gate`,
   ~1 min; design pre-registered in PR #80, code PR #81). Sector Correction Risk beats base
   rate, 200-day rule and market CRS x beta in 0 of 13 sectors (0 of 13 against base rate and
   200-day alone; none in either sub-sample). Only gold miners and software had years with no
   fit (separation / late start; decisions addendum 2026-12-08).
   **Owner chose (2026-12-08): hide the sector scores and Theme Stress** (computed and
   logged, not shown); sectors shown as history. **Step 7 built** (2026-12-08,
   `analog/sector.py`, `sd analog --sector <id> --as-of`, a few seconds per call): matches
   for any 1990s week in every tested sector; early weeks error where a sector's scores or
   prices have not started (e.g. healthcare and gold miners in 1975, software before its 1980 start).
   Choices in `spec/decisions.md` 2026-12-08. **Phase 3b closed.**
2. **Phase 3c-i approved** (owner, 2026-12-08): plan in CLAUDE.md §13 "Phase 3c-i work
   breakdown", choices in `spec/decisions.md` 2026-12-08 (proxies, two portfolios hidden,
   look-through moved to 3c-ii, gate on pre-2000 origins only, conditioning must earn its place).
   **Steps 1-4 built** (2026-12-08, merged on local runs: #85, #87 (with step 2's #86), #90 (= #88)): `portfolio/returns.py`,
   `model.py`, `engine.py`, `margin.py`, `replay.py`; `uv run sd portfolio history`,
   `outlook --as-of`, `replay` (pre-2000 dates only; each a few seconds). Build choices in
   `spec/decisions.md` 2026-12-08 (build, phase 3c-i steps 1-4). **Next: step 5, the gate.**
   Its test design is pre-registered (`spec/decisions.md` 2026-12-08, build, phase 3c-i step
   5): build exactly that and run it; change nothing in the engine for the gate.
   Note for step 5: Correction Risk's walk-forward probability comes from the phase-1 gate's
   mapping (`backtest/baselines.walk_forward`); the conditioned variant reweights bootstrap
   blocks, so `engine.block_indices` needs weights.
3. **On or after about 2026-12-10:** run `uv run sd phase2-gate`, check `uv run sd jobs status`,
   and show the owner the phase-2 gate report, the graveyard and the step-5 operations.

## Waiting on the owner

- **Personal use first** (owner, 2026-12-08, `spec/decisions.md`): build for the owner's own
  use; commercial and public-launch work comes after the owner has used it and likes it.
  Decided 2026-12-08: phase 3c-ii (the owner's own positions, read-only) goes ahead for the
  owner's private use without the legal opinion; it comes after the phase-3c-i gate (step 5).

- **Price quotes for sector volume and option data** (2026-12-02): drafts for CRSP and Cboe
  DataShop were given to the owner to send; nothing was sent by Claude. Without them, sector
  volume and option activity are live-only context (spec/09b), grade U.

- **Upcoming catalysts** (§19.14, owner request 2026-12-01) are specified for phase 5. Open:
  where earnings dates come from (companies' own announcements until a paid calendar is
  approved, §0 decision 5); they also need the sector membership lists (§0 decision 3).

- **Review the trigger tags** in `config/episode_tags.yaml` / `reports/events_v1.md`. Points to
  check: most sources were read from search snippets, not opened; three URLs did not answer a
  script (ANU CAMA 1962, FRASER ERP 1991, NPR Penn Square); `oil` on 2015-16 is a price
  collapse, not a spike; `policy` on 1987 (Baker's dollar threat); `rate_shock` on the
  1981-11 leg is the backdrop, not an event; `spx-leg-1957-07-15` cites a MOAF Asian-flu page
  for Sputnik; the 1957 TIME rate source does not mention stocks; 2002 accounting scandals fit
  no tag. Tag scope choices are in `spec/decisions.md` 2026-11-27 (build).

- Whether to re-stamp NOAA rows stored before 2026-11-26 with the 14-day lag. Suggested: leave
  them (only `weather_mood`, grade U, weight 0, reads them).
- Whether to add `sd jobs test-email` (offered; not asked for yet).
- Whether a person closed the black console window that popped up at 18:30 (the likely cause of
  the killed runs; the other is unplugging, now allowed too). Nothing to do either way: the
  window no longer appears.
- Older open items (also in CLAUDE.md §0 status): basket power after Benjamini-Hochberg (the
  yield curve shows it: AUC 0.88, p 0.004, still rejected); 171 publication lags shorter than
  ALFRED delays to review; owner review of the baselines.

## Operations you must not break

- **CI is blocked by GitHub billing** (since 2026-12-08). Owner: merge on local runs meanwhile
  (CLAUDE.md §15.4): ruff, format check, mypy and full pytest on the head commit, stated in
  the PR. Remove this line when CI runs again.

- **Scheduled jobs** run from this checkout: Windows Task Scheduler at weekdays 18:30 and
  Saturdays 10:00 Eastern (`ops/run-job.sh`, `docs/operations.md`).
  - End every session on `main`, with a clean tree.
  - Don't hold the DuckDB store (long reports, `sd regime`, `sd scorecards`, `sd readouts`)
    around those times. A locked store makes the run red.
- **Email alerts:** the SMTP settings in `.env` are complete (Gmail, port 587, mode 600), but
  untested until a run is red. Never print or log their values.
- **Gate rule since 2026-11-27:** over 14 days, no red run, a green weekly run in each 7-day
  half, and green daily runs on 7 of 10 weekdays (`ingest.schedule.green_verdict`).
- A run cut off by sleep leaves no record. That counts as a missed day, not a red one.
- A run can die without a record for other reasons too. If `sd jobs status` shows no new day,
  check `Get-ScheduledTaskInfo -TaskPath "\SecondDerivative\"` (LastTaskResult) from
  `powershell.exe` and count lines per `run_id` in `data/logs/jobs-*.log`.

## Results that shape later work

- No score beats its baselines before 2000. All five scores are in percentile display.
- Only `mood_safe_haven` (Bottoming) and `coppock_curve` (Rebound) earned a grade; 86
  indicators were rejected (`reports/graveyard_v1.md`).
- The regime machine is computed and logged but hidden (owner, 2026-11-26).
- **Thresholds frozen:** `config/regime.yaml`, `config/hurdles.yaml`,
  `config/market_labels.yaml`, `config/sector_labels.yaml`, and the read-out fragile cut-off of 70. Changing any of them
  needs the owner.

## Working lessons (not recorded elsewhere)

- **Reports:** regenerate them from a clean tree after committing the code, so the hash in the
  report is not `-dirty`. Commit the report separately. Delete an untracked old copy of the
  report first: it makes the tree dirty too.
- **`sd readouts` decides its cache folder from the git hash after loading data** (a few
  minutes in). Creating any file in the checkout before then sends the cache to a temporary
  folder that is thrown away. Run it from a clean worktree of `main` with
  `DATA_DIR=/home/rodea/SecondDerivative/data` (its own `uv sync`) if you keep working.
- **CLI output:** `sd` prints its JSON log lines to the same stdout as the result. Filter them
  with `grep -v '^{'`, and in tests match on the summary line.
- **Market score cache:** keyed by commit over `analog.library.SCORE_CACHE_INPUTS`
  (`config/indicators`, `src/.../indicators`, ...). Any indicator YAML or transform change
  invalidates it: rebuild with `sd readouts` from a clean worktree before anything that
  reads it (`sd analog`, `sd sector-scores`). Keep sector code out of those paths.
- **Pipes hide exit codes:** `pytest ... | tail` reports tail's exit code; send the log to a
  file and check pytest's own code and summary line.
- **Date indexes:** the grid uses `datetime64[s]` and the Parquet caches return `[us]`.
  Normalise with `.as_unit("s")` before comparing.
- **Multi-line edits:** for multi-line replacements, use Python with an `assert old in s`
  check. `sed` misses them silently.
- **Bug-injection checks:** mutate a whole expression. A half-changed line can still filter
  correctly through pandas index alignment and survive for the wrong reason.
- **Test output:** the "nanobind ... reference counting" message at the end of `pytest` is a
  harmless exit warning, not a failure.
- **PRs:** wait for CI checks to appear before `gh pr checks --watch`, which exits early on a
  new PR. Merging a green PR is pre-authorised.
- **Stacked PRs:** never merge with `--delete-branch` while another PR uses that branch as
  its base: GitHub closes the dependent PR instead of retargeting it (#86, #88 on 2026-12-08).
  Retarget the next PR to `main` first, or merge the top of the stack once.
- **Pooled surrogate tests:** cost is dominated by `argsort` in IAAFT and scales with the
  rows of the calendar the pool spans; pass month-end rows only (`panel.pooled_m3`), not
  weekly rows with month-end masks (that was 5x slower).
- **Sector features:** `asof(..., proxy_lag_days=1)` read from a later date keeps the real
  (75-day) `available_at` and moves only `first_available_at`; date sector periods by
  `first_available_at`.
- **Session budget:** global rule 16 sets 500k tokens per session. Stop at a natural break,
  update this file, and start fresh.
