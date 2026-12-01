# Progress and handoff

Read this after CLAUDE.md at the start of every session. It holds only what the next session
needs: where the build is, what to do next, what waits on the owner, and lessons that are not
written anywhere else. Update it at the end of every session: replace stale lines, don't append
a diary. Decisions and their reasons belong in `spec/decisions.md`, not here.

_Last updated: 2026-12-01._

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
   `sectors.registry.load_thresholds`). **Step 2 started:** the owner chose a 1-day proxy lag
   for sector prices (`spec/decisions.md`); `asof(..., proxy_lag_days=1)` built (PR "asof proxy
   lag"). Step-2 design worked out, not yet built:
   - Schema (`indicators/schema.py`): a `sector` provider whose series are `total_return` (the
     sector's own index, built by `sectors/history.py` from French data read with the proxy
     lag) and `market` (French Mkt-RF + RF); `scope: sector_generic` YAMLs use empty `feeds`,
     `sector_feeds` with a sign for every non-experimental sector (checked against
     `config/sectors/` at load), and a `primary_target` score from `SectorScore`.
   - Indicators to pre-register (one YAML each, signs fixed before any test): vs 200-day
     average (`above_ma` 200) and days below it (`streak`); drawdown from the 52-week high;
     relative strength vs the market at 3/6/12 months (Relative Risk, momentum sign); a
     leadership break (6-month RS falling from its 1-year high, Correction Risk); net 2-year
     run-up vs the market and its acceleration (Greenwood-Shleifer-You; per-sector version of
     `industry_runup`); GSADF bubble flag (new custom transform: check sizes and runtime first);
     `vol_paradox` on the sector index (existing custom). The other §9b generic rows have no
     free pre-2000 history: listed "not tested".
   - Weekly values: `weekly_values` steps the as-of date and calls `asof` per week; for 13
     sectors x ~10 indicators x ~2,600 weeks, measure the time before running everything.
   Facts found while planning:
   - The store has the 49 French industries daily from 1926 and the monthly number of firms
     (`french:49_Industry_Portfolios:<Ind>`), but not average firm size, which multi-industry
     sectors need for value weights (same monthly zip, another table).
   - The registry's `history_start` column is empty for all 160 sector rows; step 3 fills it.
     Of those rows 121 are marked free, but several "free" ones need constituents (breadth,
     correlation) or start after 2000 (e.g. `DFII10` 2003, `DTWEXBGS` 2006).
2. **On or after about 2026-12-10:** run `uv run sd phase2-gate`, check `uv run sd jobs status`,
   and show the owner the phase-2 gate report, the graveyard and the step-5 operations.

## Waiting on the owner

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
- **Session budget:** global rule 16 sets 500k tokens per session. Stop at a natural break,
  update this file, and start fresh.
