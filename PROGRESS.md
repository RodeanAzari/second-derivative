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

1. **Phase 3b (sector scores), start with the plan, not code.** Read spec/09b (and §10 for
   the sector tests), then write a "Phase 3b work breakdown" table in CLAUDE.md §13 like the
   phase-3 one, before any code, and show it to the owner. Points to settle in it:
   - Pre-2000 history comes from the Ken French industry returns (already ingested); sector
     ETFs and constituents need the vendor decision (§0 decision 3) and are prototype-only.
   - The phase-3b gate: sector Correction Risk beats each sector's 200-day rule and base rate
     in most sectors, pre-2000 walk-forward on the industry history; failures are shown as
     "experimental" or hidden.
   - Expect weak results, as for the market scores (graveyard): plan the controls and the
     kill path up front.
   - The analog gate run (`sd phase3-gate`, about 9 minutes) caches its rows by commit; it
     does not need rerunning unless the analog code changes.
2. **On or after about 2026-12-10:** run `uv run sd phase2-gate`, check `uv run sd jobs status`,
   and show the owner the phase-2 gate report, the graveyard and the step-5 operations.

## Waiting on the owner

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
  `config/market_labels.yaml`, and the read-out fragile cut-off of 70. Changing any of them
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
