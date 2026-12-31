# Operations: scheduled ingestion (phase 2 step 5)

The store lives on the owner's machine (CLAUDE.md §0 decision 8; owner, 2026-11-26). Two jobs
keep it current. Windows Task Scheduler starts each one inside WSL, so WSL does not need to be
open.

| Job | When (Eastern) | Downloads | Typical run |
|---|---|---|---|
| `daily` | Mon-Fri 18:30 | datasets whose source publishes daily (`releases`, `config/publication_lags.yaml`), then the volatility reading and the web app's files | ~1.5 min (+ ~3 s; ~3 min after a code change), then ~1 min |
| `weekly` | Sat 10:00 | every dataset still updated (not `releases: ended`) | ~8 min |

After downloading, each run checks the health of every series that is still updated, appends one
row to the `job_runs` table, and emails the owner if the run is **red**. A run is red if a
download failed or a series is stale or empty. Publication lags shorter than ALFRED's
first-release delays are counted as items to review, not as failures.

## Volatility reading (after the daily job)

`ops/run-job.sh daily` runs `sd vol-daily` once the ingestion has finished (phase 3d step 6b).
It takes the day's volatility outlook and level-calculator surfaces from the frozen fit, saves the
surfaces to `data/derived/vol/surfaces/<date>.npz` and appends the reading once to the live log
`data/live/live_log.jsonl` (hash-chained; a date already logged is never recomputed, and its
surface file must still match the logged SHA-256). Its log is `data/logs/vol-daily.log`. It
refuses to run if the day's S&P 500 close is not in the store yet. A failure never changes the
ingestion run's record: it emails (when the SMTP settings are filled in) and makes the script
exit non-zero. The first run after a code change rebuilds the walk-forward cache
(`data/derived/vol/<commit>/`; 2 min 39 s measured); later runs take about 3 seconds. Keep `data/live/`:
it is the real-time record (CLAUDE.md §2 rule 7) and cannot be rebuilt.

## Web app files (after both jobs)

Both jobs end with `sd ui-data`, which brings the local web app's files up to date
(`data/derived/web/<commit>/`; log `data/logs/ui-data.log`). It copies the store first, so it holds
it only for seconds, and computes new weeks and those of the last 28 days again: most sources
arrive on Saturday, after Friday's week was first computed. It takes about a minute (57 s measured).
After a change to an indicator, or to the
score, store or convention code, it starts again from 1950 (18 minutes measured), which needs a clean
checkout. A failure makes the script exit non-zero and leaves the earlier files in place; the app's
header shows the week and the build time. Then come the model portfolios: today's outlook is
appended once per trading day to `data/live/live_log.jsonl` (kind `portfolio`), after 18:00 New York
time and only when that day's close is in the store, and `reports/phase3c_gate.csv` must exist. With
`--as-of` nothing is logged. Next, it copies the grades of `reports/scorecards_v2.csv` into the evidence
pages and says whether the test has changed since they were made. `uv run sd serve` shows the app at http://127.0.0.1:8800,
on this machine only.
By hand on the week's last trading day, before its close is stored, it stops ("grid weeks without an
S&P 500 close"): give it the last stored day, `sd ui-data --as-of YYYY-MM-DD`.

Last of all it writes the sector order (`sectors.json`), so a fault there leaves everything else up to
date. With `--as-of` it is not touched.

## Set up (once)

1. **Email.** In `.env`, fill in the five `SMTP_*` / `ALERT_EMAIL_*` lines (`.env.example`
   explains them). For Gmail, use an app password. TLS is required. Until all five are set, red
   runs are recorded with `alert = not_configured`. A half-filled set stops the job with an error.
2. **Schedule.** In Windows PowerShell:
   ```
   powershell.exe -ExecutionPolicy Bypass -File \\wsl$\Ubuntu\home\<you>\SecondDerivative\ops\windows\register-tasks.ps1 -Repo /home/<you>/SecondDerivative
   ```
   This registers `\SecondDerivative\ingest-daily` and `\SecondDerivative\ingest-weekly`.
   They run in a hidden console (`conhost.exe --headless`), also on battery. Tasks registered
   before 2026-11-30 ran `wsl.exe` in a visible window and were cut off mid-run (result
   `0xC000013A`, no run record): register them again with the command above.
   A run missed while the PC was off starts when it is next on. To remove a task:
   `Unregister-ScheduledTask -TaskPath "\SecondDerivative\" -TaskName ingest-daily`.
3. **Test.** `ops/run-job.sh daily`, then `uv run sd jobs status`.

## Day to day

- `uv run sd jobs status` lists recent runs and says whether the last 14 days were green. The
  phase-2 gate needs, over 14 days in a row: no red run, a green weekly run in each of the two
  weeks (on any day), and green daily runs on at least 7 of the 10 weekdays. A day the PC was
  off is neutral: the run starts when the PC is next on, and data that fell behind make that
  run red. Once the PC wakes, let it stay awake until the run ends (about 2 minutes, 10 on
  Saturdays); a run cut off by sleep leaves no record.
- Run logs are written to `data/logs/jobs-<job>.log` (JSON lines, no secrets or values). Delete
  lines older than 90 days (§15b).
- The store accepts only one writer. A job that finds it locked (for example while a report is
  running) is red and emails, and the next run catches up. Avoid long reports at 18:30 on
  weekdays and 10:00 on Saturdays.
- A series that stops updating for good gets `releases: ended` in `config/publication_lags.yaml`,
  with the evidence in its note. It is then no longer scheduled or checked.
