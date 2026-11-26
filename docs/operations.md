# Operations: scheduled ingestion (phase 2 step 5)

The store lives on the owner's machine (CLAUDE.md §0 decision 8; owner, 2026-11-26). Two jobs
keep it current. Windows Task Scheduler starts each one inside WSL, so WSL does not need to be
open.

| Job | When (Eastern) | Downloads | Typical run |
|---|---|---|---|
| `daily` | Mon-Fri 18:30 | datasets whose source publishes daily (`releases`, `config/publication_lags.yaml`) | ~1.5 min |
| `weekly` | Sat 10:00 | every dataset still updated (not `releases: ended`) | ~8 min |

After downloading, each run checks the health of every series that is still updated, appends one
row to the `job_runs` table, and emails the owner if the run is **red**. A run is red if a
download failed or a series is stale or empty. Publication lags shorter than ALFRED's
first-release delays are counted as items to review, not as failures.

## Set up (once)

1. **Email.** In `.env`, fill in the five `SMTP_*` / `ALERT_EMAIL_*` lines (`.env.example`
   explains them). For Gmail, use an app password. TLS is required. Until all five are set, red
   runs are recorded with `alert = not_configured`. A half-filled set stops the job with an error.
2. **Schedule.** In Windows PowerShell:
   ```
   powershell.exe -ExecutionPolicy Bypass -File \\wsl$\Ubuntu\home\<you>\SecondDerivative\ops\windows\register-tasks.ps1 -Repo /home/<you>/SecondDerivative
   ```
   This registers `\SecondDerivative\ingest-daily` and `\SecondDerivative\ingest-weekly`.
   A run missed while the PC was off starts when it is next on. To remove a task:
   `Unregister-ScheduledTask -TaskPath "\SecondDerivative\" -TaskName ingest-daily`.
3. **Test.** `ops/run-job.sh daily`, then `uv run sd jobs status`.

## Day to day

- `uv run sd jobs status` lists recent runs and says whether the last 14 days were green. The
  phase-2 gate needs a green daily run on every weekday, a green weekly run on every Saturday,
  and no red run, 14 days in a row. A day the PC was off for counts as missed.
- Run logs are written to `data/logs/jobs-<job>.log` (JSON lines, no secrets or values). Delete
  lines older than 90 days (§15b).
- The store accepts only one writer. A job that finds it locked (for example while a report is
  running) is red and emails, and the next run catches up. Avoid long reports at 18:30 on
  weekdays and 10:00 on Saturdays.
- A series that stops updating for good gets `releases: ended` in `config/publication_lags.yaml`,
  with the evidence in its note. It is then no longer scheduled or checked.
