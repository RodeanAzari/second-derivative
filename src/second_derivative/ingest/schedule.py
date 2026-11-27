"""Scheduled ingestion jobs (spec/11 "Schedule"; CLAUDE.md §15d; phase 2 step 5).

Two jobs, launched by the owner's machine (Windows Task Scheduler starting WSL, `ops/`):
- **daily** (weekdays, 18:30 New York): every dataset whose source publishes daily;
- **weekly** (Saturdays, 10:00 New York): every dataset that is still updated.
Ended datasets (`releases: ended`) are never scheduled.

Each run downloads its datasets (`ingest.jobs.run`), then checks the health of every series that
is still updated (whichever job refreshes it), writes one row to `job_runs` and, if anything
failed or is stale, emails the owner. A run is **green** when no download failed and no series
is stale or empty. A publication lag shorter than the delays seen in ALFRED is a review item
(CLAUDE.md §0 status), counted in the run's summary but not a failure.

The data-health gate (CLAUDE.md §13 phase 2) is `green_verdict`: over 14 consecutive days,
no run is red, each week has a green weekly run, and at least 7 of the 10 weekdays have a green
daily run (owner, 2026-11-27: days the PC was off are neutral).
"""

import json
import smtplib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal

import duckdb
import pandas as pd
import structlog

from second_derivative.alerts import email
from second_derivative.conventions.calendar import NEW_YORK
from second_derivative.ingest.config import DatasetConfig
from second_derivative.ingest.health import check_series, series_ids
from second_derivative.ingest.jobs import DatasetResult

log = structlog.get_logger(__name__)

Job = Literal["daily", "weekly"]
JOBS: tuple[Job, ...] = ("daily", "weekly")
GATE_DAYS = 14
WEEKEND = 5  # Saturday (Monday = 0): weekdays are below it
MIN_DAILY_DAYS = 7  # weekdays of the 10 in a 14-day window that need a green daily run
MAX_LISTED = 40  # series ids listed in one email


def datasets_for(job: Job, datasets: Sequence[DatasetConfig]) -> list[DatasetConfig]:
    """Return the datasets a job downloads: daily = published daily; weekly = still updated."""
    if job == "daily":
        return [d for d in datasets if d.release == "daily"]
    return [d for d in datasets if d.release != "ended"]


@dataclass(frozen=True)
class Health:
    unhealthy: list[str]  # "series_id: problem" for stale or empty series
    lag_reviews: int  # series whose lag is shorter than ALFRED's first-release delays


def check_health(
    con: duckdb.DuckDBPyConnection, datasets: Sequence[DatasetConfig], checked_on: date
) -> Health:
    """Return the stale and empty series among the datasets still updated, as of `checked_on`
    (a New York date)."""
    bad: list[str] = []
    lag = 0
    for cfg in datasets:
        if cfg.release == "ended":
            continue
        for sid in series_ids(con, cfg):
            problems = check_series(con, sid, cfg, checked_on).problems
            lag += any(p.startswith("lag ") for p in problems)
            bad += [f"{sid}: {p}" for p in problems if not p.startswith("lag ")]
    return Health(bad, lag)


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    job: Job
    started_at: datetime  # UTC, timezone-aware
    finished_at: datetime
    code_hash: str
    datasets: int
    rows_written: int
    failed: list[str]
    stale: list[str]
    alert: str

    @property
    def status(self) -> Literal["green", "red"]:
        """Return green when nothing failed and nothing is stale."""
        return "red" if self.failed or self.stale else "green"


def make_record(
    run_id: str,
    job: Job,
    started_at: datetime,
    finished_at: datetime,
    code_hash: str,
    results: Sequence[DatasetResult],
    health: Health,
) -> RunRecord:
    """Return the run's record (alert not yet decided)."""
    return RunRecord(
        run_id, job, started_at, finished_at, code_hash, len(results),
        sum(r.rows_written for r in results),
        [f"{r.source}:{r.dataset}: {r.error}" for r in results if r.error],
        list(health.unhealthy), "none",
    )  # fmt: skip


def alert_text(rec: RunRecord, lag_reviews: int) -> tuple[str, str]:
    """Return the subject and plain-text body of a red run's email. Lists dataset errors (which
    never carry query parameters, `ingest.http`) and series ids; never values."""
    subject = f"{rec.job} ingest RED: {len(rec.failed)} failed, {len(rec.stale)} stale or empty"
    lines = [
        f"Job: {rec.job}, run {rec.run_id}",
        f"Started {rec.started_at.astimezone(NEW_YORK):%Y-%m-%d %H:%M %Z}, "
        f"finished {rec.finished_at.astimezone(NEW_YORK):%H:%M %Z}",
        f"Code: {rec.code_hash}",
        f"Datasets tried: {rec.datasets}; rows written: {rec.rows_written}",
        "",
    ]
    if rec.failed:
        lines += ["Downloads that failed:", *[f"  - {f}" for f in rec.failed], ""]
    if rec.stale:
        shown = rec.stale[:MAX_LISTED]
        lines += ["Series stale or empty:", *[f"  - {s}" for s in shown]]
        if len(rec.stale) > len(shown):
            lines.append(f"  ... and {len(rec.stale) - len(shown)} more")
        lines.append("")
    lines += [
        f"Publication lags to review (not failures): {lag_reviews}",
        "",
        "Status of the last 14 days: uv run sd jobs status",
    ]
    return subject, "\n".join(lines)


def notify(rec: RunRecord, lag_reviews: int, cfg: email.SmtpConfig | None) -> str:
    """Email the owner about a red run; return what happened ('none' for a green run)."""
    if rec.status == "green":
        return "none"
    if cfg is None:
        log.warning("alert_not_sent", reason="SMTP not configured", run_id=rec.run_id)
        return "not_configured"
    subject, body = alert_text(rec, lag_reviews)
    try:
        email.send(cfg, email.build_message(cfg, subject, body))
    except (smtplib.SMTPException, OSError) as exc:
        # The type only: server replies can echo addresses.
        log.error("alert_failed", error=type(exc).__name__, run_id=rec.run_id)
        return f"failed: {type(exc).__name__}"
    log.info("alert_sent", run_id=rec.run_id)
    return "sent"


def _utc_naive(t: datetime) -> datetime:
    if t.tzinfo is None:
        raise ValueError("run times must be timezone-aware")
    return t.astimezone(UTC).replace(tzinfo=None)


def write_record(con: duckdb.DuckDBPyConnection, rec: RunRecord) -> None:
    """Append the run's record to `job_runs` (timestamps stored as naive UTC)."""
    con.execute(
        "INSERT INTO job_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            rec.run_id, rec.job, _utc_naive(rec.started_at), _utc_naive(rec.finished_at),
            rec.code_hash, rec.datasets, rec.rows_written, json.dumps(rec.failed),
            json.dumps(rec.stale), rec.status, rec.alert,
        ],
    )  # fmt: skip


def read_runs(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return every run record, oldest first, with `day` = the New York date it started."""
    runs = con.execute("SELECT * FROM job_runs ORDER BY started_at").df()
    started = pd.to_datetime(runs["started_at"]).dt.tz_localize("UTC").dt.tz_convert(NEW_YORK)
    return runs.assign(day=started.dt.date)


@dataclass(frozen=True)
class Verdict:
    green: bool
    start: date
    end: date
    reasons: list[str]


def green_verdict(runs: pd.DataFrame, end: date, days: int = GATE_DAYS) -> Verdict:
    """Return whether the `days` days ending on `end` (New York dates) were green: no red run,
    a green weekly run on any day of each 7-day half, and a green daily run on at least
    `MIN_DAILY_DAYS` weekdays. A day the PC was off is neutral, not a failure: the next run
    catches up, and data that really fell behind make that run red (owner, 2026-11-27)."""
    start = end - timedelta(days=days - 1)
    inside = runs[(runs["day"] >= start) & (runs["day"] <= end)]
    green = inside[inside["status"] == "green"]
    reasons = [
        f"{r.day}: {r.job} run {r.run_id} was red" for r in inside.itertuples() if r.status == "red"
    ]
    for half in range(0, days, 7):
        lo, hi = start + timedelta(days=half), min(start + timedelta(days=half + 6), end)
        weekly = green[(green["job"] == "weekly") & (green["day"] >= lo) & (green["day"] <= hi)]
        if weekly.empty:
            reasons.append(f"{lo} to {hi}: no green weekly run")
    weekdays = [start + timedelta(days=i) for i in range(days)]
    weekdays = [d for d in weekdays if d.weekday() < WEEKEND]
    covered = set(green.loc[green["job"] == "daily", "day"]) & set(weekdays)
    if len(covered) < MIN_DAILY_DAYS:
        reasons.append(
            f"green daily runs on {len(covered)} of {len(weekdays)} weekdays; "
            f"{MIN_DAILY_DAYS} needed"
        )
    return Verdict(not reasons, start, end, reasons)
