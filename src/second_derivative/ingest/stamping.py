"""Turn downloaded values into point-in-time observation rows (CLAUDE.md §2 rules 1-2, §5).

Two cases (spec/decisions.md 2026-11-15):

- **Snapshot sources** (no vintages: prices, Cboe, Shiller, EBP, French). A period's first
  publication is `period_date + lag_days` at 18:00 New York time. Periods not yet due at download
  time are skipped. A value that differs from the stored one is a revision, stamped with the
  download time.
- **ALFRED.** Each vintage is stamped with its `realtime_start`. A period's first value is history
  from before ALFRED coverage when it is in the series' first vintage, or when the period is
  dated before the first listed vintage date (`coverage_start`): ALFRED's early records of some
  series hold only part of the history and add the rest years later (CPI 1947-70 first appears
  in 1994), although it was published at the time. Its real first release is unknown, so it is
  stamped `min(period_date + lag, realtime_start)` and carries no vintage date. Not for model
  indices re-estimated over their history (`model_history`), whose late-added periods keep
  their vintage date (spec/decisions.md 2026-12-01).

Every publication time that is only a date is placed at 18:00 New York time, so it counts for
that date and not before (CLAUDE.md §5 "Clock and calendar").
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from second_derivative.conventions.calendar import NEW_YORK, asof_cutoff
from second_derivative.errors import DataError
from second_derivative.store.asof import INPUT_COLUMNS

# Downloaded values within this relative distance of the stored value are not a revision.
REVISION_RTOL = 1e-9


def published_at(day: date) -> datetime:
    """Return the publication time used for something published on `day` (18:00 New York)."""
    return asof_cutoff(day)


def _due_time(period: pd.Timestamp, lag_days: int) -> datetime:
    return published_at((period + timedelta(days=lag_days)).date())


def _empty() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="object") for name in INPUT_COLUMNS})


@dataclass(frozen=True)
class SnapshotResult:
    """Rows to write, and counts that the job logs."""

    rows: pd.DataFrame
    new_periods: int
    revised_periods: int
    not_due: int
    missing_from_source: int


def _check_values(values: pd.Series, series_id: str) -> pd.Series:
    if not isinstance(values.index, pd.DatetimeIndex):
        raise DataError(f"{series_id}: values must be indexed by period date")
    if values.index.has_duplicates:
        raise DataError(f"{series_id}: the source gives some periods twice")
    clean = values.astype("float64").dropna().sort_index()
    if not np.isfinite(clean.to_numpy()).all():
        raise DataError(f"{series_id}: the source gives infinite values")
    return clean


def snapshot_rows(
    series_id: str,
    source: str,
    values: pd.Series,
    lag_days: int,
    downloaded_at: datetime,
    stored: pd.DataFrame,
) -> SnapshotResult:
    """Return the rows a snapshot download adds to the store.

    `values` maps period date to value (NaN = missing, dropped). `stored` is what
    `store.asof.stored_rows` returns for the series.
    """
    if downloaded_at.tzinfo is None:
        raise DataError("downloaded_at must be timezone-aware")
    clean = _check_values(values, series_id)
    latest = stored.drop_duplicates("period_date", keep="last")
    stored_value = dict(zip(latest["period_date"], latest["value"].tolist(), strict=True))
    stored_time = dict(zip(latest["period_date"], latest["available_at"], strict=True))
    rows: list[dict[str, object]] = []
    new = revised = not_due = 0
    for raw_period, value in clean.items():
        period = pd.Timestamp(raw_period)  # type: ignore[arg-type]  # index is a DatetimeIndex
        due = _due_time(period, lag_days)
        if due > downloaded_at:
            not_due += 1
            continue
        if period not in stored_value:
            new += 1
            rows.append(_row(series_id, source, period, due, float(value), None))
            continue
        old = stored_value[period]
        if abs(value - old) <= REVISION_RTOL * max(1.0, abs(old)):
            continue
        if stored_time[period] >= downloaded_at:
            raise DataError(f"{series_id} {period:%Y-%m-%d}: download is older than stored row")
        revised += 1
        # New York time, like the new periods' stamps: one frame must not mix time zones
        at = downloaded_at.astimezone(NEW_YORK)
        rows.append(_row(series_id, source, period, at, float(value), at.date()))
    missing = len(set(stored_value) - set(clean.index))
    frame = pd.DataFrame(rows) if rows else _empty()
    return SnapshotResult(frame, new, revised, not_due, missing)


def _row(
    series_id: str,
    source: str,
    period: pd.Timestamp,
    available_at: datetime,
    value: float,
    vintage: date | None,
) -> dict[str, object]:
    return {
        "series_id": series_id,
        "period_date": period,
        "available_at": pd.Timestamp(available_at),
        "value": value,
        "vintage": pd.Timestamp(vintage) if vintage is not None else pd.NaT,
        "source": source,
    }


def alfred_rows(
    series_id: str,
    observations: pd.DataFrame,
    lag_days: int,
    source: str = "fred",
    coverage_start: date | None = None,
) -> pd.DataFrame:
    """Return store rows for an ALFRED download.

    `observations` has columns `date`, `realtime_start` (datetime64) and `value` (float64, NaN
    where ALFRED gives "."), one row per (period, real-time period) as ALFRED's output type 1
    returns them. `coverage_start`: the series' first listed vintage date; periods dated before
    it are history (module docstring). None for model indices (`model_history`).
    """
    if observations.empty:
        return _empty()
    first_vintage = observations["realtime_start"].min()
    ordered = observations.dropna(subset=["value"]).sort_values(["date", "realtime_start"])
    if ordered.duplicated(subset=["date", "realtime_start"]).any():
        raise DataError(f"{series_id}: ALFRED gives a (period, vintage) pair twice")
    rows: list[dict[str, object]] = []
    for raw_period, group in ordered.groupby("date", sort=True):
        period = pd.Timestamp(raw_period)  # type: ignore[arg-type]  # grouped by a date column
        previous: float | None = None
        for i, (realtime_start, value) in enumerate(
            zip(group["realtime_start"], group["value"], strict=True)
        ):
            if previous is not None and value == previous:
                continue  # same value again after a withdrawn ('.') vintage
            previous = float(value)
            vintage_time = published_at(realtime_start.date())
            history = realtime_start == first_vintage or (
                coverage_start is not None and period.date() < coverage_start
            )
            if i == 0 and history:
                available = min(_due_time(period, lag_days), vintage_time)
                rows.append(_row(series_id, source, period, available, previous, None))
            else:
                rows.append(
                    _row(series_id, source, period, vintage_time, previous, realtime_start.date())
                )
    return pd.DataFrame(rows) if rows else _empty()
