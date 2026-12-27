"""Clock and NYSE calendar: the as-of cutoff, trading days and the weekly grid (CLAUDE.md §5)."""

import functools
from datetime import date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd

NEW_YORK = ZoneInfo("America/New_York")
ASOF_CUTOFF_TIME = time(18, 0)

# Fixed bounds so results never depend on today's date. NYSE holiday rules are known for
# future years, so the end can sit well ahead; move it before 2040.
CALENDAR_START = date(1885, 1, 1)
CALENDAR_END = date(2040, 12, 31)


@functools.cache
def _sessions() -> pd.DatetimeIndex:
    nyse = xcals.get_calendar("XNYS", start=CALENDAR_START, end=CALENDAR_END)
    # exchange_calendars (4.13.3) builds its sessions from a pandas HolidayCalendar without a
    # start date, and pandas' AbstractHolidayCalendar defaults to 1970-01-01, so every regular
    # holiday before 1970 is dropped. Its holiday rules are right; apply them over the full range.
    regular = nyse.regular_holidays
    if regular is None:
        raise RuntimeError("XNYS calendar has no regular holidays")
    holidays = regular.holidays(pd.Timestamp(CALENDAR_START), pd.Timestamp(CALENDAR_END))
    sessions: pd.DatetimeIndex = nyse.sessions.difference(holidays)
    return sessions


def asof_cutoff(as_of: date) -> datetime:
    """Return the latest publication time that counts for `as_of`: 18:00 New York time that day.

    A value published after 18:00 ET counts for the next day.
    """
    return datetime.combine(as_of, ASOF_CUTOFF_TIME, tzinfo=NEW_YORK)


def _check_range(start: date, end: date) -> None:
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    if start < CALENDAR_START or end > CALENDAR_END:
        raise ValueError(f"dates must lie within {CALENDAR_START}..{CALENDAR_END}")


def trading_days(start: date, end: date) -> list[date]:
    """Return NYSE trading days from `start` to `end`, both inclusive.

    Note: the NYSE traded on some Saturdays before 1952; the calendar used here does not.
    """
    _check_range(start, end)
    sessions = _sessions()
    lo = sessions.searchsorted(pd.Timestamp(start), side="left")
    hi = sessions.searchsorted(pd.Timestamp(end), side="right")
    return [ts.date() for ts in sessions[lo:hi]]


def is_trading_day(day: date) -> bool:
    """Return True if the NYSE was (or will be) open on `day`."""
    _check_range(day, day)
    return pd.Timestamp(day) in _sessions()


def weekly_grid(start: date, end: date) -> list[date]:
    """Return the last NYSE trading day of each Monday-to-Sunday week, within `start`..`end`.

    A week whose last trading day falls after `end` is left out: its grid date is not known yet.
    """
    _check_range(start, end)
    week_end = end + timedelta(days=6 - end.weekday())
    days = trading_days(start, min(week_end, CALENDAR_END))
    last_by_week: dict[tuple[int, int], date] = {}
    for day in days:
        iso = day.isocalendar()
        last_by_week[(iso.year, iso.week)] = day
    return [day for day in last_by_week.values() if day <= end]


@functools.lru_cache(maxsize=32)
def _shifts(stamps: bytes, dtype: str) -> dict[tuple[int, str], np.ndarray]:
    """Return the memo of `count_to` for the dates with these time stamps (empty at first)."""
    return {}


def count_to(
    dates: pd.DatetimeIndex, months: int, side: Literal["left", "right"] = "right"
) -> np.ndarray:
    """Return, for each of the sorted `dates`, how many of them are on or before it plus `months`
    calendar months (negative = back; month ends clip), or with side "left" strictly before.

    Remembered per set of dates: simulated markets ask the same of the same days on every path."""
    memo = _shifts(dates.asi8.tobytes(), str(dates.dtype))
    if (months, side) not in memo:
        at = dates.searchsorted(dates + pd.DateOffset(months=months), side=side)
        memo[months, side] = np.asarray(at, dtype="int32")
    return memo[months, side].astype("int64")  # a copy, so no caller can change the memo
