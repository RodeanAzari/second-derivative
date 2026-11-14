"""Clock and NYSE calendar: the as-of cutoff, trading days and the weekly grid (CLAUDE.md §5)."""

import functools
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

NEW_YORK = ZoneInfo("America/New_York")
ASOF_CUTOFF_TIME = time(18, 0)

# Fixed bounds so results never depend on today's date. NYSE holiday rules are known for
# future years, so the end can sit well ahead; move it before 2040.
CALENDAR_START = date(1885, 1, 1)
CALENDAR_END = date(2040, 12, 31)


@functools.cache
def _nyse() -> xcals.ExchangeCalendar:
    return xcals.get_calendar("XNYS", start=CALENDAR_START, end=CALENDAR_END)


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
    sessions = _nyse().sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return [ts.date() for ts in sessions]


def is_trading_day(day: date) -> bool:
    """Return True if the NYSE was (or will be) open on `day`."""
    _check_range(day, day)
    return bool(_nyse().is_session(pd.Timestamp(day)))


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
