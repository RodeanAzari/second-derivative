"""NYSE calendar, weekly grid and as-of cutoff, checked against known market history."""

from datetime import UTC, date, datetime, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.conventions.calendar import (
    CALENDAR_END,
    CALENDAR_START,
    asof_cutoff,
    is_trading_day,
    trading_days,
    weekly_grid,
)


@pytest.mark.parametrize(
    ("day", "open_"),
    [
        (date(1987, 10, 19), True),  # Black Monday: open
        (date(2001, 9, 11), False),  # closed after the attacks
        (date(2001, 9, 14), False),
        (date(2001, 9, 17), True),  # reopened
        (date(2012, 10, 29), False),  # Hurricane Sandy
        (date(2012, 10, 30), False),
        (date(2026, 4, 3), False),  # Good Friday
        (date(2026, 11, 26), False),  # Thanksgiving
        (date(2026, 11, 27), True),  # half day, still a session
        (date(2026, 11, 14), False),  # Saturday
    ],
)
def test_known_sessions(day: date, open_: bool) -> None:
    assert is_trading_day(day) is open_


@pytest.mark.parametrize(
    ("day", "open_"),
    [
        # Regular holidays before 1970, which exchange_calendars 4.13.3 drops on its own because
        # pandas' holiday calendars start at 1970-01-01. Each matches Yahoo's S&P 500 dates.
        (date(1929, 11, 28), False),  # Thanksgiving
        (date(1950, 2, 22), False),  # Washington's Birthday
        (date(1951, 10, 12), False),  # Columbus Day (observed until 1953)
        (date(1952, 2, 12), False),  # Lincoln's Birthday (observed until 1953)
        (date(1955, 11, 24), False),  # Thanksgiving
        (date(1960, 12, 26), False),  # Christmas on a Sunday, observed Monday
        (date(1964, 9, 7), False),  # Labor Day
        (date(1965, 1, 1), False),  # New Year's Day
        (date(1965, 7, 5), False),  # Independence Day on a Sunday, observed Monday
        (date(1968, 11, 5), False),  # Election Day
        (date(1969, 5, 30), False),  # Memorial Day
        (date(1965, 12, 24), False),  # Christmas Eve: an ad hoc closure that year
        (date(1965, 12, 23), True),  # an ordinary Thursday
        (date(1969, 11, 26), True),  # the day before Thanksgiving
    ],
)
def test_known_sessions_before_1970(day: date, open_: bool) -> None:
    assert is_trading_day(day) is open_
    assert (day in trading_days(day, day)) is open_


def test_every_year_has_its_weekday_holidays() -> None:
    # The NYSE closes on 7 or more weekdays every year in the calendar's range. A year with fewer
    # means holidays were dropped, as happened before 1970 with exchange_calendars alone.
    for year in range(CALENDAR_START.year + 1, CALENDAR_END.year + 1):
        sessions = set(trading_days(date(year, 1, 1), date(year, 12, 31)))
        weekdays = {
            date(year, 1, 1) + timedelta(days=i)
            for i in range(366)
            if (date(year, 1, 1) + timedelta(days=i)).year == year
            and (date(year, 1, 1) + timedelta(days=i)).weekday() < 5
        }
        assert len(weekdays - sessions) >= 7, year


def test_weekly_grid_skips_pre_1970_holiday() -> None:
    # Thanksgiving 1955 was Thursday 24 November; the Friday was a session.
    assert weekly_grid(date(1955, 11, 21), date(1955, 11, 27)) == [date(1955, 11, 25)]
    # Christmas 1959 was a Friday, so that week ends on Thursday.
    assert weekly_grid(date(1959, 12, 21), date(1959, 12, 27)) == [date(1959, 12, 24)]


def test_trading_days_inclusive_and_skip_closures() -> None:
    assert trading_days(date(2001, 9, 10), date(2001, 9, 17)) == [
        date(2001, 9, 10),
        date(2001, 9, 17),
    ]


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        # Good Friday week ends on Thursday.
        (date(2026, 3, 30), date(2026, 4, 5), [date(2026, 4, 2)]),
        # Week of 9/11: Monday was the only session.
        (date(2001, 9, 10), date(2001, 9, 16), [date(2001, 9, 10)]),
        # Start mid-week still yields that week's Friday.
        (date(2026, 11, 4), date(2026, 11, 8), [date(2026, 11, 6)]),
        # A week whose last session falls after `end` is not on the grid yet.
        (date(2026, 11, 2), date(2026, 11, 11), [date(2026, 11, 6)]),
        # ISO week across a year end: Mon 2024-12-30 .. Fri 2025-01-03 (Jan 1 closed).
        (date(2024, 12, 23), date(2025, 1, 5), [date(2024, 12, 27), date(2025, 1, 3)]),
        (date(2024, 12, 30), date(2024, 12, 31), []),
    ],
)
def test_weekly_grid_known_weeks(start: date, end: date, expected: list[date]) -> None:
    assert weekly_grid(start, end) == expected


def test_weekly_grid_full_year_keeps_iso_weeks_apart() -> None:
    # Keying weeks by calendar year instead of ISO year would merge 2024-12-30 into the first
    # week of January 2024 and drop a grid date.
    grid = weekly_grid(date(2024, 1, 1), date(2025, 1, 5))
    assert grid[0] == date(2024, 1, 5)
    assert grid[-1] == date(2025, 1, 3)
    assert len(grid) == 53


@settings(max_examples=60, deadline=None)
@given(
    start=st.dates(date(1950, 1, 1), date(2030, 1, 1)),
    span_days=st.integers(0, 120),
)
def test_weekly_grid_is_last_session_of_each_week(start: date, span_days: int) -> None:
    end = start + timedelta(days=span_days)
    grid = weekly_grid(start, end)
    assert grid == sorted(set(grid))
    for day in grid:
        assert start <= day <= end
        monday = day - timedelta(days=day.weekday())
        week = trading_days(monday, monday + timedelta(days=6))
        assert day == week[-1]
    # Every week with a session in range is on the grid, unless its last session is after `end`.
    for session in trading_days(start, end):
        monday = session - timedelta(days=session.weekday())
        last = trading_days(monday, monday + timedelta(days=6))[-1]
        assert (last in grid) is (last <= end)


@pytest.mark.parametrize(
    ("as_of", "utc"),
    [
        (date(2026, 7, 1), datetime(2026, 7, 1, 22, 0, tzinfo=UTC)),  # EDT
        (date(2026, 1, 15), datetime(2026, 1, 15, 23, 0, tzinfo=UTC)),  # EST
        (date(2026, 3, 8), datetime(2026, 3, 8, 22, 0, tzinfo=UTC)),  # DST starts that morning
        (date(2026, 11, 1), datetime(2026, 11, 1, 23, 0, tzinfo=UTC)),  # DST ends that morning
    ],
)
def test_asof_cutoff_is_6pm_new_york(as_of: date, utc: datetime) -> None:
    assert asof_cutoff(as_of) == utc


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (date(2020, 1, 2), date(2020, 1, 1)),
        (CALENDAR_START - timedelta(days=1), date(2020, 1, 1)),
        (date(2020, 1, 1), CALENDAR_END + timedelta(days=1)),
    ],
)
def test_bad_ranges_raise(start: date, end: date) -> None:
    with pytest.raises(ValueError, match=r"after|within"):
        trading_days(start, end)
    with pytest.raises(ValueError, match=r"after|within"):
        weekly_grid(start, end)
