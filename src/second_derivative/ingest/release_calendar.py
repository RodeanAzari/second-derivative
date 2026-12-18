"""Scheduled-event calendar for the volatility outlook (phase 3d step 1; spec/20.9).

Owner's rule (2026-12-17, `spec/decisions.md`): CPI and Employment Situation release dates
from FRED's release calendar (BLS has announced its release dates in advance since 1961);
FOMC meetings only from 1994, when decisions became public, scheduled meetings only
(conference calls and unscheduled meetings excluded), each counted on its last day. Every
event of a year is treated as known from January 1 of that year, 00:00 New York time: a window
that crosses into a new year counts the next year's events only once that year starts, which
undercounts slightly and never looks ahead.

Stored as `events:cpi`, `events:payrolls` and `events:fomc`, one row per event day (value 1).
"""

import json
import re
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
import requests

from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest.http import get_bytes
from second_derivative.ingest.raw import Download, save_raw
from second_derivative.store.asof import write_observations

RELEASE_DATES_URL = "https://api.stlouisfed.org/fred/release/dates"
FRED_RELEASES = {"cpi": 10, "payrolls": 50}  # Consumer Price Index; Employment Situation
FOMC_HISTORICAL_URL = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{}.htm"
FOMC_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_FROM = 1994  # decisions announced from February 1994
SOURCE = "events"
NEW_YORK = ZoneInfo("America/New_York")
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"], start=1)}  # fmt: skip
_HEADING = re.compile(
    r"<h5[^>]*>\s*([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d{1,2})(?:-(?:([A-Z][a-z]+) )?(\d{1,2}))?"
    r"(?:\s+\(([a-z ]+)\))?(?:\s+(Meeting|Conference Call))?\s*-\s*(\d{4})\s*</h5>"
)
_ROW = re.compile(r'fomc-meeting__month[^>]*><strong>([A-Za-z/]+)</strong></div>\s*'
                  r'<div class="fomc-meeting__date[^>]*>([^<]+)</div>')  # fmt: skip
_YEAR = re.compile(r"(\d{4}) FOMC Meetings")


def fetch_fred_release_dates(session: requests.Session, release_id: int, api_key: str,
                             ) -> Download:  # fmt: skip
    """Download every date of a FRED release (JSON); the URL kept has no API key."""
    if not api_key:
        raise ConfigError("FRED_API_KEY is not set (see .env.example)")
    params = {"release_id": str(release_id), "api_key": api_key, "file_type": "json",
              "include_release_dates_with_no_data": "true", "limit": "10000",
              "sort_order": "asc"}  # fmt: skip
    content = get_bytes(session, RELEASE_DATES_URL, params)
    return Download("fred", f"release_{release_id}_dates.json",
                    f"{RELEASE_DATES_URL}?release_id={release_id}", content)  # fmt: skip


def parse_fred_release_dates(content: bytes) -> list[date]:
    """Return the release dates in FRED's JSON, ascending and unique."""
    try:
        rows = json.loads(content)["release_dates"]
        return sorted({date.fromisoformat(r["date"]) for r in rows})
    except (ValueError, KeyError, TypeError) as exc:
        raise DataError(f"FRED release dates: unexpected content ({exc})") from exc


def parse_fomc_historical(html: str, year: int) -> list[date]:
    """Return the last day of each scheduled meeting on a Fed historical-materials page:
    conference calls, unscheduled meetings and notation votes excluded; a scheduled meeting
    later cancelled stays (it was on the schedule)."""
    out = []
    for month, day, month2, day2, mark, kind, y in _HEADING.findall(html):
        # "(cancelled)" was on the published schedule; unscheduled and notation votes were not
        if kind != "Meeting" or int(y) != year or mark not in ("", "cancelled"):
            continue
        first, _, second = month.partition("/")  # "Jan/Feb 31-1" ends in February
        last = month2 or (second if second and day2 else first)
        out.append(date(year, MONTHS[_full(last)], int(day2 or day)))
    if not out:
        raise DataError(f"FOMC {year}: no meeting found on the historical page")
    return sorted(out)


def parse_fomc_calendar(html: str) -> list[date]:
    """Return the last day of each scheduled meeting on the Fed's current calendar page.
    A row marked unscheduled or a notation vote is excluded; "Apr/May 30-1" ends in May."""
    out = []
    bounds = [(m.start(), int(m.group(1))) for m in _YEAR.finditer(html)]
    if not bounds:
        raise DataError("FOMC calendar: no year found")
    for i, (start, year) in enumerate(bounds):
        end = bounds[i + 1][0] if i + 1 < len(bounds) else len(html)
        for month, days in _ROW.findall(html[start:end]):
            text = days.strip().lower()
            if "unscheduled" in text or "notation" in text:
                continue
            last_month = MONTHS[_full(month.split("/")[-1])]
            last_day = int(re.findall(r"\d{1,2}", text)[-1])
            out.append(date(year, last_month, last_day))
    return sorted(set(out))


def _full(abbrev: str) -> str:
    return next(m for m in MONTHS if m.startswith(abbrev.strip()[:3]))


def known_from(day: date) -> datetime:
    """When an event on `day` counts as known: January 1 of its year, 00:00 New York (UTC)."""
    return datetime(day.year, 1, 1, tzinfo=NEW_YORK).astimezone(UTC)


def rows(kind: str, days: Iterable[date]) -> pd.DataFrame:
    """Return store rows for events of `kind` (cpi, payrolls, fomc) on `days`."""
    days = sorted(set(days))
    return pd.DataFrame({
        "series_id": f"{SOURCE}:{kind}",
        "period_date": pd.to_datetime(days),
        "available_at": pd.to_datetime([known_from(d) for d in days], utc=True),
        "value": 1.0,
        "vintage": pd.NaT,
        "source": SOURCE,
    })  # fmt: skip


def ingest(con: duckdb.DuckDBPyConnection, data_dir: Path, session: requests.Session,
           now: datetime, fred_api_key: str) -> dict[str, int]:  # fmt: skip
    """Download the calendar, keep every raw file, store the events; return events per kind.
    FRED lists past release dates only: upcoming CPI and jobs-report dates are not stored
    (live readings need them; open item, spec/decisions.md 2026-12-17)."""
    counts: dict[str, int] = {}
    for kind, release_id in FRED_RELEASES.items():
        download = fetch_fred_release_dates(session, release_id, fred_api_key)
        save_raw(con, data_dir, download, now)
        days = parse_fred_release_dates(download.content)
        write_observations(con, rows(kind, days), now)
        counts[kind] = len(days)
    calendar = Download("fed", "fomccalendars.htm", FOMC_CALENDAR_URL,
                        get_bytes(session, FOMC_CALENDAR_URL))  # fmt: skip
    save_raw(con, data_dir, calendar, now)
    fomc = parse_fomc_calendar(calendar.content.decode("utf-8"))
    for year in range(FOMC_FROM, min(d.year for d in fomc)):
        url = FOMC_HISTORICAL_URL.format(year)
        page = Download("fed", f"fomchistorical{year}.htm", url, get_bytes(session, url))
        save_raw(con, data_dir, page, now)
        fomc += parse_fomc_historical(page.content.decode("utf-8"), year)
    write_observations(con, rows("fomc", fomc), now)
    counts["fomc"] = len(set(fomc))
    return counts
