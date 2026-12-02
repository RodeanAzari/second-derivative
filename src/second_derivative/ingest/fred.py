"""FRED / ALFRED: every vintage of a series (CLAUDE.md §2 rule 2, spec §11).

ALFRED's real-time observations (output type 1): each row is a value and the real-time period in
which it was current. ALFRED refuses a request spanning more than 2,000 vintage dates, and counts
the dates at a window's edges inconsistently (a window holding 2,000 listed vintages was refused as
2,001), so the real-time period (1776-07-04 to 9999-12-31) is split into windows of at most 1,000
vintages, each read page by page. A window clips the real-time period of rows that span its
edges, so `parse` merges consecutive rows of one period that carry the same value.
"""

import json

import pandas as pd
import requests

from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest.http import get_bytes
from second_derivative.ingest.raw import Download

OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
VINTAGE_DATES_URL = "https://api.stlouisfed.org/fred/series/vintagedates"
PAGE_LIMIT = 100_000
VINTAGE_LIMIT = 10_000
MAX_VINTAGES_PER_REQUEST = 1_000  # half of ALFRED's limit; see the module docstring
REALTIME_FIRST = "1776-07-04"
REALTIME_LAST = "9999-12-31"
_MAX_PAGES = 50


def vintage_windows(vintages: list[str]) -> list[tuple[str, str]]:
    """Return (realtime_start, realtime_end) windows covering all time, each holding at most
    `MAX_VINTAGES_PER_REQUEST` of the given ascending vintage dates (YYYY-MM-DD)."""
    starts = [vintages[i] for i in range(0, len(vintages), MAX_VINTAGES_PER_REQUEST)]
    if not starts:
        return [(REALTIME_FIRST, REALTIME_LAST)]
    starts[0] = REALTIME_FIRST
    ends = [(pd.Timestamp(nxt) - pd.Timedelta(days=1)).strftime("%Y-%m-%d") for nxt in starts[1:]]
    return list(zip(starts, [*ends, REALTIME_LAST], strict=True))


def vintage_dates(session: requests.Session, series: str, api_key: str) -> list[str]:
    """Return the series' ALFRED vintage dates (YYYY-MM-DD, ascending)."""
    if not api_key:
        raise ConfigError("FRED_API_KEY is not set (see .env.example)")
    dates: list[str] = []
    for _ in range(_MAX_PAGES):
        params = {
            "series_id": series,
            "api_key": api_key,
            "file_type": "json",
            "limit": str(VINTAGE_LIMIT),
            "offset": str(len(dates)),
        }
        payload = json.loads(get_bytes(session, VINTAGE_DATES_URL, params))
        batch = payload["vintage_dates"]
        dates.extend(batch)
        if len(dates) >= int(payload["count"]) or not batch:
            return dates
    raise DataError(f"fred:{series}: more than {_MAX_PAGES} pages of vintage dates")


def fetch(
    session: requests.Session, series: str, api_key: str, vintages: list[str] | None = None
) -> list[Download]:
    """Download all real-time observations of one FRED series, one `Download` per page
    (`vintages`: its vintage dates, fetched here when not given)."""
    if not api_key:
        raise ConfigError("FRED_API_KEY is not set (see .env.example)")
    pages: list[Download] = []
    if vintages is None:
        vintages = vintage_dates(session, series, api_key)
    windows = vintage_windows(vintages)
    for w, (start, end) in enumerate(windows):
        offset = 0
        for page in range(_MAX_PAGES):
            params = {
                "series_id": series,
                "api_key": api_key,
                "file_type": "json",
                "realtime_start": start,
                "realtime_end": end,
                "limit": str(PAGE_LIMIT),
                "offset": str(offset),
            }
            content = get_bytes(session, OBSERVATIONS_URL, params)
            public_url = (
                f"{OBSERVATIONS_URL}?series_id={series}&realtime_start={start}"
                f"&realtime_end={end}&offset={offset}"
            )
            name = f"{series}_p{page}.json" if len(windows) == 1 else f"{series}_w{w}_p{page}.json"
            pages.append(Download("fred", name, public_url, content))
            payload = json.loads(content)
            offset += len(payload["observations"])
            if offset >= int(payload["count"]) or not payload["observations"]:
                break
        else:
            raise DataError(f"fred:{series}: more than {_MAX_PAGES} pages")
    return pages


def parse(pages: list[bytes]) -> pd.DataFrame:
    """Return columns `date`, `realtime_start` (datetime64) and `value` (float64, NaN for ".")."""
    rows: list[dict[str, str]] = []
    for content in pages:
        payload = json.loads(content)
        if "error_message" in payload:
            raise DataError(f"FRED error: {payload['error_message']}")
        rows.extend(payload["observations"])
    if not rows:
        raise DataError("FRED returned no observations")
    frame = pd.DataFrame(rows).sort_values(["date", "realtime_start"], kind="stable")
    # A row cut in two by a window edge comes back as two rows of one period with the same
    # value; keep the first. (Within one request, output type 1 never repeats a value.)
    same_period = frame["date"].eq(frame["date"].shift())
    frame = frame[~(same_period & frame["value"].eq(frame["value"].shift()))].reset_index(drop=True)
    values = frame["value"].where(frame["value"] != ".")
    return pd.DataFrame(
        {
            "date": pd.to_datetime(frame["date"], format="%Y-%m-%d").astype("datetime64[us]"),
            "realtime_start": pd.to_datetime(frame["realtime_start"], format="%Y-%m-%d").astype(
                "datetime64[us]"
            ),
            "value": pd.to_numeric(values, errors="raise").astype("float64"),
        }
    )
