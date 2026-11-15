"""FRED / ALFRED: every vintage of a series (CLAUDE.md §2 rule 2, spec §11).

One request per page of ALFRED's real-time observations (`realtime_start`=1776-07-04 to
9999-12-31, output type 1): each row is a value and the real-time period in which it was current.
"""

import json

import pandas as pd
import requests

from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest.http import get_bytes
from second_derivative.ingest.raw import Download

OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
PAGE_LIMIT = 100_000
_MAX_PAGES = 50


def fetch(session: requests.Session, series: str, api_key: str) -> list[Download]:
    """Download all real-time observations of one FRED series, one `Download` per page."""
    if not api_key:
        raise ConfigError("FRED_API_KEY is not set (see .env.example)")
    pages: list[Download] = []
    offset = 0
    for page in range(_MAX_PAGES):
        params = {
            "series_id": series,
            "api_key": api_key,
            "file_type": "json",
            "realtime_start": "1776-07-04",
            "realtime_end": "9999-12-31",
            "limit": str(PAGE_LIMIT),
            "offset": str(offset),
        }
        content = get_bytes(session, OBSERVATIONS_URL, params)
        public_url = f"{OBSERVATIONS_URL}?series_id={series}&offset={offset}"
        pages.append(Download("fred", f"{series}_p{page}.json", public_url, content))
        payload = json.loads(content)
        count = int(payload["count"])
        offset += len(payload["observations"])
        if offset >= count or not payload["observations"]:
            return pages
    raise DataError(f"fred:{series}: more than {_MAX_PAGES} pages")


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
    frame = pd.DataFrame(rows)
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
