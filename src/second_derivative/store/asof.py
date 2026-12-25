"""Write observations and read them as of a date. `asof` is the only way engine code reads data.

Every value is stored with the time it became public (`available_at`). A revision is a new row
with a later `available_at`; nothing is updated in place (CLAUDE.md §2 rules 1-2, §5).
"""

import functools
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, date, datetime

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from second_derivative.conventions.calendar import NEW_YORK, asof_cutoff
from second_derivative.errors import DataError
from second_derivative.ingest.config import lag_floors

INPUT_COLUMNS = ("series_id", "period_date", "available_at", "value", "vintage", "source")
_KEY = ["series_id", "period_date", "available_at"]
# Two stored values for the same key that differ by more than this are a conflict.
_VALUE_RTOL = 1e-12


def _to_naive_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise DataError("timestamps must be timezone-aware")
    return moment.astimezone(UTC).replace(tzinfo=None)


def _dates(column: pd.Series, name: str, *, allow_missing: bool) -> pd.Series:
    parsed = pd.to_datetime(column, errors="raise")
    if parsed.dt.tz is not None:
        raise DataError(f"{name} must be a date, not a timezone-aware timestamp")
    if not allow_missing and parsed.isna().any():
        raise DataError(f"{name} has missing values")
    present = parsed.dropna()
    if not (present == present.dt.normalize()).all():
        raise DataError(f"{name} must be whole dates with no time of day")
    return parsed.astype("datetime64[us]")


def _prepare(rows: pd.DataFrame) -> pd.DataFrame:
    missing = set(INPUT_COLUMNS) - set(rows.columns)
    extra = set(rows.columns) - set(INPUT_COLUMNS)
    if missing or extra:
        raise DataError(f"columns wrong: missing {sorted(missing)}, unexpected {sorted(extra)}")
    for name in ("series_id", "source"):
        text = rows[name]
        if not text.map(lambda v: isinstance(v, str) and v.strip() != "").all():
            raise DataError(f"{name} must be a non-empty string on every row")
    available = pd.to_datetime(rows["available_at"], errors="raise")
    if available.dt.tz is None:
        raise DataError("available_at must be timezone-aware")
    values = pd.to_numeric(rows["value"], errors="raise").astype("float64")
    if not np.isfinite(values.to_numpy()).all():
        raise DataError("value must be finite on every row (drop missing values before writing)")
    prepared = pd.DataFrame(
        {
            "series_id": rows["series_id"].astype(str),
            "period_date": _dates(rows["period_date"], "period_date", allow_missing=False),
            "available_at": available.dt.tz_convert(UTC).dt.tz_localize(None),
            "value": values,
            "vintage": _dates(rows["vintage"], "vintage", allow_missing=True),
            "source": rows["source"].astype(str),
        }
    )
    duplicated = prepared.duplicated(subset=_KEY, keep=False)
    if duplicated.any():
        raise DataError(f"{int(duplicated.sum())} rows share a (series, period, available_at) key")
    return prepared


def write_observations(
    con: duckdb.DuckDBPyConnection, rows: pd.DataFrame, ingested_at: datetime
) -> int:
    """Append observations; return how many were new.

    Idempotent: a row whose key is already stored with the same value, vintage and source is
    skipped. A key stored with a different value, vintage or source raises `DataError`: past
    publications are never rewritten. One exception, which changes nothing stored: an incoming
    row without a vintage whose key and value are stored with one is skipped. A rolling ALFRED
    window (FRED's 3 years of ICE spreads) makes its oldest period look like history from before
    ALFRED's coverage, while the store already knows its real vintage.
    """
    if rows.empty:
        return 0
    prepared = _prepare(rows)
    stamp = _to_naive_utc(ingested_at)
    _rows_read.clear()
    con.begin()
    try:
        con.register("incoming", prepared)
        conflicts = con.execute(
            """
            SELECT i.series_id, i.period_date, i.available_at
            FROM incoming i JOIN observations o USING (series_id, period_date, available_at)
            WHERE abs(i.value - o.value) > ? * greatest(1.0, abs(o.value))
               OR (i.vintage IS DISTINCT FROM o.vintage
                   AND NOT (i.vintage IS NULL AND o.vintage IS NOT NULL))
               OR i.source <> o.source
            LIMIT 5
            """,
            [_VALUE_RTOL],
        ).fetchall()
        if conflicts:
            raise DataError(f"rows would rewrite stored observations, e.g. {conflicts}")
        inserted = con.execute(
            """
            INSERT INTO observations
            SELECT i.series_id, i.period_date, i.available_at, i.value, i.vintage, i.source, ?
            FROM incoming i ANTI JOIN observations o USING (series_id, period_date, available_at)
            """,
            [stamp],
        ).fetchone()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.unregister("incoming")
    con.commit()
    return int(inserted[0]) if inserted else 0


# Every stored row of one series, in publication order within each period.
_ROWS_SQL = """
    SELECT period_date, value, available_at, vintage
    FROM observations
    WHERE series_id = ?
    ORDER BY period_date, available_at
"""
_Key = tuple[str, int | None, int | None]  # series, lag floor, proxy lag
_CACHED_ROWS = 2_000_000  # rows kept in memory per connection (at most about 200 MB)


@dataclass
class _Rows:
    """Every stored row of one series as arrays, ordered by period, then publication time. Times
    are naive UTC. `counts_from`: when each row counts (the lags of `asof` applied). `view`: the
    last frame `asof` returned and how many rows it counted; later dates only add rows, so the
    same count is the same frame."""

    period: NDArray[np.datetime64]
    value: NDArray[np.float64]
    available: NDArray[np.datetime64]
    vintage: NDArray[np.datetime64]
    counts_from: NDArray[np.datetime64]
    view: tuple[int, pd.DataFrame] | None = None


# A query scans the whole table (tens of ms), and the weekly loops read a series on thousands of
# dates, so each connection keeps the rows it has read. `write_observations`, the only writer,
# empties every connection's rows; no other process can write while a connection is open.
_rows_read: weakref.WeakKeyDictionary[duckdb.DuckDBPyConnection, OrderedDict[_Key, _Rows]] = (
    weakref.WeakKeyDictionary()
)


@functools.cache
def _configured_floors() -> dict[str, int]:
    return lag_floors()


def lag_floor_days(series_id: str) -> int | None:
    """Return the read-time lag floor of a series in days, None when its dataset has none.

    From `config/publication_lags.yaml` (`lag_floor`); a series `source:dataset:member` belongs
    to the dataset `source:dataset`.
    """
    parts = series_id.split(":")
    return _configured_floors().get(":".join(parts[:2])) if len(parts) >= 2 else None


def _new_york_18h(periods: NDArray[np.datetime64], days: int) -> NDArray[np.datetime64]:
    """Return 18:00 New York time `days` after each period date, in naive UTC."""
    local = pd.DatetimeIndex(periods) + pd.Timedelta(days=days, hours=18)
    utc = local.tz_localize(NEW_YORK).tz_convert(UTC).tz_localize(None)
    return utc.to_numpy(dtype="datetime64[us]")


def _stored(
    con: duckdb.DuckDBPyConnection, series_id: str, floor_days: int | None, proxy_days: int | None
) -> _Rows:
    held = _rows_read.setdefault(con, OrderedDict())
    key = (series_id, floor_days, proxy_days)
    if key in held:
        held.move_to_end(key)
        return held[key]
    frame = con.execute(_ROWS_SQL, [series_id]).df()
    period = frame["period_date"].to_numpy(dtype="datetime64[us]")
    available = frame["available_at"].to_numpy(dtype="datetime64[us]")
    vintage = pd.to_datetime(frame["vintage"]).to_numpy(dtype="datetime64[us]")
    counts_from = available
    if floor_days is not None:
        floor = _new_york_18h(period, floor_days)
        counts_from = np.where(np.isnat(vintage), np.maximum(floor, available), available)
    elif proxy_days is not None:
        first = np.r_[True, period[1:] != period[:-1]][: len(period)]
        proxy = _new_york_18h(period, proxy_days)
        counts_from = np.where(first, np.minimum(proxy, available), available)
    rows = _Rows(period, frame["value"].to_numpy(dtype="float64"), available, vintage, counts_from)
    held[key] = rows
    while len(held) > 1 and sum(len(r.period) for r in held.values()) > _CACHED_ROWS:
        held.popitem(last=False)
    return rows


def asof(
    con: duckdb.DuckDBPyConnection,
    series_id: str,
    as_of: date,
    proxy_lag_days: int | None = None,
) -> pd.DataFrame:
    """Return one series as it was known at 18:00 New York time on `as_of`.

    For each period, the value with the latest `available_at` at or before the cutoff. Indexed by
    `period_date` (ascending). Columns: `value` (float64), `available_at` (publication time of
    that value), `first_available_at` (first publication of that period), both New York time,
    and `vintage`. Periods not yet published at the cutoff are absent.

    `proxy_lag_days`: for a series used as a proxy for data that was public sooner than the
    proxy was published (the French industry returns standing in for sector prices, public at
    each close; spec/decisions.md 2026-12-01). Each period's first-published value then counts
    from 18:00 on period date + the lag (if that is earlier than its real publication), and its
    times are reported that way; later revisions still count only from their own publication.

    A series whose dataset has a lag floor (`lag_floor_days`) is read with it: a value dated by
    a lag rather than a real vintage counts from no earlier than period date + the floor, and
    `available_at` and `first_available_at` report the time it counts from.
    """
    if proxy_lag_days is not None and proxy_lag_days < 0:
        raise DataError("proxy_lag_days must be zero or more")
    cutoff = np.datetime64(_to_naive_utc(asof_cutoff(as_of)), "us")
    floor_days = lag_floor_days(series_id)
    if floor_days is not None and proxy_lag_days is not None:
        raise DataError(f"{series_id}: a lag floor and a proxy lag cannot be combined")
    rows = _stored(con, series_id, floor_days, proxy_lag_days)
    at = np.flatnonzero(rows.counts_from <= cutoff)
    # Not with a proxy lag: its reported times also depend on the date itself.
    if proxy_lag_days is None and rows.view is not None and rows.view[0] == len(at):
        return rows.view[1].copy(deep=False)  # copy-on-write: a caller's changes stay its own
    period, known = rows.period[at], rows.counts_from[at]
    new = np.r_[True, period[1:] != period[:-1]][: len(at)]
    starts = np.flatnonzero(new)
    last = np.r_[starts[1:], len(at)][: len(starts)] - 1
    first_known = np.minimum.reduceat(known, starts) if len(at) else known
    newest = known[last]
    if proxy_lag_days is not None:
        # The proxy time stands in only for a publication still to come.
        published = rows.available[at][last]
        newest = np.where(published <= cutoff, published, newest)
    vintage = rows.vintage[at]
    # The value is the latest stored row among those that count, so a floored row never overrides
    # a later revision.
    if floor_days is None:
        # A period's vintage is its newest known one: a row without one does not hide it.
        dated = np.maximum.accumulate(np.where(np.isnat(vintage), -1, np.arange(len(at))))
        found = dated[last] >= starts
        vintage = np.where(found, vintage[dated[last]], np.datetime64("NaT", "us"))
    else:
        vintage = vintage[last]
    frame = pd.DataFrame(
        {
            "value": rows.value[at][last],
            "available_at": _ny(newest),
            "first_available_at": _ny(first_known),
            "vintage": vintage,
        },
        index=pd.DatetimeIndex(period[last], name="period_date"),
    )
    rows.view = (len(at), frame)
    return frame.copy(deep=False)


def rows_known(con: duckdb.DuckDBPyConnection, series_id: str, as_of: date) -> int:
    """Return how many stored rows of the series `asof` counts on `as_of`. Later dates only add
    rows, so two dates with the same number see exactly the same data."""
    rows = _stored(con, series_id, lag_floor_days(series_id), None)
    cutoff = np.datetime64(_to_naive_utc(asof_cutoff(as_of)), "us")
    return int(np.count_nonzero(rows.counts_from <= cutoff))


def stored_rows(con: duckdb.DuckDBPyConnection, series_id: str) -> pd.DataFrame:
    """Return every stored row of one series, whatever its publication time.

    For ingestion (to detect revisions) and data-health checks only: engine code reads through
    `asof`. Columns: `period_date` (datetime64), `available_at` (New York time), `value`
    (float64), `vintage` (datetime64, NaT when the publication time comes from a lag). Ordered by
    period, then publication time.
    """
    frame = con.execute(
        """
        SELECT period_date, available_at, value, vintage
        FROM observations WHERE series_id = ?
        ORDER BY period_date, available_at
        """,
        [series_id],
    ).df()
    return pd.DataFrame(
        {
            "period_date": pd.to_datetime(frame["period_date"]).astype("datetime64[us]"),
            "available_at": _ny(frame["available_at"]),
            "value": frame["value"].astype("float64"),
            "vintage": pd.to_datetime(frame["vintage"]).astype("datetime64[us]"),
        }
    )


def _ny(naive_utc: pd.Series | NDArray[np.datetime64]) -> pd.DatetimeIndex:
    stamps = pd.DatetimeIndex(pd.to_datetime(naive_utc).astype("datetime64[us]"))
    return stamps.tz_localize(UTC).tz_convert(NEW_YORK)
