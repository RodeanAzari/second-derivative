"""Write observations and read them as of a date. `asof` is the only way engine code reads data.

Every value is stored with the time it became public (`available_at`). A revision is a new row
with a later `available_at`; nothing is updated in place (CLAUDE.md §2 rules 1-2, §5).
"""

from datetime import UTC, date, datetime

import duckdb
import numpy as np
import pandas as pd

from second_derivative.conventions.calendar import NEW_YORK, asof_cutoff
from second_derivative.errors import DataError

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


def asof(con: duckdb.DuckDBPyConnection, series_id: str, as_of: date) -> pd.DataFrame:
    """Return one series as it was known at 18:00 New York time on `as_of`.

    For each period, the value with the latest `available_at` at or before the cutoff. Indexed by
    `period_date` (ascending). Columns: `value` (float64), `available_at` (publication time of
    that value), `first_available_at` (first publication of that period), both New York time,
    and `vintage`. Periods not yet published at the cutoff are absent.
    """
    cutoff = _to_naive_utc(asof_cutoff(as_of))
    frame = con.execute(
        """
        SELECT period_date,
               arg_max(value, available_at)   AS value,
               max(available_at)              AS available_at,
               min(available_at)              AS first_available_at,
               arg_max(vintage, available_at) AS vintage
        FROM observations
        WHERE series_id = ? AND available_at <= ?
        GROUP BY period_date
        ORDER BY period_date
        """,
        [series_id, cutoff],
    ).df()
    return pd.DataFrame(
        {
            "value": frame["value"].astype("float64").to_numpy(),
            "available_at": _ny(frame["available_at"]),
            "first_available_at": _ny(frame["first_available_at"]),
            "vintage": pd.to_datetime(frame["vintage"]).astype("datetime64[us]").to_numpy(),
        },
        index=pd.DatetimeIndex(
            pd.to_datetime(frame["period_date"]).astype("datetime64[us]"), name="period_date"
        ),
    )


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


def _ny(naive_utc: pd.Series) -> pd.DatetimeIndex:
    stamps = pd.DatetimeIndex(pd.to_datetime(naive_utc).astype("datetime64[us]"))
    return stamps.tz_localize(UTC).tz_convert(NEW_YORK)
