"""Each indicator's weekly feature for the training scorecards (spec/10 §10c.2): its value and
its expanding percentile against its own history, both as known on each grid date.

The live code path (`history_as_of` on every grid date, CLAUDE.md §2 rule 6) is the
definition. Recomputing a transform over decades of daily data for each of ~2,600 weeks is too
slow for panels and long daily series. So when no input has a revision in the store (one
stored value per period: prices, French industries, most daily FRED series) and all inputs
share one publication delay, the transform is computed once on the data known on the last grid
date and each period's value is read from the day it was public. Transforms use only
observations dated on or before each period (tested), so this gives the same numbers; every
run also recomputes a sample of weeks through the live path and stops on any difference.
Indicators with a revised input (ALFRED vintages), or inputs published with different delays,
always take the live path.
"""

from dataclasses import dataclass
from datetime import UTC, date
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from second_derivative.conventions.calendar import NEW_YORK, asof_cutoff
from second_derivative.conventions.freshness import latest_value
from second_derivative.errors import DataError
from second_derivative.indicators.compute import PANEL, history_as_of, input_refs, load_input
from second_derivative.indicators.registry import (
    apply_transform,
    input_series,
    series_key,
    store_series_id,
)
from second_derivative.indicators.schema import IndicatorSpec, SeriesRef
from second_derivative.store.asof import asof

VERIFY_WEEKS = 8
_RTOL = 1e-9


@dataclass(frozen=True)
class WeeklyFeature:
    """`value`: the transformed value known on each grid date. `pct`: where it sits (0-100)
    among every value of the indicator's history known that day (newest counts as half a tie,
    §6), NaN until the history spans `min_history_months`. Both NaN where nothing is known or
    the main source is stale (§5). `path` says how it was computed."""

    value: pd.Series
    pct: pd.Series
    path: Literal["live", "once"]


def _store_ids(con: duckdb.DuckDBPyConnection, ref: SeriesRef) -> list[str]:
    sid = store_series_id(ref)
    if sid is None:
        raise DataError(f"{series_key(ref)}: source not ingested")
    if not sid.endswith(PANEL):
        return [sid]
    prefix = sid[: -len(PANEL)] + ":"
    rows = con.execute(
        "SELECT DISTINCT series_id FROM observations WHERE starts_with(series_id, ?) ORDER BY 1",
        [prefix],
    ).fetchall()
    return [r[0] for r in rows]


def _counts_from(available_at: pd.Series) -> pd.Series:
    """Return the first as-of date each publication counts for (§5: after 18:00 New York time
    it counts for the next day)."""
    ny = pd.DatetimeIndex(available_at.to_numpy()).tz_convert(NEW_YORK)
    day = ny.normalize().tz_localize(None)
    late = (ny.hour * 3600 + ny.minute * 60 + ny.second) > 18 * 3600
    return pd.Series(day + pd.to_timedelta(late.astype(int), unit="D"), index=available_at.index)


def computable_once(con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, last: date) -> bool:
    """Return True if the indicator can be computed once and read week by week with the same
    result as the live path: every input series holds one value per period among the rows
    published by `last` (no revisions), and every value of every input became usable the same
    number of days after its period date (so on any date all inputs are cut at the same
    period, as the live path sees them)."""
    cutoff = asof_cutoff(last).astimezone(UTC).replace(tzinfo=None)  # the store is naive UTC
    lags: set[int] = set()
    for ref in input_refs(spec):
        for sid in _store_ids(con, ref):
            n, distinct = con.execute(
                "SELECT count(*), count(DISTINCT period_date) FROM observations "
                "WHERE series_id = ? AND available_at <= ?",
                [sid, cutoff],
            ).fetchone() or (0, 0)
            if n != distinct:
                return False
            frame = asof(con, sid, last)
            usable = _counts_from(frame["available_at"])
            lags |= set((usable - pd.DatetimeIndex(frame.index)).dt.days.unique().tolist())
            if len(lags) > 1:
                return False
    return True


def _pct_of_last(history: pd.Series) -> float:
    v = history.to_numpy(dtype="float64")
    last = v[-1]
    below = np.sum(v < last)
    equal = np.sum(v == last)
    return float(100.0 * (below + 0.5 * equal) / len(v))


def _long_enough(index: pd.DatetimeIndex, months: int) -> bool:
    return bool(index[-1] >= index[0] + pd.DateOffset(months=months))


def _live(con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, d: date) -> tuple[float, float]:
    """Return (value, pct) on one date through the live path (staleness checked by the
    caller)."""
    try:
        h = history_as_of(con, spec, d)
    except DataError:
        return float("nan"), float("nan")
    pct = (
        _pct_of_last(h)
        if _long_enough(pd.DatetimeIndex(h.index), spec.min_history_months)
        else float("nan")
    )
    return float(h.iloc[-1]), pct


def _main_fresh(con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, d: date) -> bool:
    main = SeriesRef(provider=spec.source.provider, series=spec.source.series)
    sid = store_series_id(main)
    if sid is None or sid.endswith(PANEL):
        raise DataError(f"{spec.id}: the live path needs a single stored main series")
    return latest_value(asof(con, sid, d), d, spec.max_staleness_days) is not None


def _live_path(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, grid: list[date]
) -> tuple[np.ndarray, np.ndarray]:
    value = np.full(len(grid), np.nan)
    pct = np.full(len(grid), np.nan)
    for i, d in enumerate(grid):
        if _main_fresh(con, spec, d):
            value[i], pct[i] = _live(con, spec, d)
    return value, pct


def _availability(con: duckdb.DuckDBPyConnection, ref: SeriesRef, last: date) -> pd.Series:
    """Return, per period, when its value was public (New York time; for a panel, when the
    last member's was), from data known on `last`."""
    parts = [asof(con, sid, last)["available_at"] for sid in _store_ids(con, ref)]
    if not parts:
        raise DataError(f"{series_key(ref)}: no series stored")
    return pd.concat(parts, axis=1).max(axis=1).sort_index()


def _once_path(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, grid: list[date]
) -> tuple[np.ndarray, np.ndarray]:
    last = grid[-1]
    refs = input_refs(spec)
    data = {series_key(r): load_input(con, r, last, required=i == 0) for i, r in enumerate(refs)}
    full = apply_transform(spec.transform, input_series(spec, data), data).dropna()
    if full.empty:
        raise DataError(f"{spec.id}: no values as of {last}")
    periods = pd.DatetimeIndex(full.index)
    # A period's value is known once its main value and, for each other input, that input's
    # newest period on or before it are public.
    avail = [_availability(con, r, last) for r in refs]
    known = avail[0].reindex(periods).to_numpy()
    for a in avail[1:]:
        pos = pd.DatetimeIndex(a.index).searchsorted(periods, side="right") - 1
        other = np.where(pos >= 0, a.to_numpy()[np.clip(pos, 0, None)], pd.NaT)
        known = np.maximum(known, other) if len(other) else known
    if pd.isna(known).any():
        raise DataError(f"{spec.id}: a period has no publication time")
    known_utc = pd.DatetimeIndex(known).tz_convert("UTC").as_unit("ns").asi8
    # Each grid date reads the latest period whose value is known by its cutoff.
    order = np.argsort(known_utc, kind="stable")
    latest_pos = np.maximum.accumulate(order)
    cutoffs = pd.DatetimeIndex([asof_cutoff(d) for d in grid]).tz_convert("UTC").as_unit("ns").asi8
    k = np.searchsorted(known_utc[order], cutoffs, side="right") - 1
    values = full.to_numpy(dtype="float64")
    pct_all = _expanding_pct(values)
    first = periods[0]
    value = np.full(len(grid), np.nan)
    pct = np.full(len(grid), np.nan)
    fresh = _fresh_once(con, spec, grid, last)
    for i in range(len(grid)):
        if k[i] < 0 or not fresh[i]:
            continue
        j = int(latest_pos[k[i]])
        value[i] = values[j]
        if periods[j] >= first + pd.DateOffset(months=spec.min_history_months):
            pct[i] = pct_all[j]
    return value, pct


def _expanding_pct(values: np.ndarray) -> np.ndarray:
    """Percentile of each value among all values up to it (newest counts as half a tie)."""
    import bisect

    out = np.empty(len(values))
    seen: list[float] = []
    for i, v in enumerate(values):
        bisect.insort(seen, v)
        below = bisect.bisect_left(seen, v)
        equal = bisect.bisect_right(seen, v) - below
        out[i] = 100.0 * (below + 0.5 * equal) / len(seen)
    return out


def _fresh_once(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, grid: list[date], last: date
) -> np.ndarray:
    """Return True on grid dates where the main source's newest period was first published
    within `max_staleness_days` (§5); for a panel, the newest period of any member."""
    main = SeriesRef(provider=spec.source.provider, series=spec.source.series)
    first = pd.concat(
        [asof(con, sid, last)["first_available_at"] for sid in _store_ids(con, main)], axis=1
    ).min(axis=1).sort_index()  # fmt: skip
    first_utc = pd.DatetimeIndex(first.to_numpy()).tz_convert("UTC").as_unit("ns").asi8
    order = np.argsort(first_utc, kind="stable")
    newest = np.maximum.accumulate(order)
    out = np.zeros(len(grid), dtype=bool)
    for i, d in enumerate(grid):
        cut = pd.Timestamp(asof_cutoff(d)).tz_convert("UTC").as_unit("ns").value
        k = int(np.searchsorted(first_utc[order], cut, side="right")) - 1
        if k < 0:
            continue
        published = pd.Timestamp(first.iloc[int(newest[k])]).tz_convert(NEW_YORK).date()
        out[i] = (d - published).days <= spec.max_staleness_days
    return out


def _same(a: float, b: float) -> bool:
    if np.isnan(a) or np.isnan(b):
        return bool(np.isnan(a) and np.isnan(b))
    return bool(np.isclose(a, b, rtol=_RTOL, atol=1e-12))


def _verify(
    con: duckdb.DuckDBPyConnection,
    spec: IndicatorSpec,
    grid: list[date],
    value: np.ndarray,
    pct: np.ndarray,
    weeks: int,
) -> None:
    """Recompute sampled grid dates through the live path and raise `DataError` on any
    difference: `weeks` evenly spaced dates among those with a value, and as many evenly spaced
    over the whole grid (which also checks missing values and staleness). Panels have no live
    staleness check, so for them only dates with a value are compared, on the value."""
    have = np.flatnonzero(~np.isnan(value))
    if len(have) == 0:
        raise DataError(f"{spec.id}: no value on any grid date")
    main = store_series_id(SeriesRef(provider=spec.source.provider, series=spec.source.series))
    panel = main is None or main.endswith(PANEL)
    picks = set(have[np.linspace(0, len(have) - 1, weeks).round().astype(int)].tolist())
    if not panel:
        picks |= set(np.linspace(0, len(grid) - 1, weeks).round().astype(int).tolist())
    for i in sorted(picks):
        fresh = True if panel else _main_fresh(con, spec, grid[i])
        v, p = _live(con, spec, grid[i]) if fresh else (float("nan"), float("nan"))
        if not (_same(v, value[i]) and _same(p, pct[i])):
            raise DataError(
                f"{spec.id}: computed once differs from the live path on {grid[i]}: "
                f"value {value[i]} vs {v}, pct {pct[i]} vs {p}"
            )


def weekly_feature(
    con: duckdb.DuckDBPyConnection,
    spec: IndicatorSpec,
    grid: list[date],
    verify_weeks: int = VERIFY_WEEKS,
) -> WeeklyFeature:
    """Return the indicator's weekly value and expanding percentile (module docstring)."""
    if not grid:
        raise DataError("empty grid")
    if computable_once(con, spec, grid[-1]):
        value, pct = _once_path(con, spec, grid)
        _verify(con, spec, grid, value, pct, verify_weeks)
        path: Literal["live", "once"] = "once"
    else:
        value, pct = _live_path(con, spec, grid)
        path = "live"
    if np.isnan(value).all():
        raise DataError(f"{spec.id}: no value on any grid date")
    idx = pd.DatetimeIndex(grid)
    return WeeklyFeature(
        pd.Series(value, index=idx, name=spec.id), pd.Series(pct, index=idx, name=spec.id), path
    )
