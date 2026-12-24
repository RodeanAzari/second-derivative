"""Each sector indicator's weekly feature for one sector (spec/09b, §10c.2; phase 3b step 4).

The definition is the live path: `history_as_of(con, spec, d, sector)` on every grid date, NaN
where the sector's newest daily return is stale (§5). Building a sector's total-return index
costs 0.2 to 0.9 s per date, so for indicators that read only the `sector` provider (the
sector's index, the French market's, the relative valuation) the transform is computed once on
the data known on the last grid date and each period is read from the day it was public, as
`backtest.features` does for the market indicators; a sample of weeks is then recomputed
through the live path and any difference stops the run. Indicators that mix the sector provider
with another source (published with a different delay), or whose transform is not fixed per
period (the once path then fails its check), are replayed: inputs built once, the transform
reapplied on each date to the periods public by then;
indicators that do not read the sector provider are the market code path
(`features.weekly_feature`). Weeks from the first revised release of the French files on (the
first came in December 2026) are read through the live path itself.
"""

from datetime import date

import duckdb
import numpy as np
import pandas as pd

from second_derivative.backtest import features as ft
from second_derivative.conventions.calendar import asof_cutoff
from second_derivative.conventions.freshness import latest_value
from second_derivative.errors import DataError
from second_derivative.indicators.compute import history_as_of, input_refs, load_input
from second_derivative.indicators.registry import (
    apply_transform,
    input_series,
    series_key,
    store_series_id,
)
from second_derivative.indicators.schema import IndicatorSpec, SeriesRef
from second_derivative.sectors import inputs as si
from second_derivative.sectors.registry import FRENCH_49, SectorConfig
from second_derivative.store.asof import asof


def _frames(
    con: duckdb.DuckDBPyConnection, ref: SeriesRef, cfg: SectorConfig, last: date
) -> list[pd.DataFrame]:
    """Return the stored frames a `sector` input is built from, as `sectors.inputs` reads them
    (the price files with the proxy lag, BE/ME without it)."""
    if ref.series == "total_return":
        return [si.observed(con, f"{si.DAILY}:{i}", last) for i in cfg.industries]
    if ref.series == "market":
        return [si.observed(con, f"{si.FACTORS}:{c}", last) for c in ("Mkt-RF", "RF")]
    if ref.series == "relative_value":
        frames = [asof(con, f"{si.BE_ME}:{i}", last) for i in FRENCH_49]
        return [f for f in frames if len(f)]
    if ref.series in si.CROWDING:
        return si.crowding_frames(con, ref.series, last)
    raise DataError(f"{series_key(ref)}: unknown sector series")


def _availability(
    con: duckdb.DuckDBPyConnection, ref: SeriesRef, cfg: SectorConfig, last: date
) -> pd.Series:
    """Return, per period, when the sector input's value was public: when the last of its
    parts for that period was first published (New York time). The first publication, since
    the proxy lag moves only that time when the frames are read from a later date (the
    stored rows are revision-free, which the live-path check confirms)."""
    parts = [f["first_available_at"] for f in _frames(con, ref, cfg, last)]
    if not parts:
        raise DataError(f"{series_key(ref)}: nothing stored for {cfg.id}")
    return pd.concat(parts, axis=1).max(axis=1).sort_index()


def _fresh_live(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, cfg: SectorConfig, d: date
) -> bool:
    return latest_value(si.freshness_frame(con, cfg, d), d, spec.max_staleness_days) is not None


def _live_one(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, cfg: SectorConfig, d: date
) -> tuple[float, float]:
    """Return (value, pct) on one date through the live path, NaN if stale or not computable."""
    if not _fresh_live(con, spec, cfg, d):
        return float("nan"), float("nan")
    try:
        h = history_as_of(con, spec, d, cfg)
    except DataError:
        return float("nan"), float("nan")
    idx = pd.DatetimeIndex(h.index)
    pct = ft._pct_of_last(h) if ft._long_enough(idx, spec.min_history_months) else float("nan")
    return float(h.iloc[-1]), pct


def _once_path(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, cfg: SectorConfig, grid: list[date]
) -> tuple[np.ndarray, np.ndarray]:
    last = grid[-1]
    refs = input_refs(spec)
    data = {series_key(r): load_input(con, r, last, sector=cfg) for r in refs}
    full = apply_transform(spec.transform, input_series(spec, data), data).dropna()
    if full.empty:
        raise DataError(f"{spec.id} ({cfg.id}): no values as of {last}")
    avail = [_availability(con, r, cfg, last) for r in refs]
    first = si.freshness_frame(con, cfg, last)["first_available_at"]
    fresh = ft.fresh_from(first, grid, spec.max_staleness_days)
    return ft.read_weekly(spec, full, avail, grid, fresh)


def _replay_path(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, cfg: SectorConfig, grid: list[date]
) -> tuple[np.ndarray, np.ndarray]:
    """The live path without rebuilding the inputs: each input is built once from the data
    known on the last grid date, and on each grid date only its periods first published by
    that date's cutoff are kept before the transform is applied. For revision-free inputs this
    is what the live path sees (checked by `_verify`); unlike the once path it needs nothing
    of the transform (`bsadf` reads the month in progress, so its value for a period changes
    as the month goes on)."""
    last = grid[-1]
    inputs: list[tuple[str, pd.Series | pd.DataFrame, np.ndarray]] = []
    for r in input_refs(spec):
        key = series_key(r)
        data = load_input(con, r, last, sector=cfg)
        if r.provider == "sector":
            avail = _availability(con, r, cfg, last)
        else:
            sid = store_series_id(r)
            if sid is None:
                raise DataError(f"{key}: source not ingested")
            avail = asof(con, sid, last)["first_available_at"]
        known = avail.reindex(pd.DatetimeIndex(data.index))
        if known.isna().any():
            raise DataError(f"{key}: a period has no publication time")
        inputs.append((key, data, ft._utc(pd.DatetimeIndex(known)).as_unit("ns").asi8))
    first = si.freshness_frame(con, cfg, last)["first_available_at"]
    fresh = ft.fresh_from(first, grid, spec.max_staleness_days)
    value = np.full(len(grid), np.nan)
    pct = np.full(len(grid), np.nan)
    for i, d in enumerate(grid):
        if not fresh[i]:
            continue
        cut = pd.Timestamp(asof_cutoff(d)).tz_convert("UTC").as_unit("ns").value
        data_d = {key: data[known_ns <= cut] for key, data, known_ns in inputs}
        if len(data_d[inputs[0][0]]) == 0:
            continue
        try:
            h = apply_transform(spec.transform, input_series(spec, data_d), data_d).dropna()
        except DataError:
            continue
        if h.empty:
            continue
        value[i] = float(h.iloc[-1])
        if ft._long_enough(pd.DatetimeIndex(h.index), spec.min_history_months):
            pct[i] = ft._pct_of_last(h)
    return value, pct


def _verify(
    con: duckdb.DuckDBPyConnection,
    spec: IndicatorSpec,
    cfg: SectorConfig,
    grid: list[date],
    value: np.ndarray,
    pct: np.ndarray,
    weeks: int,
) -> None:
    """Recompute `weeks` evenly spaced dates with a value and as many over the whole grid
    through the live path; raise `DataError` on any difference."""
    have = np.flatnonzero(~np.isnan(value))
    if len(have) == 0:
        raise DataError(f"{spec.id} ({cfg.id}): no value on any grid date")
    picks = set(have[np.linspace(0, len(have) - 1, weeks).round().astype(int)].tolist())
    picks |= set(np.linspace(0, len(grid) - 1, weeks).round().astype(int).tolist())
    for i in sorted(picks):
        v, p = _live_one(con, spec, cfg, grid[i])
        if not (ft._same(v, value[i]) and ft._same(p, pct[i])):
            raise DataError(
                f"{spec.id} ({cfg.id}): computed once differs from the live path on {grid[i]}: "
                f"value {value[i]} vs {v}, pct {pct[i]} vs {p}"
            )


def sector_feature(
    con: duckdb.DuckDBPyConnection,
    spec: IndicatorSpec,
    cfg: SectorConfig,
    grid: list[date],
    verify_weeks: int = ft.VERIFY_WEEKS,
) -> ft.WeeklyFeature:
    """Return the indicator's weekly value and expanding percentile for sector `cfg` (module
    docstring)."""
    if not grid:
        raise DataError("empty grid")
    sector_refs = [r.provider == "sector" for r in input_refs(spec)]
    if not any(sector_refs):
        return ft.weekly_feature(con, spec, grid, verify_weeks)
    late = ft.late_revision_week(con, _all_ids(con, spec), grid)
    path: ft.Path = "live"
    value, pct = np.empty(0), np.empty(0)
    if late > 0:
        value, pct, path = _unrevised_weeks(con, spec, cfg, grid[:late], verify_weeks)
    if late < len(grid):
        tail = np.array([_live_one(con, spec, cfg, d) for d in grid[late:]])
        value, pct = np.r_[value, tail[:, 0]], np.r_[pct, tail[:, 1]]
    if np.isnan(value).all():
        raise DataError(f"{spec.id} ({cfg.id}): no value on any grid date")
    idx = pd.DatetimeIndex(grid)
    return ft.WeeklyFeature(
        pd.Series(value, index=idx, name=spec.id), pd.Series(pct, index=idx, name=spec.id), path
    )


def _all_ids(con: duckdb.DuckDBPyConnection, spec: IndicatorSpec) -> list[str]:
    """Return every stored series the indicator can read: all the French files for the `sector`
    provider (a revision in one it does not read only makes more weeks live)."""
    ids = [i for r in input_refs(spec) if r.provider != "sector" for i in ft._store_ids(con, r)]
    rows = con.execute(
        "SELECT DISTINCT series_id FROM observations WHERE starts_with(series_id, 'french:')"
    ).fetchall()
    return ids + sorted(r[0] for r in rows)


def _unrevised_weeks(
    con: duckdb.DuckDBPyConnection,
    spec: IndicatorSpec,
    cfg: SectorConfig,
    grid: list[date],
    verify_weeks: int,
) -> tuple[np.ndarray, np.ndarray, ft.Path]:
    """Return (value, pct, path) on `grid`, which ends before any late revision."""
    path: ft.Path = "replay"
    if all(r.provider == "sector" for r in input_refs(spec)):
        value, pct = _once_path(con, spec, cfg, grid)
        try:
            _verify(con, spec, cfg, grid, value, pct, verify_weeks)
            path = "once"
        except DataError:
            pass  # the transform is not fixed per period: replay it (verified below)
    if path == "replay":
        value, pct = _replay_path(con, spec, cfg, grid)
        _verify(con, spec, cfg, grid, value, pct, verify_weeks)
    return value, pct, path
