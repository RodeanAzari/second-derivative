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
always take the live path. Where the first revision came after 2000 (a new release of a file
that never changed before), only the weeks from that release on do.
"""

import bisect
from collections.abc import Mapping, Sequence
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
    Data,
    apply_transform,
    input_series,
    series_key,
    store_series_id,
)
from second_derivative.indicators.schema import IndicatorSpec, SeriesRef, splice_ref
from second_derivative.store.asof import asof, rows_known

VERIFY_WEEKS = 8
_RTOL = 1e-9
# A series first revised before this is read live on every week; a panel is then refused (three
# are, `docs/phases/04-freeze-and-holdout.md` open questions).
LATE_REVISIONS_FROM = date(2000, 1, 1)
MAX_TIED_SHARE = 0.30  # one value in more of the weeks than this needs a declared resting value
TIED_BEFORE = date(2000, 1, 1)  # counted on the weeks before this

Path = Literal["live", "once", "replay"]


@dataclass(frozen=True)
class WeeklyFeature:
    """`value`: the transformed value known on each grid date. `pct`: where it sits (0-100)
    among every value of the indicator's history known that day (newest counts as half a tie,
    §6), NaN until the history spans `min_history_months`. Both NaN where nothing is known or
    the main source is stale (§5). `path` says how it was computed (weeks from a revision after
    2000 on are always live)."""

    value: pd.Series
    pct: pd.Series
    path: Path
    resting_value: float | None = None

    @property
    def tested(self) -> pd.Series:
        """The feature the significance tests rank: `pct`, or `resting_rank` for an indicator
        with a resting value. DataError if one value fills more than `MAX_TIED_SHARE` of the
        weeks before 2000 and no resting value is declared. Later weeks do not count, so that
        opening the holdout cannot refuse a test that training accepted (owner, spec/decisions.md
        2026-12-28). An indicator with no percentile before 2000 had no training test: all its
        weeks count, since the few before 2000 may well hold a single value."""
        if self.resting_value is not None:
            return resting_rank(self.value, self.resting_value).where(self.pct.notna())
        known = self.value.dropna()
        early = self.pct.index < pd.Timestamp(TIED_BEFORE)
        if self.pct[early].notna().any():
            known = known[known.index < pd.Timestamp(TIED_BEFORE)]
        if len(known) and known.value_counts(normalize=True).iloc[0] > MAX_TIED_SHARE:
            raise DataError(
                f"{self.value.name}: one value fills more than {MAX_TIED_SHARE:.0%} of the weeks; "
                "its percentile would drift, so its YAML must declare resting_value"
            )
        return self.pct


def resting_rank(value: pd.Series, resting: float) -> pd.Series:
    """Return a 0-100 rank that does not move while the indicator rests: 50 at `resting`; above
    it, 50 plus half the percentile among the values above it so far; below it, half the
    percentile among the values below it so far (newest counts as half a tie, as `pct`).

    An expanding percentile gives "off" a value that creeps with the past share of "on" weeks,
    and an AUC rewards the creep (research/researchimprovements.md §1.8)."""
    v = value.to_numpy(dtype="float64")
    out = np.where(np.isnan(v), np.nan, 50.0)
    for side, base in ((v > resting, 50.0), (v < resting, 0.0)):
        out[side] = base + _expanding_pct(v[side]) / 2.0
    return pd.Series(out, index=value.index, name=value.name)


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


def _utc(values: object) -> pd.DatetimeIndex:
    """Return times as a UTC index. A numpy array taken from a time-zone-aware column holds
    UTC times without a zone (pandas drops it); an aware index is converted."""
    idx = pd.DatetimeIndex(values)  # type: ignore[arg-type]  # arrays, series or lists of times
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")


def _counts_from(available_at: pd.Series) -> pd.Series:
    """Return the first as-of date each publication counts for (§5: after 18:00 New York time
    it counts for the next day)."""
    ny = _utc(available_at.array).tz_convert(NEW_YORK)
    day = ny.normalize().tz_localize(None)
    late = (ny.hour * 3600 + ny.minute * 60 + ny.second) > 18 * 3600
    return pd.Series(day + pd.to_timedelta(late.astype(int), unit="D"), index=available_at.index)


def revision_free(con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, last: date) -> bool:
    """Return True if every input series holds exactly one value per period among the rows
    published by `last`, so each period has the same value in every as-of view."""
    cutoff = asof_cutoff(last).astimezone(UTC).replace(tzinfo=None)  # the store is naive UTC
    ids = [sid for ref in input_refs(spec) for sid in _store_ids(con, ref)]
    revised = con.execute(
        "SELECT 1 FROM observations WHERE series_id IN (SELECT unnest(?)) AND available_at <= ? "
        "GROUP BY series_id, period_date HAVING count(*) > 1 LIMIT 1",
        [ids, cutoff],
    ).fetchone()
    return revised is None


def late_revision_week(
    con: duckdb.DuckDBPyConnection, series_ids: Sequence[str], grid: list[date]
) -> int:
    """Return the position of the first grid date that sees a revised value of any of the series:
    before it each period has one value in every as-of view. `len(grid)` if there is none, or if
    the first revision came before `LATE_REVISIONS_FROM`."""
    first = con.execute(
        "SELECT min(second) FROM (SELECT min(available_at, 2)[2] AS second FROM observations "
        "WHERE series_id IN (SELECT unnest(?)) GROUP BY series_id, period_date "
        "HAVING count(*) > 1)",
        [list(series_ids)],
    ).fetchone()
    if first is None or first[0] is None:
        return len(grid)
    revised = pd.Timestamp(first[0]).tz_localize("UTC")
    if revised < pd.Timestamp(asof_cutoff(LATE_REVISIONS_FROM)):
        return len(grid)
    return bisect.bisect_left(grid, revised, key=lambda d: pd.Timestamp(asof_cutoff(d)))


def computable_once(con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, last: date) -> bool:
    """Return True if the indicator can be computed once and read week by week with the same
    result as the live path: no input is revised (`revision_free`), and every value of every
    input became usable the same number of days after its period date (so on any date all
    inputs are cut at the same period, as the live path sees them)."""
    if not revision_free(con, spec, last):
        return False
    lags: set[int] = set()
    for ref in input_refs(spec):
        for sid in _store_ids(con, ref):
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
    """Whether the main source is fresh on `d` (a panel: its newest period of any member).
    With `source.splice`, before the main series starts, the older series stands in (as in
    `compute.weekly_values`)."""
    main = SeriesRef(provider=spec.source.provider, series=spec.source.series)
    sid = store_series_id(main)
    if sid is None:
        raise DataError(f"{spec.id}: source not ingested")
    if sid.endswith(PANEL):
        return bool(_fresh_once(con, spec, [d], d)[0])
    frame = asof(con, sid, d)
    if frame.empty and spec.source.splice is not None:
        old = store_series_id(splice_ref(spec.source.splice))
        if old is None:
            raise DataError(f"{spec.id}: splice source not ingested")
        frame = asof(con, old, d)
    return latest_value(frame, d, spec.max_staleness_days) is not None


def _live_path(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, grid: list[date]
) -> tuple[np.ndarray, np.ndarray]:
    value = np.full(len(grid), np.nan)
    pct = np.full(len(grid), np.nan)
    ids = [sid for ref in input_refs(spec) for sid in _store_ids(con, ref)]
    seen: list[int] = []
    latest = (float("nan"), float("nan"))
    for i, d in enumerate(grid):
        if _main_fresh(con, spec, d):
            known = [rows_known(con, sid, d) for sid in ids]
            if known != seen:  # with no new row since the last date read, nothing can differ
                latest, seen = _live(con, spec, d), known
            value[i], pct[i] = latest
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
    avail = [_availability(con, r, last) for r in refs]
    fresh = _fresh_once(con, spec, grid, last)
    return read_weekly(spec, full, avail, grid, fresh)


def read_weekly(
    spec: IndicatorSpec,
    full: pd.Series,
    avail: list[pd.Series],
    grid: list[date],
    fresh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (value, pct) on each grid date from the transform computed once (`full`, by
    period), each input's publication time per period (`avail`, main input first) and the
    dates whose main source is fresh."""
    periods = pd.DatetimeIndex(full.index)
    # A period's value is known once its main value and, for each other input, that input's
    # newest period on or before it are public.
    main = avail[0].reindex(periods)
    if main.isna().any():
        raise DataError(f"{spec.id}: a period has no publication time")
    known_utc = _utc(main.array).as_unit("ns").asi8
    for a in avail[1:]:
        pos = pd.DatetimeIndex(a.index).searchsorted(periods, side="right") - 1
        a_ns = _utc(a.array).as_unit("ns").asi8
        other = np.where(pos >= 0, a_ns[np.clip(pos, 0, None)], np.iinfo(np.int64).min)
        known_utc = np.maximum(known_utc, other)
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
    for i in range(len(grid)):
        if k[i] < 0 or not fresh[i]:
            continue
        j = int(latest_pos[k[i]])
        value[i] = values[j]
        if periods[j] >= first + pd.DateOffset(months=spec.min_history_months):
            pct[i] = pct_all[j]
    return value, pct


def _replay_path(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, grid: list[date]
) -> tuple[np.ndarray, np.ndarray]:
    """The live path without the store round trips, for inputs with no revisions: each input is
    read once, and on each grid date only its rows public by that date's cutoff are kept, which
    is what `asof` returns when no period has a second value. Works for panels (the main
    source's staleness is then that of its newest period across members)."""
    last = grid[-1]
    refs = input_refs(spec)
    inputs: dict[str, tuple[bool, list[tuple[str, pd.DataFrame]]]] = {}
    for r in refs:
        sid = store_series_id(r)
        if sid is None:
            raise DataError(f"{series_key(r)}: source not ingested")
        panel = sid.endswith(PANEL)
        prefix = sid[: -len(PANEL)] + ":" if panel else ""
        inputs[series_key(r)] = (
            panel,
            [(i[len(prefix) :] if panel else i, asof(con, i, last)) for i in _store_ids(con, r)],
        )
    main_key = series_key(refs[0])
    value = np.full(len(grid), np.nan)
    pct = np.full(len(grid), np.nan)
    seen: list[int] = []
    latest = (float("nan"), float("nan"))
    for i, d in enumerate(grid):
        cut = pd.Timestamp(asof_cutoff(d))
        data: dict[str, pd.Series | pd.DataFrame] = {}
        newest_period: pd.Timestamp | None = None
        newest_pub: object = None
        for key, (panel, members) in inputs.items():
            kept = {name: f[f["available_at"] <= cut] for name, f in members}
            if key == main_key:
                for f in kept.values():
                    if len(f) and (newest_period is None or f.index[-1] > newest_period):
                        newest_period = pd.Timestamp(f.index[-1])
                        newest_pub = f["first_available_at"].iloc[-1]
            series = {name: f["value"] for name, f in kept.items()}
            data[key] = pd.DataFrame(series).sort_index() if panel else series[members[0][0]]
        if newest_period is None:
            continue
        published = _utc([newest_pub]).tz_convert(NEW_YORK)[0].date()
        if (d - published).days > spec.max_staleness_days:
            continue
        known = [int(x.notna().to_numpy().sum()) for x in data.values()]
        if known != seen:  # with no new row since the last date read, nothing can differ
            latest, seen = _read_last(spec, data), known
        value[i], pct[i] = latest
    return value, pct


def _read_last(spec: IndicatorSpec, data: Mapping[str, Data]) -> tuple[float, float]:
    """Return (value, pct) of the transform's newest value on `data`, NaN where undefined."""
    try:
        h = apply_transform(spec.transform, input_series(spec, data), data).dropna()
    except DataError:
        return float("nan"), float("nan")
    if h.empty:
        return float("nan"), float("nan")
    long = _long_enough(pd.DatetimeIndex(h.index), spec.min_history_months)
    return float(h.iloc[-1]), (_pct_of_last(h) if long else float("nan"))


def _expanding_pct(values: np.ndarray) -> np.ndarray:
    """Percentile of each value among all values up to it (newest counts as half a tie)."""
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
    return fresh_from(first, grid, spec.max_staleness_days)


def fresh_from(first: pd.Series, grid: list[date], max_staleness_days: int) -> np.ndarray:
    """Return True on grid dates where the newest period known by that date's cutoff was first
    published (`first`, by period) within `max_staleness_days` (§5)."""
    first_utc = _utc(first.array).as_unit("ns").asi8
    order = np.argsort(first_utc, kind="stable")
    newest = np.maximum.accumulate(order)
    out = np.zeros(len(grid), dtype=bool)
    for i, d in enumerate(grid):
        cut = pd.Timestamp(asof_cutoff(d)).tz_convert("UTC").as_unit("ns").value
        k = int(np.searchsorted(first_utc[order], cut, side="right")) - 1
        if k < 0:
            continue
        published = _utc([first.iloc[int(newest[k])]]).tz_convert(NEW_YORK)[0].date()
        out[i] = (d - published).days <= max_staleness_days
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
    late = len(grid)
    if spec.source.splice is None:
        ids = [sid for r in input_refs(spec) for sid in _store_ids(con, r)]
        late = late_revision_week(con, ids, grid)
    path: Path = "live"
    value, pct = np.empty(0), np.empty(0)
    if late > 0:
        value, pct, path = _unrevised_weeks(con, spec, grid[:late], verify_weeks)
    if late < len(grid):
        tail = _live_path(con, spec, grid[late:])
        value, pct = np.r_[value, tail[0]], np.r_[pct, tail[1]]
    if np.isnan(value).all():
        raise DataError(f"{spec.id}: no value on any grid date")
    idx = pd.DatetimeIndex(grid)
    return WeeklyFeature(
        pd.Series(value, index=idx, name=spec.id), pd.Series(pct, index=idx, name=spec.id), path,
        spec.resting_value,
    )  # fmt: skip


def _unrevised_weeks(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, grid: list[date], verify_weeks: int
) -> tuple[np.ndarray, np.ndarray, Path]:
    """Return (value, pct, path) by the fastest path that equals the live one on `grid`, which
    ends before any late revision."""
    path: Path
    if spec.source.splice is not None:
        # The once and replay paths read the main series' publication times, which a splice
        # lacks before the main series starts: use the live path itself.
        value, pct = _live_path(con, spec, grid)
        path = "live"
    elif computable_once(con, spec, grid[-1]):
        value, pct = _once_path(con, spec, grid)
        _verify(con, spec, grid, value, pct, verify_weeks)
        path = "once"
    elif revision_free(con, spec, grid[-1]):
        value, pct = _replay_path(con, spec, grid)
        _verify(con, spec, grid, value, pct, verify_weeks)
        path = "replay"
    elif (store_series_id(input_refs(spec)[0]) or "").endswith(PANEL):
        raise DataError(f"{spec.id}: a panel revised before {LATE_REVISIONS_FROM} is not read")
    else:
        value, pct = _live_path(con, spec, grid)
        path = "live"
    return value, pct, path
