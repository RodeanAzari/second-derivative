"""Compute an indicator's history from the store as it was known on one date.

`history_as_of(con, spec, D)` reads every input through `asof(..., D)` and applies the YAML
transform, so nothing published after D is used. The result is indexed by period date with the
revisions known on D: right for measuring properties of the training era as a whole (e.g. its
persistence, for M7), not for a week-by-week point-in-time backtest, which steps the as-of date:
`weekly_values` does that, calling `history_as_of` once per grid date (the live code path,
§2 rule 6).
"""

from datetime import date

import duckdb
import numpy as np
import pandas as pd

from second_derivative.conventions.freshness import latest_value
from second_derivative.errors import DataError
from second_derivative.indicators.registry import (
    Data,
    apply_transform,
    input_series,
    series_key,
    store_series_id,
)
from second_derivative.indicators.schema import IndicatorSpec, SeriesRef, splice_ref
from second_derivative.sectors import inputs as sector_inputs
from second_derivative.sectors.registry import SectorConfig
from second_derivative.store.asof import asof

PANEL = ":*"


def input_refs(spec: IndicatorSpec) -> list[SeriesRef]:
    """Return every series an indicator reads: its source, `source.minus`, `source.splice`
    and the second inputs of its transform, without repeats, the main source first."""
    out: dict[str, SeriesRef] = {}
    for r in spec.refs():
        out.setdefault(series_key(r), r)
    return list(out.values())


def load_input(
    con: duckdb.DuckDBPyConnection,
    ref: SeriesRef,
    as_of: date,
    required: bool = True,
    sector: SectorConfig | None = None,
) -> Data:
    """Return one input as known on `as_of`: a series, or for a panel (":*") a frame with one
    column per stored series of that dataset (named by the part after the dataset). A series
    with nothing published by `as_of` is an error when `required`, else an empty series (a
    second input that starts later, e.g. VIX before 1990, which `vol_touch_prob` replaces with
    realised volatility). The `sector` provider reads `sector`'s total-return index or the
    French market's (`sectors.inputs`)."""
    if ref.provider == "sector":
        if sector is None:
            raise DataError(f"{series_key(ref)}: a sector input needs a sector")
        if ref.series == "market":
            return sector_inputs.market_level(con, as_of)
        if ref.series == "relative_value":
            return sector_inputs.relative_value(con, sector, as_of)
        if ref.series in sector_inputs.CROWDING:
            return sector_inputs.crowding_series(con, ref.series, sector, as_of)
        return sector_inputs.sector_level(con, sector, as_of)
    sid = store_series_id(ref)
    if sid is None:
        raise DataError(f"{series_key(ref)}: source not ingested")
    if not sid.endswith(PANEL):
        s = asof(con, sid, as_of)["value"]
        if s.empty and required:
            raise DataError(f"{sid}: no data as of {as_of}")
        return s
    prefix = sid[: -len(PANEL)] + ":"
    rows = con.execute(
        "SELECT DISTINCT series_id FROM observations WHERE starts_with(series_id, ?) ORDER BY 1",
        [prefix],
    ).fetchall()
    if not rows:
        raise DataError(f"{sid}: no series stored")
    cols = {r[0][len(prefix) :]: asof(con, r[0], as_of)["value"] for r in rows}
    return pd.DataFrame(cols).sort_index()


def history_as_of(
    con: duckdb.DuckDBPyConnection,
    spec: IndicatorSpec,
    as_of: date,
    sector: SectorConfig | None = None,
) -> pd.Series:
    """Return the indicator's transformed values (before normalisation) by period date, from
    data known on `as_of` (module docstring). The main source must have data by then; second
    inputs may not yet, and the transform decides what that means. No value at all is an
    error. A sector indicator is computed for `sector`. With `source.splice`, the main source
    may have nothing yet (the older series stands in)."""
    refs = input_refs(spec)
    main_required = spec.source.splice is None
    data = {
        series_key(r): load_input(con, r, as_of, required=i == 0 and main_required, sector=sector)
        for i, r in enumerate(refs)
    }
    out = apply_transform(spec.transform, input_series(spec, data), data).dropna()
    if out.empty:
        raise DataError(f"{spec.id}: no values as of {as_of}")
    return out


def weekly_values(
    con: duckdb.DuckDBPyConnection,
    spec: IndicatorSpec,
    grid: list[date],
    sector: SectorConfig | None = None,
) -> pd.Series:
    """Return the indicator's transformed value as known on each grid date (indexed by the
    grid date): the last value of `history_as_of` on that date. NaN where nothing is known yet
    or the main source is stale (its newest period first published more than
    `max_staleness_days` before the date, §5; for a sector indicator, the sector's newest
    daily return). No value on any date is an error."""
    if spec.source.provider == "sector":
        if sector is None:
            raise DataError(f"{spec.id}: a sector indicator needs a sector")
        sector_cfg = sector

        def observed(d: date) -> pd.DataFrame:
            return sector_inputs.freshness_frame(con, sector_cfg, d)
    else:
        source = SeriesRef(provider=spec.source.provider, series=spec.source.series)
        sid = store_series_id(source)
        if sid is None or sid.endswith(PANEL):
            raise DataError(f"{spec.id}: weekly values need a single stored main series")
        main = sid
        old_sid = (
            None if spec.source.splice is None else store_series_id(splice_ref(spec.source.splice))
        )

        def observed(d: date) -> pd.DataFrame:
            frame = asof(con, main, d)
            if frame.empty and old_sid is not None:
                return asof(con, old_sid, d)  # before the main series starts
            return frame

    out = np.full(len(grid), np.nan)
    for i, d in enumerate(grid):
        if latest_value(observed(d), d, spec.max_staleness_days) is None:
            continue
        try:
            out[i] = history_as_of(con, spec, d, sector).iloc[-1]
        except DataError:
            continue  # nothing computable yet on this date (e.g. before min_periods)
    if np.isnan(out).all():
        raise DataError(f"{spec.id}: no value on any grid date")
    return pd.Series(out, index=pd.DatetimeIndex(grid), name=spec.id, dtype="float64")
