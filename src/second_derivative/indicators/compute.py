"""Compute an indicator's history from the store as it was known on one date.

`history_as_of(con, spec, D)` reads every input through `asof(..., D)` and applies the YAML
transform, so nothing published after D is used. The result is indexed by period date with the
revisions known on D: right for measuring properties of the training era as a whole (e.g. its
persistence, for M7), not for a week-by-week point-in-time backtest, which steps the as-of date.
"""

from datetime import date

import duckdb
import pandas as pd

from second_derivative.errors import DataError
from second_derivative.indicators.registry import (
    Data,
    apply_transform,
    input_series,
    series_key,
    store_series_id,
)
from second_derivative.indicators.schema import (
    CountInWindow,
    Custom,
    ExcessOver,
    IndicatorSpec,
    SeriesRef,
    Streak,
    Transform,
    TwoSeries,
)
from second_derivative.store.asof import asof

PANEL = ":*"


def _transform_refs(t: Transform) -> list[SeriesRef]:
    if isinstance(t, Custom):
        return list(t.others)
    if isinstance(t, Streak | CountInWindow):
        return _transform_refs(t.of)
    if isinstance(t, TwoSeries | ExcessOver):
        return [t.other]
    return []


def input_refs(spec: IndicatorSpec) -> list[SeriesRef]:
    """Return every series an indicator reads: its source, `source.minus`, and the second
    inputs of its transform, without repeats."""
    refs = [SeriesRef(provider=spec.source.provider, series=spec.source.series)]
    if spec.source.minus is not None:
        refs.append(spec.source.minus)
    refs.extend(_transform_refs(spec.transform))
    out: dict[str, SeriesRef] = {}
    for r in refs:
        out.setdefault(series_key(r), r)
    return list(out.values())


def load_input(con: duckdb.DuckDBPyConnection, ref: SeriesRef, as_of: date) -> Data:
    """Return one input as known on `as_of`: a series, or for a panel (":*") a frame with one
    column per stored series of that dataset (named by the part after the dataset)."""
    sid = store_series_id(ref)
    if sid is None:
        raise DataError(f"{series_key(ref)}: source not ingested")
    if not sid.endswith(PANEL):
        s = asof(con, sid, as_of)["value"]
        if s.empty:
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


def history_as_of(con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, as_of: date) -> pd.Series:
    """Return the indicator's transformed values (before normalisation) by period date, from
    data known on `as_of` (module docstring)."""
    data = {series_key(r): load_input(con, r, as_of) for r in input_refs(spec)}
    out = apply_transform(spec.transform, input_series(spec, data), data)
    return out.dropna()
