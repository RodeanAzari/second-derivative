"""No look-ahead (CLAUDE.md §2 rule 1, §15.3 property test 1).

On synthetic series with revisions: (1) what `asof(t)` returns never changes when data published
after t is removed from the store; (2) it equals a plain reference implementation of the rule
"for each period, the latest value published at or before 18:00 New York time on t".
"""

from datetime import UTC, date, datetime, timedelta

import duckdb
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.conventions.calendar import asof_cutoff
from second_derivative.conventions.freshness import latest_value
from second_derivative.store.asof import asof, write_observations
from second_derivative.store.schema import connect

START = datetime(2020, 1, 1, tzinfo=UTC)
NOW = datetime(2026, 11, 14, tzinfo=UTC)

# (period offset in months, publication delay in minutes after the period start, value)
row_st = st.tuples(
    st.integers(0, 5),
    st.integers(0, 200 * 24 * 60),
    st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
)
rows_st = st.lists(row_st, max_size=40, unique_by=lambda r: (r[0], r[1]))
asof_st = st.dates(date(2019, 12, 25), date(2020, 12, 31))


def build(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    periods = [pd.Timestamp("2020-01-01") + pd.DateOffset(months=m) for m, _, _ in rows]
    return pd.DataFrame(
        {
            "series_id": "s",
            "period_date": periods,
            "available_at": pd.to_datetime(
                [p + pd.Timedelta(minutes=d) for p, (_, d, _) in zip(periods, rows, strict=True)]
            ).tz_localize("UTC"),
            "value": [v for _, _, v in rows],
            "vintage": pd.NaT,
            "source": "synthetic",
        }
    )


def stored(rows: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = connect(":memory:")
    write_observations(con, rows, NOW)
    return con


def reference(rows: pd.DataFrame, as_of: date) -> dict[pd.Timestamp, float]:
    cutoff = pd.Timestamp(asof_cutoff(as_of))
    known: dict[pd.Timestamp, tuple[pd.Timestamp, float]] = {}
    for _, row in rows.iterrows():
        if row["available_at"] <= cutoff:
            best = known.get(row["period_date"])
            if best is None or row["available_at"] > best[0]:
                known[row["period_date"]] = (row["available_at"], row["value"])
    return {period: value for period, (_, value) in sorted(known.items())}


@settings(max_examples=150, deadline=None)
@given(rows=rows_st, as_of=asof_st)
def test_asof_matches_reference(rows: list[tuple[int, int, float]], as_of: date) -> None:
    frame = build(rows)
    result = asof(stored(frame), "s", as_of)
    assert dict(result["value"].items()) == reference(frame, as_of)


@settings(max_examples=150, deadline=None)
@given(rows=rows_st, t1=asof_st, gap_days=st.integers(1, 200))
def test_future_data_never_changes_the_past(
    rows: list[tuple[int, int, float]], t1: date, gap_days: int
) -> None:
    frame = build(rows)
    t2 = t1 + timedelta(days=gap_days)
    published = frame["available_at"]
    # Three copies of the series in one store: all data, data through t2, data through t1.
    con = connect(":memory:")
    for series_id, cutoff in (("full", None), ("t2", t2), ("t1", t1)):
        kept = frame if cutoff is None else frame[published <= pd.Timestamp(asof_cutoff(cutoff))]
        write_observations(con, kept.assign(series_id=series_id), NOW)
    expected = asof(con, "t1", t1)
    for series_id in ("full", "t2"):
        got = asof(con, series_id, t1)
        pd.testing.assert_frame_equal(got, expected)
        assert latest_value(got, t1, 45) == latest_value(expected, t1, 45)
