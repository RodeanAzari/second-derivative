"""Publication-time stamping: no value is ever visible before it was public (CLAUDE.md §2 rule 1).

Rules under test (spec/decisions.md 2026-11-15): a snapshot value first counts on
period + lag at 18:00 New York; a changed value counts from the download that saw it; ALFRED
vintages count from their realtime_start; pre-ALFRED history from min(period + lag, first vintage).
"""

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta

import duckdb
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.conventions.calendar import NEW_YORK
from second_derivative.errors import DataError
from second_derivative.ingest.stamping import alfred_rows, published_at, snapshot_rows
from second_derivative.store.asof import asof, stored_rows, write_observations
from second_derivative.store.schema import connect

SID = "test:SERIES"


def values(*pairs: tuple[str, float]) -> pd.Series:
    return pd.Series(
        [v for _, v in pairs],
        index=pd.DatetimeIndex([p for p, _ in pairs]).astype("datetime64[us]"),
        dtype="float64",
    )


def ny(text: str) -> datetime:
    return pd.Timestamp(text, tz=NEW_YORK).to_pydatetime()


@pytest.fixture
def con() -> Iterator[duckdb.DuckDBPyConnection]:
    connection = connect(":memory:")
    yield connection
    connection.close()


def ingest(
    con: duckdb.DuckDBPyConnection, data: pd.Series, lag: int, at: datetime
) -> tuple[int, int, int]:
    result = snapshot_rows(SID, "test", data, lag, at, stored_rows(con, SID))
    write_observations(con, result.rows, at)
    return result.new_periods, result.revised_periods, result.not_due


# --- snapshot sources -------------------------------------------------------------------------


def test_first_publication_is_period_plus_lag_at_1800_new_york(
    con: duckdb.DuckDBPyConnection,
) -> None:
    ingest(con, values(("2026-09-01", 1.5)), lag=40, at=ny("2026-11-15 12:00"))
    stored = stored_rows(con, SID)
    assert stored["available_at"].iloc[0] == pd.Timestamp("2026-10-11 18:00", tz=NEW_YORK)
    assert pd.isna(stored["vintage"].iloc[0])
    # Not visible the day before it became public, visible on the day.
    assert asof(con, SID, date(2026, 10, 10)).empty
    assert asof(con, SID, date(2026, 10, 11))["value"].iloc[0] == pytest.approx(1.5)


def test_values_not_yet_due_are_not_stored(con: duckdb.DuckDBPyConnection) -> None:
    # A daily close downloaded at 14:00 on its own day is an intraday value: skip it.
    data = values(("2026-11-12", 100.0), ("2026-11-13", 101.0))
    new, _, not_due = ingest(con, data, lag=0, at=ny("2026-11-13 14:00"))
    assert (new, not_due) == (1, 1)
    # After 18:00 it is due.
    new, _, not_due = ingest(con, data, lag=0, at=ny("2026-11-13 18:30"))
    assert (new, not_due) == (1, 0)


def test_identical_download_writes_nothing(con: duckdb.DuckDBPyConnection) -> None:
    data = values(("2026-01-01", 1.0), ("2026-02-01", 2.0))
    ingest(con, data, lag=35, at=ny("2026-11-01 10:00"))
    again = snapshot_rows(SID, "test", data, 35, ny("2026-11-02 10:00"), stored_rows(con, SID))
    assert again.rows.empty
    assert (again.new_periods, again.revised_periods) == (0, 0)


def test_float_noise_is_not_a_revision(con: duckdb.DuckDBPyConnection) -> None:
    ingest(con, values(("2026-01-01", 100.839996)), lag=0, at=ny("2026-11-01 10:00"))
    noisy = values(("2026-01-01", 100.839996 * (1 + 1e-12)))
    _, revised, _ = ingest(con, noisy, lag=0, at=ny("2026-11-02 10:00"))
    assert revised == 0


def test_revision_counts_only_from_the_download_that_saw_it(
    con: duckdb.DuckDBPyConnection,
) -> None:
    ingest(con, values(("2026-01-01", 1.0)), lag=35, at=ny("2026-03-01 10:00"))
    seen = ny("2026-06-10 09:30")
    _, revised, _ = ingest(con, values(("2026-01-01", 1.25)), lag=35, at=seen)
    assert revised == 1
    rows = stored_rows(con, SID)
    assert len(rows) == 2
    assert rows["available_at"].iloc[1] == pd.Timestamp(seen)
    assert rows["vintage"].iloc[1] == pd.Timestamp("2026-06-10")
    assert asof(con, SID, date(2026, 6, 9))["value"].iloc[0] == pytest.approx(1.0)
    assert asof(con, SID, date(2026, 6, 10))["value"].iloc[0] == pytest.approx(1.25)


def test_a_utc_download_with_a_new_period_and_a_revision_is_written(
    con: duckdb.DuckDBPyConnection,
) -> None:
    # Regression (2026-11-23): the CLI's clock is UTC. A download holding both a new period
    # (stamped in New York time) and a revision (stamped with the download time) made a
    # frame mixing time zones, which the store could not write.
    ingest(con, values(("2026-01-01", 1.0)), lag=35, at=ny("2026-03-01 10:00"))
    seen = datetime(2026, 6, 10, 14, 30, tzinfo=UTC)
    new, revised, _ = ingest(
        con, values(("2026-01-01", 1.25), ("2026-02-01", 2.0)), lag=35, at=seen
    )
    assert (new, revised) == (1, 1)
    rows = stored_rows(con, SID)
    revision = rows[rows["vintage"].notna()]
    assert len(revision) == 1
    assert revision["available_at"].iloc[0] == pd.Timestamp(seen)  # the same instant
    assert revision["vintage"].iloc[0] == pd.Timestamp("2026-06-10")
    assert asof(con, SID, date(2026, 6, 10))["value"].tolist() == [1.25, 2.0]


def test_revision_after_1800_counts_the_next_day(con: duckdb.DuckDBPyConnection) -> None:
    ingest(con, values(("2026-01-01", 1.0)), lag=35, at=ny("2026-03-01 10:00"))
    ingest(con, values(("2026-01-01", 2.0)), lag=35, at=ny("2026-06-10 20:00"))
    assert asof(con, SID, date(2026, 6, 10))["value"].iloc[0] == pytest.approx(1.0)
    assert asof(con, SID, date(2026, 6, 11))["value"].iloc[0] == pytest.approx(2.0)


def test_period_dropped_by_the_source_is_kept_and_counted(
    con: duckdb.DuckDBPyConnection,
) -> None:
    ingest(con, values(("2026-01-01", 1.0), ("2026-02-01", 2.0)), 35, ny("2026-05-01 10:00"))
    result = snapshot_rows(
        SID, "test", values(("2026-02-01", 2.0)), 35, ny("2026-05-02 10:00"), stored_rows(con, SID)
    )
    assert result.missing_from_source == 1
    assert result.rows.empty


def test_download_older_than_stored_revision_is_refused(con: duckdb.DuckDBPyConnection) -> None:
    ingest(con, values(("2026-01-01", 1.0)), lag=0, at=ny("2026-03-01 10:00"))
    ingest(con, values(("2026-01-01", 2.0)), lag=0, at=ny("2026-04-01 10:00"))
    with pytest.raises(DataError, match="older than stored"):
        snapshot_rows(
            SID, "test", values(("2026-01-01", 3.0)), 0, ny("2026-03-15 10:00"),
            stored_rows(con, SID),
        )  # fmt: skip


def test_missing_values_are_dropped_and_bad_input_refused(con: duckdb.DuckDBPyConnection) -> None:
    data = values(("2026-01-01", float("nan")), ("2026-02-01", 2.0))
    new, _, _ = ingest(con, data, lag=0, at=ny("2026-11-01 10:00"))
    assert new == 1
    with pytest.raises(DataError, match="infinite"):
        snapshot_rows(SID, "t", values(("2026-01-01", float("inf"))), 0, ny("2026-11-01"), _no())
    dup = values(("2026-01-01", 1.0), ("2026-01-01", 2.0))
    with pytest.raises(DataError, match="twice"):
        snapshot_rows(SID, "t", dup, 0, ny("2026-11-01"), _no())
    with pytest.raises(DataError, match="timezone"):
        snapshot_rows(SID, "t", values(("2026-01-01", 1.0)), 0, datetime(2026, 11, 1), _no())


def _no() -> pd.DataFrame:
    """An empty store's rows."""
    empty = connect(":memory:")
    try:
        return stored_rows(empty, SID)
    finally:
        empty.close()


@settings(max_examples=60, deadline=None)
@given(
    offsets=st.lists(st.integers(0, 3000), min_size=1, max_size=30, unique=True),
    lag=st.integers(0, 200),
    download_offset=st.integers(0, 3500),
)
def test_snapshot_rows_are_never_stamped_before_period_plus_lag_or_after_download(
    offsets: list[int], lag: int, download_offset: int
) -> None:
    start = pd.Timestamp("2000-01-03")
    data = pd.Series(
        [float(o) for o in offsets],
        index=pd.DatetimeIndex([start + timedelta(days=o) for o in offsets]).astype(
            "datetime64[us]"
        ),
    )
    downloaded = published_at((start + timedelta(days=download_offset)).date())
    nothing_stored = pd.DataFrame(
        {"period_date": pd.Series(dtype="datetime64[us]"), "available_at": [], "value": []}
    )
    rows = snapshot_rows(SID, "t", data, lag, downloaded, nothing_stored).rows
    for period, available in zip(rows["period_date"], rows["available_at"], strict=True):
        assert available >= published_at((period + timedelta(days=lag)).date())
        assert available <= downloaded


# --- ALFRED ----------------------------------------------------------------------------------


def alfred(*rows: tuple[str, str, float]) -> pd.DataFrame:
    """(period, realtime_start, value) rows; NaN value = ALFRED's '.'."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime([r[0] for r in rows]).astype("datetime64[us]"),
            "realtime_start": pd.to_datetime([r[1] for r in rows]).astype("datetime64[us]"),
            "value": [r[2] for r in rows],
        }
    )


def store_alfred(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame, lag: int) -> pd.DataFrame:
    write_observations(con, alfred_rows(SID, frame, lag), datetime(2026, 11, 15, tzinfo=UTC))
    return stored_rows(con, SID)


def test_alfred_uses_first_release_until_the_revision_is_published(
    con: duckdb.DuckDBPyConnection,
) -> None:
    obs = alfred(
        ("1990-01-01", "1990-01-01", 9.0),  # first vintage of the series
        ("2000-01-01", "2000-02-16", 100.0),  # first release
        ("2000-01-01", "2001-02-15", 101.0),  # annual revision
    )
    store_alfred(con, obs, lag=50)
    assert asof(con, SID, date(2000, 2, 15)).loc["2000-01-01":].empty
    assert asof(con, SID, date(2000, 2, 16)).loc["2000-01-01", "value"] == pytest.approx(100.0)
    assert asof(con, SID, date(2001, 2, 14)).loc["2000-01-01", "value"] == pytest.approx(100.0)
    assert asof(con, SID, date(2001, 2, 15)).loc["2000-01-01", "value"] == pytest.approx(101.0)


def test_alfred_vintage_rows_carry_their_realtime_start(con: duckdb.DuckDBPyConnection) -> None:
    obs = alfred(("1990-01-01", "1990-01-01", 9.0), ("2000-01-01", "2000-02-16", 100.0))
    rows = store_alfred(con, obs, lag=50)
    later = rows[rows["period_date"] == pd.Timestamp("2000-01-01")]
    assert later["vintage"].iloc[0] == pd.Timestamp("2000-02-16")
    assert later["available_at"].iloc[0] == pd.Timestamp("2000-02-16 18:00", tz=NEW_YORK)


def test_alfred_history_before_first_vintage_uses_the_lag(con: duckdb.DuckDBPyConnection) -> None:
    # The series' first vintage is 1996-12-05; everything in it predates ALFRED coverage.
    obs = alfred(
        ("1970-03-01", "1996-12-05", 5.0),
        ("1996-11-01", "1996-12-05", 7.0),  # really released 1996-12-05: lag would be later
        ("1970-03-01", "1999-01-01", 5.5),  # a later revision of old history
    )
    rows = store_alfred(con, obs, lag=50)
    old = rows[rows["period_date"] == pd.Timestamp("1970-03-01")]
    assert old["available_at"].iloc[0] == pd.Timestamp("1970-04-20 18:00", tz=NEW_YORK)
    assert pd.isna(old["vintage"].iloc[0])
    assert old["vintage"].iloc[1] == pd.Timestamp("1999-01-01")
    recent = rows[rows["period_date"] == pd.Timestamp("1996-11-01")]
    # min(period + lag = 1996-12-21, first vintage 1996-12-05): never later than a known release.
    assert recent["available_at"].iloc[0] == pd.Timestamp("1996-12-05 18:00", tz=NEW_YORK)


def test_alfred_skips_withdrawn_values_and_repeats(con: duckdb.DuckDBPyConnection) -> None:
    obs = alfred(
        ("1990-01-01", "1990-01-01", 1.0),
        ("2000-01-01", "2000-02-01", 4.0),
        ("2000-01-01", "2000-03-01", float("nan")),  # '.' in ALFRED
        ("2000-01-01", "2000-04-01", 4.0),  # same value again: no new row
        ("2000-01-01", "2000-05-01", 4.5),
    )
    rows = store_alfred(con, obs, lag=40)
    period = rows[rows["period_date"] == pd.Timestamp("2000-01-01")]
    assert period["value"].tolist() == pytest.approx([4.0, 4.5])


def test_alfred_rejects_duplicate_vintages_and_handles_empty() -> None:
    dup = alfred(("2000-01-01", "2000-02-01", 1.0), ("2000-01-01", "2000-02-01", 2.0))
    with pytest.raises(DataError, match="twice"):
        alfred_rows(SID, dup, 10)
    assert alfred_rows(SID, alfred(), 10).empty


def test_alfred_periods_before_coverage_added_later_are_history() -> None:
    # CPI's pattern: listed vintages start 1972-07-21, but ALFRED first holds the 1950 value in
    # 1994. BLS published it in 1950, so it is history (lag), not a 1994 release.
    obs = alfred(
        ("1972-06-01", "1972-07-21", 120.0),  # in the first vintage
        ("1950-01-01", "1994-02-17", 23.5),  # an older period ALFRED added later
        ("1950-01-01", "2001-01-01", 23.6),  # and a later revision of it
        ("1980-01-01", "1980-02-22", 77.8),  # after coverage began: its own vintage
    )
    rows = alfred_rows(SID, obs, 50, coverage_start=date(1972, 7, 21))
    old = rows[rows["period_date"] == pd.Timestamp("1950-01-01")].sort_values("available_at")
    assert old["available_at"].iloc[0] == pd.Timestamp("1950-02-20 18:00", tz=NEW_YORK)
    assert pd.isna(old["vintage"].iloc[0])
    assert old["vintage"].iloc[1] == pd.Timestamp("2001-01-01")  # the revision keeps its date
    new = rows[rows["period_date"] == pd.Timestamp("1980-01-01")]
    assert new["vintage"].iloc[0] == pd.Timestamp("1980-02-22")
    # without a coverage date (a model index), the late-added period keeps its 1994 date
    model = alfred_rows(SID, obs, 50)
    late = model[model["period_date"] == pd.Timestamp("1950-01-01")].sort_values("available_at")
    assert late["available_at"].iloc[0] == pd.Timestamp("1994-02-17 18:00", tz=NEW_YORK)


def test_alfred_history_is_never_later_than_alfred_itself() -> None:
    # A period before coverage whose lag would end after ALFRED first held it: ALFRED's date.
    obs = alfred(("1972-06-01", "1972-07-21", 1.0), ("1972-07-01", "1972-07-25", 2.0))
    rows = alfred_rows(SID, obs, 50, coverage_start=date(1972, 8, 1))
    row = rows[rows["period_date"] == pd.Timestamp("1972-07-01")]
    assert row["available_at"].iloc[0] == pd.Timestamp("1972-07-25 18:00", tz=NEW_YORK)
