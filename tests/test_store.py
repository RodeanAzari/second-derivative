"""Point-in-time store: migrations, writes that never rewrite history, and asof() semantics."""

from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from second_derivative.errors import ConfigError, DataError
from second_derivative.store import schema
from second_derivative.store.asof import asof, write_observations
from second_derivative.store.schema import connect, migrate

NOW = datetime(2026, 11, 14, 12, 0, tzinfo=UTC)


def obs(
    period: str,
    available: str,
    value: float,
    *,
    series: str = "fred:TEST",
    vintage: str | None = None,
    source: str = "test",
) -> dict[str, object]:
    """One input row; `available` is New York local time."""
    return {
        "series_id": series,
        "period_date": pd.Timestamp(period),
        "available_at": pd.Timestamp(available, tz="America/New_York"),
        "value": value,
        "vintage": pd.Timestamp(vintage) if vintage else pd.NaT,
        "source": source,
    }


def frame(*rows: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def count(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute("SELECT count(*) FROM observations").fetchone()
    assert row is not None
    return int(row[0])


# --- migrations -------------------------------------------------------------------------------


def test_migrations_apply_once(tmp_path: Path) -> None:
    path = tmp_path / "store.duckdb"
    con = connect(path)
    assert migrate(con) == []
    con.close()
    con = connect(path)
    versions = con.execute("SELECT version FROM schema_migrations").fetchall()
    assert versions == [(1,), (2,), (3,)]


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (["0001_a.sql", "0003_b.sql"], "without gaps"),
        (["0002_a.sql"], "without gaps"),
        (["1_a.sql"], "0001_name.sql"),
    ],
)
def test_bad_migration_sets_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str], message: str
) -> None:
    for name in names:
        (tmp_path / name).write_text("SELECT 1;", encoding="utf-8")
    monkeypatch.setattr(schema, "MIGRATIONS_DIR", tmp_path)
    with pytest.raises(ConfigError, match=message):
        connect(":memory:")


# --- writes -----------------------------------------------------------------------------------


def test_write_is_idempotent() -> None:
    con = connect(":memory:")
    rows = frame(obs("2020-01-01", "2020-02-07 08:30", 1.0), obs("2020-02-01", "2020-03-06", 2.0))
    assert write_observations(con, rows, NOW) == 2
    assert write_observations(con, rows, NOW) == 0
    assert count(con) == 2


def test_write_never_rewrites_a_stored_publication() -> None:
    con = connect(":memory:")
    write_observations(con, frame(obs("2020-01-01", "2020-02-07 08:30", 1.0)), NOW)
    batch = frame(
        obs("2020-01-01", "2020-02-07 08:30", 1.1),  # same key, different value
        obs("2020-02-01", "2020-03-06 08:30", 2.0),  # new, must not land either
    )
    with pytest.raises(DataError, match="rewrite"):
        write_observations(con, batch, NOW)
    assert count(con) == 1
    stored = asof(con, "fred:TEST", date(2020, 12, 31))
    assert stored["value"].tolist() == [1.0]


@pytest.mark.parametrize("change", [{"source": "other"}, {"vintage": pd.Timestamp("2020-02-07")}])
def test_write_rejects_changed_vintage_or_source(change: dict[str, object]) -> None:
    con = connect(":memory:")
    write_observations(con, frame(obs("2020-01-01", "2020-02-07 08:30", 1.0)), NOW)
    row = obs("2020-01-01", "2020-02-07 08:30", 1.0) | change
    with pytest.raises(DataError, match="rewrite"):
        write_observations(con, frame(row), NOW)


def test_a_row_that_only_lacks_the_stored_vintage_is_skipped_not_a_rewrite() -> None:
    # FRED's rolling 3-year ICE window: the oldest period of a later download comes without the
    # vintage the store already knows. Same key and value: nothing to write, nothing changed.
    con = connect(":memory:")
    known = obs("2023-11-27", "2023-11-27 23:00", 3.89, vintage="2023-11-27")
    write_observations(con, frame(known), NOW)
    assert write_observations(con, frame(obs("2023-11-27", "2023-11-27 23:00", 3.89)), NOW) == 0
    stored = con.execute("SELECT vintage FROM observations").fetchall()
    assert [r[0] for r in stored] == [date(2023, 11, 27)]
    with pytest.raises(DataError, match="rewrite"):  # a different value is still refused
        write_observations(con, frame(obs("2023-11-27", "2023-11-27 23:00", 3.95)), NOW)


def test_revision_is_a_new_row() -> None:
    con = connect(":memory:")
    first = obs("2020-01-01", "2020-02-07 08:30", 1.0, vintage="2020-02-07")
    revised = obs("2020-01-01", "2020-03-06 08:30", 1.5, vintage="2020-03-06")
    assert write_observations(con, frame(first, revised), NOW) == 2


def test_ingested_at_is_stored_in_utc() -> None:
    con = connect(":memory:")
    est = datetime(2026, 1, 15, 9, 0, tzinfo=pd.Timestamp("2026-01-15", tz="EST").tzinfo)
    write_observations(con, frame(obs("2020-01-01", "2020-02-07", 1.0)), est)
    row = con.execute("SELECT ingested_at FROM observations").fetchone()
    assert row == (datetime(2026, 1, 15, 14, 0),)


def _bad_rows() -> list[tuple[pd.DataFrame, str]]:
    good = obs("2020-01-01", "2020-02-07 08:30", 1.0)
    naive = good | {"available_at": pd.Timestamp("2020-02-07 08:30")}
    with_time = good | {"period_date": pd.Timestamp("2020-01-01 09:00")}
    return [
        (frame(good | {"value": float("nan")}), "finite"),
        (frame(good | {"value": float("inf")}), "finite"),
        (frame(naive), "timezone-aware"),
        (frame(good | {"series_id": ""}), "series_id"),
        (frame(good | {"source": None}), "source"),
        (frame(with_time), "whole dates"),
        (frame(good | {"period_date": pd.NaT}), "missing"),
        (frame(good, good), "share"),
        (frame(good).drop(columns="vintage"), "missing"),
        (frame(good | {"extra": 1}), "unexpected"),
    ]


@pytest.mark.parametrize(("rows", "message"), _bad_rows())
def test_bad_input_is_rejected(rows: pd.DataFrame, message: str) -> None:
    con = connect(":memory:")
    with pytest.raises(DataError, match=message):
        write_observations(con, rows, NOW)
    assert count(con) == 0


def test_naive_ingested_at_is_rejected() -> None:
    con = connect(":memory:")
    with pytest.raises(DataError, match="timezone-aware"):
        write_observations(con, frame(obs("2020-01-01", "2020-02-07", 1.0)), datetime(2026, 1, 1))


def test_empty_write_is_a_no_op() -> None:
    con = connect(":memory:")
    assert write_observations(con, pd.DataFrame(), NOW) == 0


# --- asof -------------------------------------------------------------------------------------


@pytest.fixture
def revised_series() -> duckdb.DuckDBPyConnection:
    """January first published 2020-02-07, revised 2020-03-06; February published 2020-03-06."""
    con = connect(":memory:")
    rows = frame(
        obs("2020-01-01", "2020-02-07 08:30", 1.0, vintage="2020-02-07"),
        obs("2020-01-01", "2020-03-06 08:30", 1.5, vintage="2020-03-06"),
        obs("2020-02-01", "2020-03-06 08:30", 2.0, vintage="2020-03-06"),
        obs("2020-01-01", "2020-02-07 08:30", 99.0, series="fred:OTHER"),
    )
    write_observations(con, rows, NOW)
    return con


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        (date(2020, 2, 6), {}),
        (date(2020, 2, 7), {"2020-01-01": 1.0}),
        (date(2020, 3, 5), {"2020-01-01": 1.0}),
        (date(2020, 3, 6), {"2020-01-01": 1.5, "2020-02-01": 2.0}),
    ],
)
def test_asof_returns_what_was_known(
    revised_series: duckdb.DuckDBPyConnection, as_of: date, expected: dict[str, float]
) -> None:
    result = asof(revised_series, "fred:TEST", as_of)
    got = {str(ts.date()): v for ts, v in zip(result.index, result["value"], strict=True)}
    assert got == expected


def test_asof_columns_and_types(revised_series: duckdb.DuckDBPyConnection) -> None:
    result = asof(revised_series, "fred:TEST", date(2020, 3, 6))
    assert list(result.columns) == ["value", "available_at", "first_available_at", "vintage"]
    assert result.index.name == "period_date"
    assert result.index.is_monotonic_increasing
    assert result["value"].dtype == "float64"
    january = result.iloc[0]
    assert january["available_at"] == pd.Timestamp("2020-03-06 08:30", tz="America/New_York")
    assert january["first_available_at"] == pd.Timestamp("2020-02-07 08:30", tz="America/New_York")
    assert january["vintage"] == pd.Timestamp("2020-03-06")


def test_asof_empty_series_has_the_same_shape(revised_series: duckdb.DuckDBPyConnection) -> None:
    result = asof(revised_series, "fred:NONE", date(2020, 3, 6))
    assert result.empty
    assert list(result.columns) == ["value", "available_at", "first_available_at", "vintage"]


@pytest.mark.parametrize(
    ("published", "as_of", "seen"),
    [
        ("2026-07-01 18:00:00", date(2026, 7, 1), True),  # EDT, exactly at the cutoff
        ("2026-07-01 18:00:01", date(2026, 7, 1), False),
        ("2026-07-01 18:00:01", date(2026, 7, 2), True),  # counts for the next day
        ("2026-01-15 18:00:00", date(2026, 1, 15), True),  # EST
        ("2026-01-15 18:00:01", date(2026, 1, 15), False),
    ],
)
def test_asof_cutoff_is_6pm_new_york(published: str, as_of: date, seen: bool) -> None:
    con = connect(":memory:")
    write_observations(con, frame(obs("2026-01-01", published, 1.0)), NOW)
    assert (not asof(con, "fred:TEST", as_of).empty) is seen


# --- proxy lag (sector prices from the French files, spec/decisions.md 2026-12-01) -------------


def test_proxy_lag_counts_first_releases_early_but_revisions_on_their_own_date() -> None:
    con = connect(":memory:")
    write_observations(
        con,
        frame(
            obs("2000-01-03", "2000-03-18 18:00", 1.0),  # French posts it ~75 days later
            obs("2000-01-04", "2000-03-18 18:00", 2.0),
            obs("2000-01-03", "2000-06-01 18:00", 1.5),  # a later revision
        ),
        NOW,
    )
    assert asof(con, "fred:TEST", date(2000, 1, 5)).empty  # the strict reading: nothing yet
    early = asof(con, "fred:TEST", date(2000, 1, 4), proxy_lag_days=1)
    assert early["value"].tolist() == [1.0]  # Jan 4's value counts from Jan 5
    assert early["available_at"].iloc[0] == pd.Timestamp("2000-01-04 18:00", tz="America/New_York")
    both = asof(con, "fred:TEST", date(2000, 1, 5), proxy_lag_days=1)
    assert both["value"].tolist() == [1.0, 2.0]
    assert both["first_available_at"].tolist() == [
        pd.Timestamp("2000-01-04 18:00", tz="America/New_York"),
        pd.Timestamp("2000-01-05 18:00", tz="America/New_York"),
    ]
    # the revision is not pulled forward by the proxy lag
    assert asof(con, "fred:TEST", date(2000, 5, 31), proxy_lag_days=1)["value"].tolist() == [
        1.0, 2.0,
    ]  # fmt: skip
    late = asof(con, "fred:TEST", date(2000, 6, 1), proxy_lag_days=1)
    assert late["value"].tolist() == [1.5, 2.0]
    assert late["available_at"].iloc[0] == pd.Timestamp("2000-06-01 18:00", tz="America/New_York")
    # without the option the real publication times hold
    strict = asof(con, "fred:TEST", date(2000, 6, 1))
    assert strict["value"].tolist() == [1.5, 2.0]
    assert strict["first_available_at"].iloc[1] == pd.Timestamp(
        "2000-03-18 18:00", tz="America/New_York"
    )
    with pytest.raises(DataError, match="zero or more"):
        asof(con, "fred:TEST", date(2000, 6, 1), proxy_lag_days=-1)


def test_proxy_lag_never_delays_a_value_published_sooner() -> None:
    con = connect(":memory:")
    write_observations(con, frame(obs("2000-01-03", "2000-01-03 18:00", 1.0)), NOW)
    out = asof(con, "fred:TEST", date(2000, 1, 3), proxy_lag_days=5)
    assert out["value"].tolist() == [1.0]
    assert out["available_at"].iloc[0] == pd.Timestamp("2000-01-03 18:00", tz="America/New_York")
