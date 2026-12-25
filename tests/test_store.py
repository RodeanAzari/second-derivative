"""Point-in-time store: migrations, writes that never rewrite history, and asof() semantics."""

from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest.config import lag_floors, load_datasets
from second_derivative.store import asof as asof_module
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


# --- lag floor (split lag rule, spec/decisions.md 2026-12-19) ----------------------------------

NY = "America/New_York"


@pytest.fixture
def floor_93(monkeypatch: pytest.MonkeyPatch) -> None:
    """fred:TEST is read with a 93-day lag floor; every other series with none."""
    monkeypatch.setattr(
        asof_module, "lag_floor_days", lambda sid: 93 if sid == "fred:TEST" else None
    )


def test_lag_floor_delays_a_lag_dated_row_to_period_plus_floor(floor_93: None) -> None:
    con = connect(":memory:")
    # history dated by an old 50-day lag: 2000-01-01 + 50 days; + 93 days is 2000-04-03
    write_observations(con, frame(obs("2000-01-01", "2000-02-20 18:00", 1.0)), NOW)
    assert asof(con, "fred:TEST", date(2000, 4, 2)).empty
    out = asof(con, "fred:TEST", date(2000, 4, 3))
    assert out["value"].tolist() == [1.0]
    assert out["available_at"].iloc[0] == pd.Timestamp("2000-04-03 18:00", tz=NY)
    assert out["first_available_at"].iloc[0] == pd.Timestamp("2000-04-03 18:00", tz=NY)


def test_lag_floor_cutoff_is_6pm_new_york_across_dst(floor_93: None) -> None:
    # 2000-06-01 + 93 days = 2000-09-02 (EDT); 2000-10-01 + 93 = 2001-01-02 (EST)
    con = connect(":memory:")
    write_observations(
        con,
        frame(obs("2000-06-01", "2000-06-02 08:00", 1.0), obs("2000-10-01", "2000-10-02", 2.0)),
        NOW,
    )
    assert asof(con, "fred:TEST", date(2000, 9, 1))["value"].tolist() == []
    assert asof(con, "fred:TEST", date(2000, 9, 2))["value"].tolist() == [1.0]
    assert asof(con, "fred:TEST", date(2001, 1, 1))["value"].tolist() == [1.0]
    assert asof(con, "fred:TEST", date(2001, 1, 2))["value"].tolist() == [1.0, 2.0]


def test_lag_floor_leaves_vintage_rows_and_later_rows_alone(floor_93: None) -> None:
    con = connect(":memory:")
    write_observations(
        con,
        frame(
            obs("2000-01-01", "2000-02-07 08:30", 1.0, vintage="2000-02-07"),  # real release
            obs("2000-02-01", "2000-06-01 18:00", 2.0),  # lag-dated, later than the floor
        ),
        NOW,
    )
    out = asof(con, "fred:TEST", date(2000, 6, 1))
    assert out["value"].tolist() == [1.0, 2.0]
    assert out["first_available_at"].tolist() == [
        pd.Timestamp("2000-02-07 08:30", tz=NY),
        pd.Timestamp("2000-06-01 18:00", tz=NY),
    ]
    assert asof(con, "fred:TEST", date(2000, 5, 31))["value"].tolist() == [1.0]


def test_lag_floor_never_lets_old_history_override_a_later_revision(floor_93: None) -> None:
    con = connect(":memory:")
    write_observations(
        con,
        frame(
            obs("2000-01-01", "2000-02-20 18:00", 1.0),  # lag-dated, floored to 2000-04-03
            obs("2000-01-01", "2000-03-10 18:00", 2.0, vintage="2000-03-10"),  # revision
        ),
        NOW,
    )
    assert asof(con, "fred:TEST", date(2000, 3, 9)).empty
    mid = asof(con, "fred:TEST", date(2000, 3, 10))
    assert mid["value"].tolist() == [2.0]
    assert mid["first_available_at"].iloc[0] == pd.Timestamp("2000-03-10 18:00", tz=NY)
    late = asof(con, "fred:TEST", date(2000, 5, 1))
    assert late["value"].tolist() == [2.0]
    assert late["available_at"].iloc[0] == pd.Timestamp("2000-03-10 18:00", tz=NY)
    assert late["vintage"].iloc[0] == pd.Timestamp("2000-03-10")


def test_lag_floor_applies_only_to_its_series(
    floor_93: None, revised_series: duckdb.DuckDBPyConnection
) -> None:
    out = asof(revised_series, "fred:OTHER", date(2020, 2, 7))
    assert out["value"].tolist() == [99.0]


def test_lag_floor_and_proxy_lag_cannot_be_combined(floor_93: None) -> None:
    con = connect(":memory:")
    with pytest.raises(DataError, match="cannot be combined"):
        asof(con, "fred:TEST", date(2000, 1, 1), proxy_lag_days=1)


def test_lag_floor_of_an_empty_series_keeps_the_shape(floor_93: None) -> None:
    out = asof(connect(":memory:"), "fred:TEST", date(2000, 1, 1))
    assert out.empty
    assert list(out.columns) == ["value", "available_at", "first_available_at", "vintage"]


@st.composite
def _stored_rows(draw: st.DrawFn) -> pd.DataFrame:
    rows = []
    for period in draw(st.sets(st.integers(0, 40), min_size=1, max_size=6)):
        day = pd.Timestamp("2000-01-01") + pd.Timedelta(days=period)
        offsets = draw(st.lists(st.integers(0, 150), min_size=1, max_size=3, unique=True))
        for offset in offsets:
            vintage = draw(st.booleans())
            published = day + pd.Timedelta(days=offset)
            rows.append(
                obs(
                    str(day.date()),
                    # lag-dated rows are stamped 18:00 New York, as `ingest.stamping` does
                    f"{published.date()} {'08:30' if vintage else '18:00'}",
                    draw(st.floats(-10, 10, allow_nan=False)),
                    vintage=str(published.date()) if vintage else None,
                )
            )
    return frame(*rows)


@settings(max_examples=60, deadline=None)
@given(rows=_stored_rows(), floor=st.integers(0, 120), day=st.integers(0, 200))
def test_lag_floor_never_shows_anything_sooner_and_zero_floor_changes_nothing(
    rows: pd.DataFrame, floor: int, day: int
) -> None:
    con = connect(":memory:")
    write_observations(con, rows, NOW)
    as_of = date(2000, 1, 1) + pd.Timedelta(days=day)
    plain = asof(con, "fred:TEST", as_of)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(asof_module, "lag_floor_days", lambda _sid: floor)
        floored = asof(con, "fred:TEST", as_of)
        patch.setattr(asof_module, "lag_floor_days", lambda _sid: 0)
        zero = asof(con, "fred:TEST", as_of)
    assert set(floored.index) <= set(plain.index)
    assert (floored["first_available_at"] >= plain.loc[floored.index, "first_available_at"]).all()
    # `vintage` left out: the SQL path's arg_max skips NULL vintages and can report an older
    # row's vintage; the floored path reports the vintage of the value returned. Nothing in the
    # engine reads the column.
    columns = ["value", "available_at", "first_available_at"]
    pd.testing.assert_frame_equal(zero[columns], plain[columns])


def test_lag_floor_days_reads_the_dataset_of_a_series(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asof_module, "_configured_floors", lambda: {"fred:STATE_UR": 67})
    assert asof_module.lag_floor_days("fred:STATE_UR:AKUR") == 67
    assert asof_module.lag_floor_days("fred:STATE_UR") == 67
    assert asof_module.lag_floor_days("fred:STATE_URX") is None
    assert asof_module.lag_floor_days("fred") is None


def test_lag_floors_lists_only_flagged_datasets(tmp_path: Path) -> None:
    path = tmp_path / "lags.yaml"
    path.write_text(
        "datasets:\n"
        "  - {source: fred, dataset: A, frequency: monthly, lag_days: 70, lag_floor: true,"
        " note: x}\n"
        "  - {source: fred, dataset: B, frequency: monthly, lag_days: 50, note: x}\n",
        encoding="utf-8",
    )
    assert lag_floors(path) == {"fred:A": 70}


def test_configured_lag_floors_load_from_the_repo_config() -> None:
    floors = asof_module._configured_floors()
    assert all(days > 0 for days in floors.values())


# Surveys taken and released inside the period they are dated by: public before it ends.
WITHIN_PERIOD = {
    "fred:CEFDFSA066MSFRBPHI", "fred:GAFDFSA066MSFRBPHI", "nahb:hmi", "philly_fed:anxious_index",
    "fred:DRTSCILM", "fred:SUBLPDRCSN", "fred:DRTSCREL",
}  # fmt: skip
# Dated by the period's last day, by the game, or (BE/ME) made from the year before.
NOT_DATED_BY_THE_START = {
    "fed_fci:fci_g_1yr", "sports:super_bowl", "french:49_Industry_Portfolios_be_me",
}  # fmt: skip


def test_no_period_counts_before_it_has_ended() -> None:
    """A month's average dated by its first day and read 10 days later is look-ahead (found
    2026-12-24 in gold, copper, IPO and policy-surprise data). A new dataset must wait for its
    period to end or be named above with the reason."""
    ends_after = {"monthly": 31, "quarterly": 92, "annual": 366}
    early = {
        f"{d.source}:{d.dataset}"
        for d in load_datasets()
        if d.lag_days < ends_after.get(d.frequency, 0)
    }
    assert early == WITHIN_PERIOD | NOT_DATED_BY_THE_START


def test_a_months_gold_price_stored_under_the_old_lag_counts_only_after_the_month() -> None:
    con = connect(":memory:")
    row = obs("1980-01-01", "1980-01-11 18:00", 675.0, series="worldbank:gold")
    write_observations(con, frame(row), NOW)
    assert asof(con, "worldbank:gold", date(1980, 2, 10)).empty
    assert asof(con, "worldbank:gold", date(1980, 2, 11))["value"].tolist() == [675.0]


# --- rows kept in memory between reads --------------------------------------------------------


def test_a_write_is_seen_by_every_open_connection(tmp_path: Path) -> None:
    con = connect(tmp_path / "s.duckdb")
    other = con.cursor()
    write_observations(con, frame(obs("2020-01-01", "2020-02-07", 1.0)), NOW)
    for c in (con, other):
        assert asof(c, "fred:TEST", date(2021, 1, 1))["value"].tolist() == [1.0]
    revised = frame(obs("2020-01-01", "2020-03-07", 2.0), obs("2020-02-01", "2020-03-07", 3.0))
    write_observations(con, revised, NOW)
    for c in (con, other):
        assert asof(c, "fred:TEST", date(2021, 1, 1))["value"].tolist() == [2.0, 3.0]
        assert asof(c, "fred:TEST", date(2020, 2, 20))["value"].tolist() == [1.0]


def test_changing_a_returned_frame_does_not_change_the_next_read() -> None:
    con = connect(":memory:")
    write_observations(con, frame(obs("2020-01-01", "2020-02-07", 1.0)), NOW)
    for _ in range(3):  # the first read and the repeated ones are returned differently
        out = asof(con, "fred:TEST", date(2021, 1, 1))
        assert out["value"].tolist() == [1.0]
        assert out.index.tolist() == [pd.Timestamp("2020-01-01")]
        out.loc[:, "value"] = 9.0
        out.index = pd.DatetimeIndex(["1999-01-01"])


def test_reads_do_not_depend_on_the_order_of_dates() -> None:
    con = connect(":memory:")
    rows = [obs(f"2020-{m:02d}-01", f"2020-{m + 1:02d}-07", float(m)) for m in range(1, 9)]
    rows.append(obs("2020-01-01", "2020-06-15", 10.0, vintage="2020-06-15"))
    write_observations(con, frame(*rows), NOW)
    dates = [date(2020, m, d) for m in range(1, 12) for d in (1, 7, 15)]
    ahead = [asof(con, "fred:TEST", d) for d in dates]
    back = [asof(con, "fred:TEST", d) for d in reversed(dates)][::-1]
    for a, b in zip(ahead, back, strict=True):
        pd.testing.assert_frame_equal(a, b)
    known = [asof_module.rows_known(con, "fred:TEST", d) for d in dates]
    assert known == sorted(known)
    assert (known[0], known[-1]) == (0, 9)


def test_a_proxy_lag_reports_the_real_time_once_the_publication_is_known() -> None:
    con = connect(":memory:")
    write_observations(con, frame(obs("2020-01-01", "2020-03-01", 1.0)), NOW)
    before = asof(con, "fred:TEST", date(2020, 2, 1), proxy_lag_days=1)
    after = asof(con, "fred:TEST", date(2020, 4, 1), proxy_lag_days=1)
    proxy = pd.Timestamp("2020-01-02 18:00", tz="America/New_York")
    assert before["available_at"].tolist() == [proxy]
    assert after["available_at"].tolist() == [pd.Timestamp("2020-03-01", tz="America/New_York")]
    assert after["first_available_at"].tolist() == [proxy]


def test_a_row_without_a_vintage_does_not_hide_an_earlier_one() -> None:
    con = connect(":memory:")
    rows = frame(
        obs("2020-01-01", "2020-02-07", 1.0, vintage="2020-02-07"),
        obs("2020-01-01", "2020-03-07", 2.0),
        obs("2020-02-01", "2020-03-07", 3.0),
    )
    write_observations(con, rows, NOW)
    out = asof(con, "fred:TEST", date(2021, 1, 1))
    assert out["value"].tolist() == [2.0, 3.0]
    assert out["vintage"].iloc[0] == pd.Timestamp("2020-02-07")
    assert pd.isna(out["vintage"].iloc[1])
