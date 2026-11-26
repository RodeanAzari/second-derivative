"""Data-health checks and the readiness report, on small synthetic stores."""

from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from second_derivative import cli
from second_derivative.conventions.calendar import NEW_YORK, trading_days
from second_derivative.ingest.config import DatasetConfig, load_datasets
from second_derivative.ingest.health import check_series, series_ids
from second_derivative.ingest.readiness import build_report, ohlc_reliable_from
from second_derivative.ingest.stamping import published_at
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect

INGESTED = datetime(2026, 11, 15, 12, tzinfo=NEW_YORK)


@pytest.fixture
def con() -> Iterator[duckdb.DuckDBPyConnection]:
    connection = connect(":memory:")
    yield connection
    connection.close()


def cfg(source: str, dataset: str, frequency: str, lag: int = 0) -> DatasetConfig:
    return DatasetConfig.model_validate(
        {"source": source, "dataset": dataset, "frequency": frequency, "lag_days": lag, "note": "t"}
    )


def put(
    con: duckdb.DuckDBPyConnection,
    series_id: str,
    periods: list[date],
    lag: int = 0,
    vintages: list[date] | None = None,
    value: float = 1.0,
) -> None:
    """Store one row per period, published at period + lag, or on the given vintage dates."""
    rows = []
    for i, period in enumerate(periods):
        published = vintages[i] if vintages else period + pd.Timedelta(days=lag)
        rows.append(
            {
                "series_id": series_id,
                "period_date": pd.Timestamp(period),
                "available_at": pd.Timestamp(published_at(published)),
                "value": value + i,
                "vintage": pd.Timestamp(vintages[i]) if vintages else pd.NaT,
                "source": series_id.split(":")[0],
            }
        )
    write_observations(con, pd.DataFrame(rows), INGESTED)


def test_daily_gaps_are_counted_against_the_nyse_calendar(con: duckdb.DuckDBPyConnection) -> None:
    days = trading_days(date(2026, 11, 2), date(2026, 11, 13))
    kept = [d for d in days if d != date(2026, 11, 6)] + [date(2026, 11, 7)]  # Fri out, Sat in
    put(con, "cboe:X", sorted(kept))
    h = check_series(con, "cboe:X", cfg("cboe", "X", "daily"), date(2026, 11, 14))
    assert (h.missing_periods, h.extra_periods) == (1, 1)
    assert h.problems == []


def test_weekly_and_monthly_gaps(con: duckdb.DuckDBPyConnection) -> None:
    weeks = [date(2026, 9, 5), date(2026, 9, 12), date(2026, 9, 26), date(2026, 10, 3)]
    put(con, "fred:W", weeks, lag=5)
    h = check_series(con, "fred:W", cfg("fred", "W", "weekly", 5), date(2026, 10, 10))
    assert h.missing_periods == 1
    months = [date(2026, 1, 1), date(2026, 2, 1), date(2026, 5, 1)]
    put(con, "fred:M", months, lag=35)
    h = check_series(con, "fred:M", cfg("fred", "M", "monthly", 35), date(2026, 6, 20))
    assert h.missing_periods == 2
    quarters = [date(2025, 1, 1), date(2025, 4, 1), date(2025, 10, 1), date(2026, 1, 1)]
    put(con, "fred:Q", quarters, lag=125)
    h = check_series(con, "fred:Q", cfg("fred", "Q", "quarterly", 125), date(2026, 6, 20))
    assert h.missing_periods == 1
    assert h.problems == []  # 46 days since the last release: not stale for a quarterly series
    q = cfg("fred", "Q", "quarterly", 125)  # last release 2026-05-06; the limit is 276 days
    assert check_series(con, "fred:Q", q, date(2027, 2, 6)).problems == []
    assert check_series(con, "fred:Q", q, date(2027, 2, 7)).problems == ["stale (277 days)"]
    years = [date(2020, 1, 1), date(2021, 1, 1), date(2023, 1, 1)]
    put(con, "goyal:A", years, lag=455)
    a = cfg("goyal", "A", "annual", 455)  # last release 2024-03-31; the limit is 730 days
    h = check_series(con, "goyal:A", a, date(2026, 3, 31))
    assert (h.missing_periods, h.problems) == (1, [])
    assert check_series(con, "goyal:A", a, date(2026, 4, 1)).problems == ["stale (731 days)"]


def test_staleness_is_counted_from_first_publication(con: duckdb.DuckDBPyConnection) -> None:
    put(con, "cboe:S", [date(2026, 11, 2)])
    spec = cfg("cboe", "S", "daily")
    assert check_series(con, "cboe:S", spec, date(2026, 11, 9)).problems == []  # 7 days: ok
    stale = check_series(con, "cboe:S", spec, date(2026, 11, 10)).problems
    assert stale == ["stale (8 days)"]


def test_age_limit_follows_how_often_the_source_publishes(
    con: duckdb.DuckDBPyConnection,
) -> None:
    # Ken French's daily returns come out once a month: 40 days old is normal, 94 is not.
    put(con, "french:D", [date(2026, 9, 30)])
    monthly = DatasetConfig.model_validate(
        {"source": "french", "dataset": "D", "frequency": "daily", "lag_days": 0,
         "note": "t", "releases": "monthly"}
    )  # fmt: skip
    assert monthly.release == "monthly"
    assert cfg("french", "D", "daily").release == "daily"
    assert check_series(con, "french:D", monthly, date(2026, 11, 9)).problems == []
    assert check_series(con, "french:D", monthly, date(2027, 1, 2)).problems == ["stale (94 days)"]
    assert check_series(con, "french:D", cfg("french", "D", "daily"), date(2026, 11, 9)).problems


def test_an_ended_series_is_never_stale_but_still_needs_data(
    con: duckdb.DuckDBPyConnection,
) -> None:
    ended = DatasetConfig.model_validate(
        {"source": "fred", "dataset": "CP3M", "frequency": "monthly", "lag_days": 35,
         "note": "t", "releases": "ended"}
    )  # fmt: skip
    assert check_series(con, "fred:CP3M", ended, date(2026, 1, 1)).problems == ["no data"]
    put(con, "fred:CP3M", [date(1997, 8, 1)], lag=35)
    assert check_series(con, "fred:CP3M", ended, date(2026, 11, 26)).problems == []


def test_configured_release_cadences_are_valid() -> None:
    with pytest.raises(ValueError, match="releases"):
        DatasetConfig.model_validate(
            {"source": "fred", "dataset": "X", "frequency": "daily", "lag_days": 0, "note": "t",
             "releases": "hourly"}
        )  # fmt: skip
    ended = {d.dataset for d in load_datasets() if d.release == "ended"}
    assert {"CP3M", "margin_debt_nyse"} <= ended
    assert "BAA10Y" not in ended


def test_lag_shorter_than_real_vintage_delays_is_flagged(con: duckdb.DuckDBPyConnection) -> None:
    periods = [date(2025, m, 1) for m in range(1, 13)]
    vintages = [p + pd.Timedelta(days=45) for p in periods]
    put(con, "fred:CPI", periods, vintages=vintages)
    too_short = check_series(con, "fred:CPI", cfg("fred", "CPI", "monthly", 30), date(2026, 1, 20))
    assert too_short.vintage_periods == 12
    assert too_short.delay_median_days == pytest.approx(45)
    assert any("below observed first-release delay" in p for p in too_short.problems)
    enough = check_series(con, "fred:CPI", cfg("fred", "CPI", "monthly", 50), date(2026, 1, 20))
    assert enough.problems == []


def test_revised_periods_counted(con: duckdb.DuckDBPyConnection) -> None:
    put(con, "fed_ebp:ebp", [date(2026, 1, 1)], lag=40)
    put(con, "fed_ebp:ebp", [date(2026, 1, 1)], vintages=[date(2026, 6, 1)], value=2.0)
    h = check_series(con, "fed_ebp:ebp", cfg("fed_ebp", "ebp", "monthly", 40), date(2026, 6, 2))
    assert (h.rows, h.periods, h.revised_periods) == (2, 1, 1)
    assert h.vintage_periods == 0  # its first publication came from the lag


def test_no_data(con: duckdb.DuckDBPyConnection) -> None:
    h = check_series(con, "fred:NONE", cfg("fred", "NONE", "daily"), date(2026, 1, 1))
    assert h.problems == ["no data"]
    assert series_ids(con, cfg("french", "D", "daily")) == ["french:D"]


def test_series_ids_find_every_field_of_a_dataset(con: duckdb.DuckDBPyConnection) -> None:
    put(con, "yahoo:^GSPC:close", [date(2026, 11, 2)])
    put(con, "yahoo:^GSPC:open", [date(2026, 11, 2)])
    put(con, "yahoo:^GSPCX:close", [date(2026, 11, 2)])  # another ticker, not a field
    assert series_ids(con, cfg("yahoo", "^GSPC", "daily")) == [
        "yahoo:^GSPC:close",
        "yahoo:^GSPC:open",
    ]


def test_ohlc_reliable_from(con: duckdb.DuckDBPyConnection) -> None:
    flat = trading_days(date(1960, 1, 4), date(1960, 12, 30))
    real = trading_days(date(1961, 1, 3), date(1962, 12, 31))
    put(con, "yahoo:^GSPC:low", flat + real, value=1.0)
    rows = [(d, 1.0 + i) for i, d in enumerate(flat)] + [(d, 1e6 + i) for i, d in enumerate(real)]
    put_values = pd.DataFrame(
        {
            "series_id": "yahoo:^GSPC:high",
            "period_date": [pd.Timestamp(d) for d, _ in rows],
            "available_at": [pd.Timestamp(published_at(d)) for d, _ in rows],
            "value": [v for _, v in rows],
            "vintage": pd.NaT,
            "source": "yahoo",
        }
    )
    write_observations(con, put_values, INGESTED)
    # 'low' = 1.0 + i on the same days, so high == low through 1960 and high > low after.
    assert ohlc_reliable_from(con, "^GSPC").startswith("1961")
    assert ohlc_reliable_from(con, "^IXIC") == "no data"


def test_report_reproduces_the_spec_table(con: duckdb.DuckDBPyConnection) -> None:
    put(con, "cboe:VIX", trading_days(date(2026, 11, 2), date(2026, 11, 13)))
    datasets = load_datasets()
    text = build_report(con, datasets, date(2026, 11, 14), INGESTED)
    assert text.startswith("# Data readiness")
    assert "Do not edit by hand." in text
    assert "| VIX, VIX3M | `cboe:VIX`: 2026-11-02 to 2026-11-13, 10 periods" in text
    assert "`fred:CPIAUCSL`: **no data**" in text
    assert "| AAII survey | not ingested |" in text
    assert "| Margin debt | `finra:margin_debt`: **no data**" in text
    assert "`french:49_Industry_Portfolios_daily:*`" in text
    # One row per configured dataset in the detail table.
    detail = text.split("## Every dataset")[1].split("## Raw downloads")[0]
    rows = [line for line in detail.splitlines() if line.startswith("| `")]
    assert len(rows) == len(datasets)


# --- CLI -------------------------------------------------------------------------------------


def test_cli_ingest_with_no_matching_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert cli.main(["ingest", "--source", "nope"]) == 2


def test_cli_report_writes_the_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    target = tmp_path / "reports" / "data_readiness.md"
    monkeypatch.setattr(cli, "READINESS_REPORT", target)
    assert cli.main(["report", "data-readiness"]) == 0
    assert "## The spec §11 readiness table, measured" in target.read_text(encoding="utf-8")


def test_an_every_day_series_counts_calendar_gaps_back_to_before_the_nyse_calendar(
    con: duckdb.DuckDBPyConnection,
) -> None:
    # Weather is recorded every day from 1869, before the NYSE calendar (1885) begins:
    # weekends are expected values, not extra ones, and only skipped days are missing.
    days = [d.date() for d in pd.date_range("1869-01-01", "1869-01-31", freq="D")]
    kept = [d for d in days if d not in (date(1869, 1, 9), date(1869, 1, 20))]
    put(con, "noaa:T", kept, lag=2)
    every = DatasetConfig.model_validate(
        {"source": "noaa", "dataset": "T", "frequency": "daily", "lag_days": 2, "note": "t",
         "calendar": "every_day"}
    )  # fmt: skip
    h = check_series(con, "noaa:T", every, date(1869, 2, 5))
    assert (h.missing_periods, h.extra_periods) == (2, 0)
    # The NYSE rule refuses dates the trading calendar does not cover, loudly.
    with pytest.raises(ValueError, match="dates must lie within"):
        check_series(con, "noaa:T", cfg("noaa", "T", "daily", 2), date(1869, 2, 5))


def test_every_day_is_only_for_daily_datasets() -> None:
    with pytest.raises(ValueError, match="daily datasets only"):
        DatasetConfig.model_validate(
            {"source": "fred", "dataset": "M", "frequency": "monthly", "lag_days": 1,
             "note": "t", "calendar": "every_day"}
        )  # fmt: skip
    every = {f"{d.source}:{d.dataset}" for d in load_datasets() if d.calendar == "every_day"}
    assert every == {"fred:DFF", "gfz:Ap", "frbsf:news_sentiment", "noaa:central_park_tmean"}
