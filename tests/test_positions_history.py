"""Holding histories and factors (phase 3c-ii step 3).

What must hold (spec/09c, CLAUDE.md §2 rules 1 and 6, §15b): an IBKR symbol and listing
exchange give the right Yahoo ticker and country; each stock or ETF gets its market factor
(TSX for Canadian listings) and sector factor, with the owner's override first; total return
is close plus the ex-date dividend over the previous close, over a gap when a day is missing;
a split re-download changes the history only from the time it was downloaded; USD returns
become CAD returns through the day's USD/CAD rate, never a stale one; nothing computed as of a
date changes when later data arrive; and the private store, its raw files and the mapping are
encrypted, name no ticker on disk, and go with `positions delete`. Tickers here are made up.
"""

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from cryptography.fernet import Fernet
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative import cli
from second_derivative.conventions.calendar import asof_cutoff
from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest import files, jobs
from second_derivative.ingest.raw import Download
from second_derivative.positions import history, vault
from second_derivative.positions.model import Account, Position, Snapshot
from second_derivative.store.asof import lag_floor_days, write_observations
from second_derivative.store.schema import connect

SECRET = vault.new_key()
HEADER = "Date,Open,High,Low,Close,Adj Close,Volume,Dividends,Stock Splits\n"


def csv(rows: Sequence[Sequence[object]]) -> bytes:
    """Yahoo CSV (as yfinance writes it with actions) from (date, close, dividend[, split]);
    closes and dividends as Yahoo gives them, adjusted for every later split."""
    body = "".join(f"{r[0]},{r[1]},{r[1]},{r[1]},{r[1]},{r[1]},1000,{r[2]},"
                   f"{r[3] if len(r) > 3 else 0.0}\n" for r in rows)  # fmt: skip
    return (HEADER + body).encode()


def ingest(con: duckdb.DuckDBPyConnection, data_dir: Path, ticker: str, content: bytes,
           at: datetime, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setattr(files, "fetch_yahoo", lambda t, actions=False: Download(
        "yahoo", f"{t}.csv", f"https://example.test/{t}", content))  # fmt: skip
    ctx = jobs.Context(con, data_dir, None, at, seal=vault.seal(SECRET),  # type: ignore[arg-type]  # no HTTP here
                       yahoo_actions=True)  # fmt: skip
    jobs.run_dataset(ctx, history.price_datasets([ticker])[0], {})


@pytest.mark.parametrize(
    ("symbol", "exchange", "expected"),
    [
        ("AAPLQ", "NASDAQ", ("AAPLQ", "US")),
        ("BRK B", "NYSE", ("BRK-B", "US")),
        ("SPYQ", "ARCA", ("SPYQ", "US")),
        ("RCI.B", "TSE", ("RCI-B.TO", "CA")),
        ("ABCQ", "VENTURE", ("ABCQ.V", "CA")),
        ("ABCQ", None, (None, None)),
        ("ABCQ", "SEHK", (None, None)),
    ],
)
def test_ibkr_symbols_map_to_yahoo_tickers(
    symbol: str, exchange: str | None, expected: tuple[str | None, str | None]
) -> None:
    assert history.yahoo_symbol(symbol, exchange) == expected


def position(symbol: str, exchange: str | None, sub: str | None = None, category: str = "STK",
             currency: str = "USD", account: str = "a1") -> Position:  # fmt: skip
    return Position(account, symbol, category, sub, exchange, currency, 10.0, 1.0, 5.0, 50.0, 1.0)


def snapshot(*positions: Position) -> Snapshot:
    return Snapshot(date(2026, 12, 15), datetime(2026, 12, 16, 9, 0),
                    (Account("a1", "CAD", "Individual", 1.0),), positions, ())  # fmt: skip


def test_each_holding_gets_its_market_and_sector_factor_with_overrides_first() -> None:
    snap = snapshot(
        position("TECHQ", "NASDAQ"),
        position("TECHQ", "NASDAQ", account="a2"),  # same holding in a second account
        position("ETFQ", "ARCA", sub="ETF"),
        position("BANKQ", "TSE", currency="CAD"),
        position("ODDQ", None),
        position("TECHQ 270115C00100000", None, category="OPT"),
    )
    mapping = history.Mapping(yahoo={"ODDQ": "ODDQ.NE"}, sector={"BANKQ": "XLF"},
                              yahoo_sector={"TECHQ": "XLK"})  # fmt: skip
    got = {h.symbol: h for h in history.holdings(snap, mapping)}
    assert sorted(got) == ["BANKQ", "ETFQ", "ODDQ", "TECHQ"]  # options later; one row per holding
    assert (got["TECHQ"].market, got["TECHQ"].sector, got["TECHQ"].sector_source) == (
        "sp500", "XLK", "yahoo")  # fmt: skip
    assert (got["ETFQ"].asset_class, got["ETFQ"].sector, got["ETFQ"].sector_source) == (
        "etf", None, "etf")  # fmt: skip
    assert (got["BANKQ"].yahoo, got["BANKQ"].country, got["BANKQ"].market) == (
        "BANKQ.TO", "CA", "tsx")  # fmt: skip
    assert (got["BANKQ"].sector, got["BANKQ"].sector_source) == ("XLF", "override")
    assert (got["ODDQ"].yahoo, got["ODDQ"].country, got["ODDQ"].market) == (
        "ODDQ.NE", "CA", "tsx")  # fmt: skip
    assert got["ODDQ"].sector_source == "unknown"


def test_yahoo_sector_names_map_to_spdr_etfs() -> None:
    assert history.sector_etf("Technology") == "XLK"
    assert history.sector_etf("Financial Services") == "XLF"
    assert history.sector_etf("Shell Companies") is None
    assert history.sector_etf(None) is None
    assert len(set(history.SECTOR_ETFS.values())) == 11


def test_mapping_round_trip_is_encrypted(tmp_path: Path) -> None:
    assert history.load_mapping(tmp_path, SECRET) == history.Mapping({}, {}, {})
    mapping = history.Mapping({"ODDQ": "ODDQ.NE"}, {"BANKQ": "XLF", "ETFQ": None},
                              {"TECHQ": "XLK", "NOSECQ": None})  # fmt: skip
    history.save_mapping(mapping, tmp_path, SECRET)
    path = vault.folder(tmp_path) / history.MAPPING_FILE
    assert b"ODDQ" not in path.read_bytes()
    assert history.load_mapping(tmp_path, SECRET) == mapping
    assert vault.snapshots(tmp_path) == []  # not mistaken for a snapshot
    vault.write_record(path, {"sector": {"BANKQ": 3}}, SECRET)
    with pytest.raises(DataError, match="not a table"):
        history.load_mapping(tmp_path, SECRET)


def test_the_private_store_is_encrypted_and_needs_its_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    con = history.connect(tmp_path, SECRET)
    at = datetime(2026, 12, 10, 23, 0, tzinfo=UTC)
    ingest(con, history.folder(tmp_path), "SECRETQ", csv([("2026-12-08", 10.0, 0.0),
                                                          ("2026-12-09", 11.0, 0.0)]), at,
           monkeypatch)  # fmt: skip
    con.close()
    for f in history.folder(tmp_path).rglob("*"):
        if f.is_file():
            assert "SECRETQ" not in f.name
            assert b"SECRETQ" not in f.read_bytes()
    raw = list(history.folder(tmp_path).rglob("*.enc"))
    assert len(raw) == 1  # the raw download, sealed
    sealed = raw[0].read_bytes()
    assert not sealed.startswith(b"Date")
    assert Fernet(SECRET.encode()).decrypt(sealed) == csv(
        [("2026-12-08", 10.0, 0.0), ("2026-12-09", 11.0, 0.0)])  # fmt: skip
    with pytest.raises(ConfigError, match="cannot open"):
        history.connect(tmp_path, vault.new_key())
    con = history.connect(tmp_path, SECRET)
    ingest(con, history.folder(tmp_path), "SECRETQ", csv([("2026-12-08", 10.0, 0.0),
                                                          ("2026-12-09", 11.0, 0.0)]),
           datetime(2026, 12, 11, 23, 0, tzinfo=UTC), monkeypatch)  # fmt: skip
    assert len(list(history.folder(tmp_path).rglob("*.enc"))) == 1  # same file: not stored twice
    assert history.total_return(con, "SECRETQ", date(2026, 12, 11)).tolist() == pytest.approx(
        [0.1])  # fmt: skip
    con.close()
    assert vault.delete_all(tmp_path) >= 2
    assert not history.folder(tmp_path).exists()


@pytest.fixture
def store(tmp_path: Path) -> duckdb.DuckDBPyConnection:
    return history.connect(tmp_path, SECRET)


def test_total_return_adds_the_ex_date_dividend_and_spans_a_missing_day(
    store: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [("2026-12-01", 100.0, 0.0), ("2026-12-02", 102.0, 0.0), ("2026-12-03", 101.0, 1.0),
            # 2026-12-04 missing from the source
            ("2026-12-07", 99.0, 0.0)]  # fmt: skip
    ingest(store, tmp_path, "DIVQ", csv(rows), datetime(2026, 12, 8, 23, 0, tzinfo=UTC),
           monkeypatch)  # fmt: skip
    got = history.total_return(store, "DIVQ", date(2026, 12, 8))
    assert [d.strftime("%Y-%m-%d") for d in got.index] == ["2026-12-02", "2026-12-03", "2026-12-07"]
    assert got.tolist() == pytest.approx([102 / 100 - 1, (101 + 1) / 102 - 1, 99 / 101 - 1])
    assert history.total_return(store, "DIVQ", date(2026, 12, 2)).tolist() == pytest.approx(
        [0.02])  # fmt: skip
    with pytest.raises(DataError, match="no prices"):
        history.total_return(store, "NONEQ", date(2026, 12, 8))


def test_a_split_rewrites_history_only_from_its_download(
    store: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = [("2026-12-01", 100.0, 0.0), ("2026-12-02", 104.0, 0.0)]
    ingest(store, tmp_path, "SPLQ", csv(before), datetime(2026, 12, 2, 23, 30, tzinfo=UTC),
           monkeypatch)  # fmt: skip
    # 2-for-1 on 2026-12-03: Yahoo halves every earlier close. Downloaded at 18:30 New York
    # time on 12-04, after that day's 18:00 cutoff: as of 12-04 the new days count but the
    # download itself does not yet, the case where adjusted closes gave a fake -49% day.
    after = [("2026-12-01", 50.0, 0.0), ("2026-12-02", 52.0, 0.0), ("2026-12-03", 53.04, 0.0, 2.0)]
    ingest(store, tmp_path, "SPLQ", csv(after), datetime(2026, 12, 4, 23, 30, tzinfo=UTC),
           monkeypatch)  # fmt: skip
    assert history.total_return(store, "SPLQ", date(2026, 12, 2)).tolist() == pytest.approx(
        [0.04])  # fmt: skip
    # after the re-download: no fake -50% day, the split-day return is real
    assert history.total_return(store, "SPLQ", date(2026, 12, 4)).tolist() == pytest.approx(
        [0.04, 0.02])  # fmt: skip
    assert history.total_return(store, "SPLQ", date(2026, 12, 7)).tolist() == pytest.approx(
        [0.04, 0.02])  # fmt: skip
    stored = store.execute(
        "SELECT count(*) FROM observations WHERE series_id = 'yahoo:SPLQ:close_unadjusted'"
    ).fetchone()
    assert stored == (3,)  # the split rewrote nothing


def test_usd_returns_become_cad_returns_through_the_days_rate() -> None:
    days = pd.DatetimeIndex(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"])
    returns = pd.Series([0.01, 0.02, -0.01, 0.0], index=days, name="USQ")
    rate = pd.Series([1.30, 1.32, 1.32], index=pd.DatetimeIndex(
        ["2026-11-30", "2026-12-01", "2026-12-03"]))  # fmt: skip
    got = history.in_cad(returns, "USD", rate)
    assert got.name == "USQ"
    # 12-01 has no rate on its start day in the series, so it is dropped; 12-02 carries 12-01's
    assert [d.strftime("%Y-%m-%d") for d in got.index] == ["2026-12-02", "2026-12-03", "2026-12-04"]
    assert got.tolist() == pytest.approx([0.02, -0.01, 0.0])
    moving = pd.Series([1.30, 1.3260, 1.2994], index=days[:3])
    got = history.in_cad(returns.iloc[:3], "USD", moving)
    assert got.tolist() == pytest.approx([1.02 * 1.3260 / 1.30 - 1, 0.99 * 1.2994 / 1.3260 - 1])
    assert history.in_cad(returns, "CAD", rate) is returns
    with pytest.raises(DataError, match="EUR"):
        history.in_cad(returns, "EUR", rate)


def test_a_stale_fx_rate_is_not_carried_forward() -> None:
    days = pd.DatetimeIndex(["2026-11-02", "2026-11-03", "2026-11-20", "2026-11-23"])
    returns = pd.Series([0.0, 0.01, 0.01, 0.01], index=days)
    rate = pd.Series([1.30, 1.31, 1.35], index=pd.DatetimeIndex(
        ["2026-11-02", "2026-11-03", "2026-11-23"]))  # fmt: skip
    got = history.in_cad(returns, "USD", rate)
    # 11-20 is 17 days after the last rate: no rate, so neither 11-20 nor 11-23 has both ends
    assert [d.strftime("%Y-%m-%d") for d in got.index] == ["2026-11-03"]


TIMES = [datetime(2026, 12, d, 23, 30, tzinfo=UTC) for d in (2, 4, 9)]
DOWNLOADS: list[list[tuple[object, ...]]] = [
    [("2026-12-01", 100.0, 0.0), ("2026-12-02", 104.0, 0.0)],
    [("2026-12-01", 50.0, 0.0), ("2026-12-02", 52.0, 0.0), ("2026-12-03", 53.04, 0.5, 2.0),
     ("2026-12-04", 52.0, 0.0)],
    [("2026-12-01", 50.0, 0.0), ("2026-12-02", 52.0, 0.0), ("2026-12-03", 53.04, 0.5, 2.0),
     ("2026-12-04", 52.1, 0.0), ("2026-12-08", 51.0, 0.0), ("2026-12-09", 51.5, 0.0)],
]  # fmt: skip


@pytest.fixture(scope="module")
def full_store(tmp_path_factory: pytest.TempPathFactory) -> duckdb.DuckDBPyConnection:
    tmp = tmp_path_factory.mktemp("full")
    con = history.connect(tmp, SECRET)
    patch = pytest.MonkeyPatch()
    for rows, at in zip(DOWNLOADS, TIMES, strict=True):
        ingest(con, tmp, "LAQ", csv(rows), at, patch)
    patch.undo()
    return con


@settings(max_examples=25, deadline=None)
@given(day=st.integers(min_value=1, max_value=12))
def test_no_look_ahead_later_data_never_changes_a_past_total_return(
    full_store: duckdb.DuckDBPyConnection, day: int
) -> None:
    """CLAUDE.md §2 rule 1: a store cut at the as-of time gives the same answer."""
    as_of = date(2026, 12, day)
    rows = full_store.execute("SELECT * FROM observations").df()
    known = rows[pd.to_datetime(rows["available_at"]) <= asof_cutoff(as_of).astimezone(UTC)
                 .replace(tzinfo=None)]  # fmt: skip
    cut = connect(":memory:")
    frame = known[["series_id", "period_date", "available_at", "value", "vintage", "source"]].copy()
    frame["available_at"] = pd.to_datetime(frame["available_at"]).dt.tz_localize("UTC")
    write_observations(cut, frame, datetime(2026, 12, 31, tzinfo=UTC))
    try:
        full = history.total_return(full_store, "LAQ", as_of)
    except DataError:
        with pytest.raises(DataError):
            history.total_return(cut, "LAQ", as_of)
        return
    pd.testing.assert_series_equal(full, history.total_return(cut, "LAQ", as_of))


def test_factor_series_reads_each_factor_from_its_store(
    store: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    market = connect(":memory:")
    at = datetime(2026, 12, 5, tzinfo=UTC)
    frame = pd.DataFrame({
        "series_id": [history.UST10] * 3 + [history.BAA_SPREAD] * 2,
        "period_date": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03",
                                       "2026-12-01", "2026-12-02"]),
        "available_at": pd.Timestamp("2026-12-04", tz="UTC"),
        "value": [4.00, 4.10, 4.05, 1.80, 1.75],
        "vintage": pd.NaT, "source": "fred",
    })  # fmt: skip
    write_observations(market, frame, at)
    tsx = csv([("2026-12-01", 40.0, 0.0), ("2026-12-02", 40.4, 0.0)])
    ingest(store, tmp_path, history.TSX, tsx, at, monkeypatch)
    sp = pd.Series([0.01], index=pd.DatetimeIndex(["2026-12-02"]))
    got = history.factor_series(market, store, date(2026, 12, 4), lambda con, d: sp)
    assert got["sp500"].tolist() == [0.01]
    assert got[history.TSX].tolist() == pytest.approx([0.01])
    assert got["XLK"].empty  # not downloaded
    assert got["ust10_change"].tolist() == pytest.approx([0.10, -0.05])
    assert got["baa_spread_change"].tolist() == pytest.approx([-0.05])
    assert got["usdcad"].empty


def test_cli_factors_update_downloads_and_lists_without_logging_tickers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lag_floor_days("fred:DGS10")  # caches config/ (a relative path) before the chdir
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("POSITIONS_KEY", SECRET)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    vault.save(snapshot(position("TECHQ", "NASDAQ"), position("ETFQ", "ARCA", sub="ETF"),
                        position("ODDQ", None)), data, SECRET)  # fmt: skip
    content = csv([("2026-12-01", 10.0, 0.0), ("2026-12-02", 10.5, 0.1)])
    fetched: list[tuple[str, bool]] = []

    def fake_fetch(ticker: str, actions: bool = False) -> Download:
        fetched.append((ticker, actions))
        if ticker == "XLC":
            raise DataError(f"yahoo:{ticker}: no data returned")
        return Download("yahoo", f"{ticker}.csv", f"https://example.test/{ticker}", content)

    monkeypatch.setattr(files, "fetch_yahoo", fake_fetch)
    monkeypatch.setattr(history, "lookup_sector", lambda y: "XLK" if y == "TECHQ" else None)
    assert cli.main(["positions", "factors", "--update"]) == 0
    out = capsys.readouterr().out
    assert {t for t, _ in fetched} == {"TECHQ", "ETFQ", *history.FACTOR_TICKERS}
    assert all(actions for _, actions in fetched)  # dividends requested
    assert "could not download XLC" in out
    assert "USD/CAD not downloaded" in out
    techq = next(ln for ln in out.splitlines() if ln.strip().startswith("TECHQ"))
    assert "sector XLK  (yahoo)" in techq
    assert "2026-12-01 to 2026-12-02 (2 days)" in techq
    assert "ODDQ" in out
    assert "set one with `sd positions map" in out
    logs = [ln for ln in out.splitlines() if ln.startswith("{")]
    assert any("positions histories updated" in ln for ln in logs)
    for ln in logs:
        for private in ("TECHQ", "ETFQ", "ODDQ", "XLK"):
            assert private not in ln
    assert json.loads(next(ln for ln in logs if "updated" in ln))["failed"] == 1

    assert cli.main(["positions", "map", "ODDQ", "--yahoo", "ODDQ.NE", "--sector", "xlf"]) == 0
    assert cli.main(["positions", "map", "ODDQ", "--sector", "XLZ"]) == 2
    assert cli.main(["positions", "map", "ODDQ"]) == 2
    capsys.readouterr()
    assert cli.main(["positions", "factors"]) == 0
    oddq = next(ln for ln in capsys.readouterr().out.splitlines() if ln.strip().startswith("ODDQ"))
    assert "ODDQ.NE" in oddq
    assert "sector XLF  (override)" in oddq
    assert cli.main(["positions", "delete", "--yes"]) == 0
    assert not vault.folder(data).exists()
