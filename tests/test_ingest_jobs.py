"""Jobs end to end with fake downloads: idempotent, raw files kept once, failures isolated."""

import json
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pytest
import requests

from second_derivative.conventions.calendar import NEW_YORK
from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest import academic, files, fred, http, jobs
from second_derivative.ingest.config import DatasetConfig, load_datasets
from second_derivative.ingest.raw import Download, save_raw
from second_derivative.store.asof import asof
from second_derivative.store.schema import connect

VIX_CSV = b"DATE,OPEN,HIGH,LOW,CLOSE\n11/12/2026,1,1,1,18.0\n11/13/2026,1,1,1,19.3\n"
EBP_CSV = b"date,gz_spread,ebp,est_prob\n2026-08-01,1.0,-0.3,0.1\n2026-09-01,1.1,-0.2,0.2\n"
NOW = datetime(2026, 11, 15, 12, 0, tzinfo=NEW_YORK)


def cfg(source: str, dataset: str, lag: int = 0, frequency: str = "daily") -> DatasetConfig:
    return DatasetConfig.model_validate(
        {"source": source, "dataset": dataset, "frequency": frequency, "lag_days": lag, "note": "t"}
    )


@pytest.fixture
def con() -> Iterator[duckdb.DuckDBPyConnection]:
    connection = connect(":memory:")
    yield connection
    connection.close()


def context(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, at: datetime = NOW, key: str = ""
) -> jobs.Context:
    return jobs.Context(con, tmp_path, requests.Session(), at, key)


def raw_count(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute("SELECT count(*) FROM raw_downloads").fetchone()
    return int(row[0]) if row else 0


@pytest.fixture
def fake_cboe(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def fetch(_session: requests.Session, dataset: str) -> Download:
        calls.append(dataset)
        if dataset == "BROKEN":
            raise DataError("download failed: https://example.invalid: HTTP 403")
        return Download("cboe", f"{dataset}_History.csv", f"https://x/{dataset}", VIX_CSV)

    monkeypatch.setattr(files, "fetch_cboe", fetch)
    return calls


def test_run_is_idempotent_and_keeps_raw_once(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, fake_cboe: list[str]
) -> None:
    first = jobs.run(context(con, tmp_path), [cfg("cboe", "VIX")])
    assert first[0].error is None
    assert first[0].rows_written == 2
    second = jobs.run(context(con, tmp_path, NOW.replace(hour=13)), [cfg("cboe", "VIX")])
    assert second[0].rows_written == 0
    assert raw_count(con) == 1
    assert len(list((tmp_path / "raw" / "cboe").iterdir())) == 1
    assert asof(con, "cboe:VIX", date(2026, 11, 13))["value"].iloc[-1] == pytest.approx(19.3)


def test_one_failed_dataset_does_not_stop_the_others(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, fake_cboe: list[str]
) -> None:
    results = jobs.run(context(con, tmp_path), [cfg("cboe", "BROKEN"), cfg("cboe", "VIX")])
    assert results[0].error is not None
    assert "403" in results[0].error
    assert results[1].error is None
    assert results[1].rows_written == 2


def test_one_file_with_several_datasets_is_downloaded_once(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def fetch(_session: requests.Session) -> Download:
        calls.append(1)
        return Download("fed_ebp", "ebp_csv.csv", files.EBP_URL, EBP_CSV)

    monkeypatch.setattr(files, "fetch_ebp", fetch)
    datasets = [cfg("fed_ebp", n, 40, "monthly") for n in ("ebp", "gz_spread", "est_prob")]
    results = jobs.run(context(con, tmp_path), datasets)
    assert [r.rows_written for r in results] == [2, 2, 2]
    assert calls == [1]
    # 2026-09-01 + 40 days = 2026-10-11: not visible on the 10th.
    assert asof(con, "fed_ebp:ebp", date(2026, 10, 10)).index[-1].month == 8
    assert asof(con, "fed_ebp:ebp", date(2026, 10, 11)).index[-1].month == 9


def test_unknown_dataset_of_a_shared_file_is_an_error(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        files, "fetch_ebp", lambda _s: Download("fed_ebp", "ebp_csv.csv", "https://x", EBP_CSV)
    )
    results = jobs.run(context(con, tmp_path), [cfg("fed_ebp", "nope", 40, "monthly")])
    assert results[0].error is not None
    assert "not in the downloaded file" in results[0].error


GSW_CSV = (
    b"preamble\n\nDate,BETA0,BETA1,BETA2,BETA3,TAU1,TAU2\n"
    b"2026-11-12,4.0,0.5,0.1,0.2,1.5,9.0\n2026-11-13,4.1,0.5,0.1,0.0,1.5,-999.99\n"
)


def test_a_research_file_dataset_writes_all_its_member_series_once(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def fetch(_session: requests.Session) -> list[Download]:
        calls.append(1)
        return [Download("fed_gsw", "feds200628.csv", academic.GSW_URL, GSW_CSV)]

    monkeypatch.setitem(academic.SOURCES, "fed_gsw", (fetch, academic.parse_gsw))
    results = jobs.run(
        context(con, tmp_path),
        [cfg("fed_gsw", "feds200628"), cfg("fed_gsw", "feds2006"), cfg("fed_gsw", "feds200628")],
    )
    assert calls == [1]
    assert results[0].series == 6
    assert results[0].rows_written == 11  # TAU2 is missing on the Nelson-Siegel day
    assert results[1].error is not None  # a prefix of the dataset name is not a member
    assert "not in the downloaded file" in results[1].error
    assert results[2].rows_written == 0  # idempotent
    assert raw_count(con) == 1
    tau2 = asof(con, "fed_gsw:feds200628:TAU2", date(2026, 11, 14))
    assert list(tau2["value"]) == [9.0]


# --- FRED ------------------------------------------------------------------------------------


def fake_fred(
    pages: list[list[tuple[str, str, str]]],
    vintages: Sequence[str] = (),
    counts: Sequence[int] | None = None,
) -> object:
    """A stand-in for `get_bytes`: serves `vintages`, then `pages` in order, one per request.

    `counts` is each response's `count` (rows in its request window); default: all rows.
    """
    total = sum(len(p) for p in pages)
    seen: list[Mapping[str, str]] = []

    def get(_session: requests.Session, url: str, params: Mapping[str, str]) -> bytes:
        if url == fred.VINTAGE_DATES_URL:
            return json.dumps({"count": len(vintages), "vintage_dates": list(vintages)}).encode()
        seen.append(params)
        rows = pages[len(seen) - 1]
        observations = [
            {"realtime_start": rt, "realtime_end": "9999-12-31", "date": d, "value": v}
            for d, rt, v in rows
        ]
        count = total if counts is None else counts[len(seen) - 1]
        return json.dumps(
            {"count": count, "offset": params["offset"], "observations": observations}
        ).encode()

    get.seen = seen  # type: ignore[attr-defined]  # test spy
    return get


def test_fred_fetch_pages_and_keeps_the_key_out_of_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    getter = fake_fred([[("2000-01-01", "2000-02-16", "1")], [("2000-02-01", "2000-03-15", "2")]])
    monkeypatch.setattr(fred, "get_bytes", getter)
    pages = fred.fetch(requests.Session(), "CPIAUCSL", "s3cret")
    assert len(pages) == 2
    assert [p["offset"] for p in getter.seen] == ["0", "1"]  # type: ignore[attr-defined]
    assert all("s3cret" not in p.url and "api_key" not in p.url for p in pages)
    assert pages[1].name == "CPIAUCSL_p1.json"


def test_vintage_windows_hold_at_most_the_limit() -> None:
    assert fred.vintage_windows([]) == [("1776-07-04", "9999-12-31")]
    days = pd.date_range("2000-01-03", periods=2500, freq="D").strftime("%Y-%m-%d").tolist()
    windows = fred.vintage_windows(days)
    assert windows == [
        ("1776-07-04", "2002-09-28"),  # the day before the 1,001st vintage (2002-09-29)
        ("2002-09-29", "2005-06-24"),
        ("2005-06-25", "9999-12-31"),
    ]
    for start, end in windows:
        inside = [d for d in days if start <= d <= end]
        assert 0 < len(inside) <= fred.MAX_VINTAGES_PER_REQUEST < 2000
    assert len(fred.vintage_windows(days[:1000])) == 1
    assert len(fred.vintage_windows(days[:1001])) == 2


def test_fred_fetch_splits_many_vintages_and_merges_window_edges(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    days = pd.date_range("2010-01-01", periods=1500, freq="D").strftime("%Y-%m-%d").tolist()
    edge = days[1000]
    # Window 1 sees the first release; window 2 sees the same value again, clipped to its start,
    # then a real revision.
    getter = fake_fred(
        [
            [("2009-12-31", "2010-01-01", "5.0")],
            [("2009-12-31", edge, "5.0"), ("2009-12-31", "2016-01-01", "5.5")],
        ],
        vintages=days,
        counts=[1, 2],
    )
    monkeypatch.setattr(fred, "get_bytes", getter)
    pages = fred.fetch(requests.Session(), "DGS10", "k")
    windows = [(p["realtime_start"], p["realtime_end"]) for p in getter.seen]  # type: ignore[attr-defined]
    assert windows == [("1776-07-04", days[999]), (edge, "9999-12-31")]
    assert [p.name for p in pages] == ["DGS10_w0_p0.json", "DGS10_w1_p0.json"]
    out = fred.parse([p.content for p in pages])
    assert out["realtime_start"].tolist() == [
        pd.Timestamp("2010-01-01"),
        pd.Timestamp("2016-01-01"),
    ]
    assert out["value"].tolist() == [5.0, 5.5]


def test_fred_without_key_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="FRED_API_KEY"):
        fred.fetch(requests.Session(), "CPIAUCSL", "")


def test_fred_job_stores_first_release_and_revision(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        ("1990-01-01", "1990-01-01", "9"),
        ("2000-01-01", "2000-02-16", "100"),
        ("2000-01-01", "2001-02-15", "101"),
    ]
    monkeypatch.setattr(fred, "get_bytes", fake_fred([rows]))
    results = jobs.run(context(con, tmp_path, key="k"), [cfg("fred", "CPIAUCSL", 50, "monthly")])
    assert results[0].error is None
    assert results[0].rows_written == 3
    assert asof(con, "fred:CPIAUCSL", date(2000, 6, 1)).loc["2000-01-01", "value"] == 100.0
    assert asof(con, "fred:CPIAUCSL", date(2001, 6, 1)).loc["2000-01-01", "value"] == 101.0


def test_fred_panel_stores_each_member_under_the_dataset(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = [("2000-01-01", "2000-02-16", "1")]
    b = [("2000-01-01", "2000-02-16", "2"), ("2000-02-01", "2000-03-15", "3")]
    monkeypatch.setattr(fred, "get_bytes", fake_fred([a, b], counts=[1, 2]))
    panel = DatasetConfig.model_validate(
        {"source": "fred", "dataset": "STATE_X", "frequency": "monthly", "lag_days": 30,
         "note": "t", "members": ["CAX", "NYX"]}
    )  # fmt: skip
    results = jobs.run(context(con, tmp_path, key="k"), [panel])
    assert results[0].error is None
    assert (results[0].series, results[0].rows_written, results[0].new_periods) == (2, 3, 3)
    assert list(asof(con, "fred:STATE_X:NYX", date(2000, 6, 1))["value"]) == [2.0, 3.0]
    assert list(asof(con, "fred:STATE_X:CAX", date(2000, 6, 1))["value"]) == [1.0]


def test_members_are_for_fred_only_and_unique() -> None:
    base = {"dataset": "D", "frequency": "monthly", "lag_days": 1, "note": "t"}
    with pytest.raises(ValueError, match="FRED"):
        DatasetConfig.model_validate({**base, "source": "cboe", "members": ["A"]})
    with pytest.raises(ValueError, match="twice"):
        DatasetConfig.model_validate({**base, "source": "fred", "members": ["A", "A"]})


def test_fred_job_without_key_reports_an_error(
    con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    results = jobs.run(context(con, tmp_path), [cfg("fred", "CPIAUCSL", 50, "monthly")])
    assert results[0].error is not None
    assert "FRED_API_KEY" in results[0].error


# --- raw files ------------------------------------------------------------------------------


def test_raw_new_content_is_a_new_file(con: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    first = save_raw(con, tmp_path, Download("cboe", "a.csv", "https://x", b"1"), NOW)
    same = save_raw(
        con, tmp_path, Download("cboe", "a.csv", "https://x", b"1"), NOW.replace(hour=13)
    )
    changed = save_raw(
        con, tmp_path, Download("cboe", "a.csv", "https://x", b"2"), NOW.replace(hour=14)
    )
    assert first == same != changed
    assert changed.read_bytes() == b"2"
    assert raw_count(con) == 2


def test_raw_refuses_keys_unsafe_names_and_naive_times(
    con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    with pytest.raises(DataError, match="API key"):
        save_raw(con, tmp_path, Download("fred", "a.json", "https://x?api_key=1", b"1"), NOW)
    with pytest.raises(DataError, match="unsafe"):
        save_raw(con, tmp_path, Download("cboe", "../a.csv", "https://x", b"1"), NOW)
    with pytest.raises(DataError, match="timezone"):
        save_raw(con, tmp_path, Download("cboe", "a.csv", "https://x", b"1"), datetime(2026, 1, 1))


# --- HTTP ------------------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status: int, text: str) -> None:
        self.status_code = status
        self.text = text
        self.content = text.encode()


class FakeSession(requests.Session):
    def __init__(self, outcome: FakeResponse | Exception) -> None:
        super().__init__()
        self.outcome = outcome

    def get(self, url: str | bytes, **_kwargs: object) -> requests.Response:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome  # type: ignore[return-value]  # duck-typed response


def test_http_errors_never_show_the_query() -> None:
    session = FakeSession(requests.ConnectionError("https://x/obs?api_key=s3cret failed"))
    with pytest.raises(DataError) as exc:
        http.get_bytes(session, "https://x/obs", {"api_key": "s3cret"})
    assert "s3cret" not in str(exc.value)
    assert exc.value.__cause__ is None


def test_http_status_errors() -> None:
    with pytest.raises(DataError, match=r"HTTP 400 Bad Request\. Variable"):
        http.get_bytes(FakeSession(FakeResponse(400, "Bad Request. Variable x")), "https://x")
    with pytest.raises(DataError, match=r"HTTP 503$"):
        http.get_bytes(FakeSession(FakeResponse(503, "<html>trace</html>")), "https://x")
    assert http.get_bytes(FakeSession(FakeResponse(200, "ok")), "https://x") == b"ok"


def test_session_retries_server_errors() -> None:
    adapter = http.make_session().get_adapter("https://example.com")
    retry = adapter.max_retries  # type: ignore[attr-defined]  # HTTPAdapter attribute
    assert retry.total >= 3
    assert {429, 500, 503} <= set(retry.status_forcelist)


# --- config ----------------------------------------------------------------------------------


def test_the_real_config_loads_and_covers_every_source() -> None:
    from second_derivative.ingest.academic import SOURCES as FILE_SOURCES
    from second_derivative.ingest.config import SOURCES

    datasets = load_datasets()
    assert {d.source for d in datasets} == set(SOURCES)
    assert set(FILE_SOURCES) <= set(SOURCES)


def test_bad_config_fails_with_file_and_field(tmp_path: Path) -> None:
    bad = tmp_path / "lags.yaml"
    bad.write_text(
        "datasets:\n  - {source: fred, dataset: X, frequency: daily, lag_days: -1, note: n}\n"
    )
    with pytest.raises(ConfigError, match=r"(?s)lags\.yaml.*lag_days"):
        load_datasets(bad)
    entry = "  - {source: fred, dataset: X, frequency: daily, lag_days: 1, note: n}\n"
    bad.write_text("datasets:\n" + entry * 2)
    with pytest.raises(ConfigError, match="twice"):
        load_datasets(bad)
    with pytest.raises(ConfigError, match="cannot read"):
        load_datasets(tmp_path / "missing.yaml")


NYSE_HTML = (
    b"<p>Securities market credit ($ in mils.), 2017</p><table><tr><td>End of month</td>"
    b"<td>Margin debt</td></tr><tr><td>July</td><td>$500</td></tr>"
    b"<tr><td>August</td><td>$550</td></tr></table>"
)


def test_margin_debt_downloads_both_files_once_and_splices(
    con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fetch_finra(_session: requests.Session) -> Download:
        calls.append("finra")
        return Download("finra", "margin-statistics.xlsx", "https://finra.test/m.xlsx", b"xlsx")

    def fetch_nyse(_session: requests.Session) -> Download:
        calls.append("nyse")
        return Download("finra", "nyse_margin.html", files.NYSE_MARGIN_URL, NYSE_HTML)

    def parse_finra(content: bytes) -> pd.Series:
        assert content == b"xlsx"
        return pd.Series(
            [1000.0, 1100.0, 1210.0],
            index=pd.DatetimeIndex(["2017-07-01", "2017-08-01", "2017-09-01"]),
        )

    monkeypatch.setattr(files, "fetch_finra", fetch_finra)
    monkeypatch.setattr(files, "fetch_nyse_margin", fetch_nyse)
    monkeypatch.setattr(files, "parse_finra", parse_finra)
    names = ("margin_debt", "margin_debt_nyse", "margin_debt_finra")
    results = jobs.run(context(con, tmp_path), [cfg("finra", n, 55, "monthly") for n in names])
    assert [r.error for r in results] == [None, None, None]
    assert [r.rows_written for r in results] == [3, 2, 3]
    assert sorted(calls) == ["finra", "nyse"]
    spliced = asof(con, "finra:margin_debt", date(2026, 11, 1))["value"]
    # NYSE through 2017-08, then FINRA growth from there: 550 x 1210 / 1100
    assert list(spliced) == pytest.approx([500.0, 550.0, 605.0])
    # 2017-09-01 + 55 days = 2017-10-26
    assert asof(con, "finra:margin_debt", date(2017, 10, 25)).index[-1].month == 8
    assert asof(con, "finra:margin_debt", date(2017, 10, 26)).index[-1].month == 9
