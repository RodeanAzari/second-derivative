"""Scheduled-event calendar (phase 3d step 1; spec/20.9; owner's rule 2026-12-17).

What must hold: FRED's release dates parse exactly; on the Fed's pages only scheduled
meetings count, on their last day (a meeting across two months ends in the second; conference
calls, unscheduled meetings and notation votes are out; a scheduled meeting later cancelled
stays); every event of a year is known from January 1 of that year, so an as-of reading never
sees an event of a later year; ingestion keeps each raw file, never stores the API key in a
URL and can run twice; the command reports what is stored.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative import cli
from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest import release_calendar as rc
from second_derivative.store.asof import asof
from second_derivative.store.schema import connect

HISTORICAL = """
<h5>January 13 Conference Call - 1995</h5>
<h5>January 31-February 1 Meeting - 1995</h5>
<h5 class="panel-heading">March 2 (unscheduled) Meeting - 1995</h5>
<h5 class="panel-heading">March 17-18 (cancelled) Meeting - 1995</h5>
<h5 class="panel-heading">March 19 (notation vote) - 1995</h5>
<h5>Oct/Nov 31-1 Meeting - 1995</h5>
<h5>July 31-August 1  Meeting - 1995</h5>
<h5>December 19 Meeting - 1995</h5>
<h5>January 30 Meeting - 1996</h5>
"""

CALENDAR = """
<h4><a>2026 FOMC Meetings</a></h4>
<div class="fomc-meeting__month col"><strong>January</strong></div>
<div class="fomc-meeting__date col">27-28</div>
<div class="fomc-meeting__month col"><strong>March</strong></div>
<div class="fomc-meeting__date col">17-18*</div>
<div class="fomc-meeting__month col"><strong>Apr/May</strong></div>
<div class="fomc-meeting__date col">30-1</div>
<div class="fomc-meeting__month col"><strong>October</strong></div>
<div class="fomc-meeting__date col">6 (unscheduled)</div>
<div class="fomc-meeting__month col"><strong>November</strong></div>
<div class="fomc-meeting__date col">20 (notation vote)</div>
<h4><a>2027 FOMC Meetings</a></h4>
<div class="fomc-meeting__month col"><strong>January</strong></div>
<div class="fomc-meeting__date col">26-27</div>
"""


def fred_json(days: list[str]) -> bytes:
    return json.dumps({"release_dates": [{"release_id": 10, "date": d} for d in days]}).encode()


def test_fred_release_dates_parse_sorted_and_unique() -> None:
    got = rc.parse_fred_release_dates(fred_json(["1990-02-16", "1990-01-12", "1990-02-16"]))
    assert got == [date(1990, 1, 12), date(1990, 2, 16)]
    with pytest.raises(DataError, match="unexpected content"):
        rc.parse_fred_release_dates(b'{"error": "bad key"}')


def test_only_scheduled_meetings_count_on_their_last_day() -> None:
    assert rc.parse_fomc_historical(HISTORICAL, 1995) == [
        date(1995, 2, 1),  # January 31-February 1: ends in February
        date(1995, 3, 18),  # scheduled, later cancelled: it was on the schedule
        date(1995, 8, 1),  # two spaces before "Meeting" on the Fed's 2012 page
        date(1995, 11, 1),  # "Oct/Nov 31-1": ends in November
        date(1995, 12, 19),
    ]
    with pytest.raises(DataError, match="no meeting"):
        rc.parse_fomc_historical(HISTORICAL, 1994)


def test_the_current_calendar_page() -> None:
    assert rc.parse_fomc_calendar(CALENDAR) == [
        date(2026, 1, 28), date(2026, 3, 18), date(2026, 5, 1), date(2027, 1, 27)]  # fmt: skip
    with pytest.raises(DataError, match="no year"):
        rc.parse_fomc_calendar("<html></html>")


def test_a_years_events_are_known_from_january_1_new_york() -> None:
    assert rc.known_from(date(1995, 7, 6)) == datetime(1995, 1, 1, 5, 0, tzinfo=UTC)
    frame = rc.rows("cpi", [date(1995, 7, 14), date(1995, 7, 14), date(1996, 1, 12)])
    assert frame["period_date"].tolist() == [pd.Timestamp("1995-07-14"),
                                             pd.Timestamp("1996-01-12")]  # fmt: skip
    assert frame["series_id"].unique().tolist() == ["events:cpi"]


@pytest.fixture(scope="module")
def stored() -> object:
    con = connect(":memory:")
    days = [date(y, m, 10) for y in range(1993, 1998) for m in (1, 6, 12)]
    from second_derivative.store.asof import write_observations

    write_observations(con, rc.rows("payrolls", days), datetime(2026, 12, 17, tzinfo=UTC))
    return con


@settings(max_examples=40, deadline=None)
@given(day=st.dates(min_value=date(1993, 1, 1), max_value=date(1997, 12, 31)))
def test_no_look_ahead_an_as_of_reading_never_sees_a_later_years_events(
    stored: object, day: date
) -> None:
    seen = asof(stored, "events:payrolls", day)["value"]  # type: ignore[arg-type]
    years = {d.year for d in pd.DatetimeIndex(seen.index)}
    assert years == set(range(1993, day.year + 1))  # all of this year's, none of the next


def test_ingest_keeps_raw_files_hides_the_key_and_can_run_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = {rc.FOMC_CALENDAR_URL: CALENDAR.encode()}
    for y in range(1994, 2026):
        pages[rc.FOMC_HISTORICAL_URL.format(y)] = (
            f"<h5>March 2{y % 7} Meeting - {y}</h5>".encode())  # fmt: skip
    asked: list[str] = []

    def fake_get(session: object, url: str, params: dict[str, str] | None = None) -> bytes:
        asked.append(url)
        if url == rc.RELEASE_DATES_URL:
            assert params is not None
            assert params["api_key"] == "k3y"
            return fred_json(["1995-01-06", "1995-02-03"])
        return pages[url]

    monkeypatch.setattr(rc, "get_bytes", fake_get)
    con = connect(":memory:")
    now = datetime(2026, 12, 17, tzinfo=UTC)
    counts = rc.ingest(con, tmp_path, None, now, "k3y")  # type: ignore[arg-type]
    assert counts == {"cpi": 2, "payrolls": 2, "fomc": 32 + 4}  # 1994-2025 pages + calendar
    assert sum(u == rc.FOMC_CALENDAR_URL for u in asked) == 1
    raw = con.execute("SELECT url FROM raw_downloads").fetchall()
    assert len(raw) == 2 + 1 + 32
    assert all("k3y" not in u for (u,) in raw)
    assert rc.ingest(con, tmp_path, None, now, "k3y") == counts  # type: ignore[arg-type]
    n = con.execute("SELECT count(*) FROM observations WHERE series_id = 'events:fomc'")
    assert n.fetchone() == (36,)
    with pytest.raises(ConfigError, match="FRED_API_KEY"):
        rc.ingest(con, tmp_path, None, now, "")  # type: ignore[arg-type]


def test_cli_vol_data_reports_what_is_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert cli.main(["vol-data"]) == 0
    out = capsys.readouterr().out
    assert "VXO: not ingested" in out
    assert "not ingested (run `sd vol-data --update`)" in out


def test_vxo_is_configured_apart_from_the_score_cache_inputs() -> None:
    from second_derivative.analog.library import SCORE_CACHE_INPUTS
    from second_derivative.ingest.config import load_datasets

    (vxo,) = load_datasets(cli.VOLATILITY_DATA)
    assert (vxo.source, vxo.dataset, vxo.releases) == ("fred", "VXOCLS", "ended")
    assert str(cli.VOLATILITY_DATA) not in SCORE_CACHE_INPUTS
