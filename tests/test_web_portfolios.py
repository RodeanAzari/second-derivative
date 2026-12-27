"""The model portfolios page (spec/12 screen 26, §19.3; spec/decisions.md 2026-12-26). The log and
the file beside it are made up; every expected figure is worked out from them by hand."""

import re
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from second_derivative import livelog
from second_derivative.errors import DataError
from second_derivative.livelog import JsonValue
from second_derivative.web import build, pages, portfolios
from second_derivative.web.app import create_app
from test_web import WEEKS, write_app

IDS = ("us_6040", "us_equity_150")
SHARE = {"1m": 0.25, "3m": 0.5, "6m": 0.75, "1y": 1.0}  # of the one-year falls
NOTE = "1-in-10 figure exceeded before 2000: 1y 15% of 20 (above 10%: bad cases may be understated)"


def horizon(k: float) -> dict[str, JsonValue]:
    q: dict[str, JsonValue] = {"0.5": 0.1 * k, "0.75": 0.15 * k, "0.9": 0.2 * k, "0.95": 0.3 * k}
    p: dict[str, JsonValue] = {"0.1": 0.4, "0.2": 0.0004, "0.3": 0.0, "0.5": 0.0}
    return {"drawdown_quantiles": q, "prob_drawdown_at_least": p}


def payload(scale: float = 1.0) -> dict[str, JsonValue]:
    chances: dict[str, JsonValue] = {"1m": 0.0, "3m": 0.002, "6m": 0.03, "1y": 0.25}
    margin: dict[str, JsonValue] = {
        "fall_to_warning": {"0.25": 0.54, "0.4": 0.405},
        "fall_to_liquidation": {"0.25": 0.556, "0.4": 0.444},
        "prob_liquidation": {"0.25": chances, "0.4": chances},
    }
    listed: list[JsonValue] = [
        {
            "id": i, "history_start": "1961-06-15",
            "history_end": "2011-12-05" if i == "us_6040" else "2011-12-15",
            "horizons": {h: horizon(scale * (1 + n) * k) for h, k in SHARE.items()},
            "margin": margin if n else None,
        }
        for n, i in enumerate(IDS)
    ]  # fmt: skip
    return {"bill_pct": 4.12, "loan_spread_pct_points": 1.5, "portfolios": listed}


def replay(peak: str, trough: str, index: float, worst: float, day: int | None = None) -> object:
    return {"peak": peak, "trough": trough, "index": index, "worst": worst,
            "sold_out": {"0.25": None, "0.4": day}}  # fmt: skip


def beside(ids: tuple[str, ...] = IDS) -> dict[str, object]:
    shared = [
        replay("1973-01-11", "1974-10-03", 0.48, 0.29),
        replay("1998-07-17", "1998-08-31", 0.19, 0.11),
        replay("2000-03-24", "2002-10-09", 0.49, 0.24),
        replay("2010-01-04", "2010-10-12", 0.254, 0.21, 40),
    ]
    old = replay("1929-09-03", "1932-06-01", 0.86, 0.8)  # one portfolio only: not in the table
    return {
        "as_of": "2011-12-15", "tests": 32, "rejected": 0,
        "portfolios": [
            {"id": i, "name": f"name of {i}", "note": NOTE,
             "exceeded": {h: [3, 20] for h in portfolios.PERIODS},
             "replays": shared if i == "us_6040" else [old, *shared]}
            for i in ids
        ],
    }  # fmt: skip


def log(where: Path, day: date, scale: float = 1.0) -> None:
    livelog.append(livelog.log_path(where), "portfolio", day, payload(scale),
                   datetime(2011, 12, 20, tzinfo=UTC), "abc")  # fmt: skip


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("portfolios")
    write_app(out, WEEKS)
    build.write_json(beside(), out / build.PORTFOLIOS)
    livelog.append(livelog.log_path(out), "volatility", date(2011, 12, 16), {},
                   datetime(2011, 12, 17, tzinfo=UTC), "abc")  # fmt: skip
    log(out, date(2011, 12, 14), 2.0)
    log(out, date(2011, 12, 15))
    return out


@pytest.fixture
def client(folder: Path) -> Iterator[TestClient]:
    with TestClient(create_app(folder, folder), base_url="http://127.0.0.1") as c:
        yield c


def words(html: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).replace("&amp;", "&")
    return text.replace("\u2212", "-")


def test_the_first_table_shows_the_last_logged_reading(client: TestClient) -> None:
    text = words(client.get("/portfolios").text)
    # Medians 10% and 20%, 1 in 10: 20% and 40%, 1 in 20: 30% and 60%, over a year.
    assert "US 60/40 name of us_6040 -10% -20% -30% under 0.1% -24% -21% 15% of 20 years" in text
    assert "at 1.5\u00d7 name of us_equity_150 -20% -40% -60% under 0.1% -24% -21% 15%" in text
    assert "2000\u201302 replayed 2010 replayed" in text
    assert "volatility on 2011-12-15" in text
    # In detail, a quarter of the year's falls within a month (2.5%, 5% and 7.5%).
    assert "6 months -8% -15% -22% 40% under 0.1% 1 year -10% -20% -30%" in text


@pytest.mark.parametrize("mix", ["", "?mix=us_6040", "?mix=us_equity_150"])
def test_every_forecast_carries_its_accuracy_and_no_advice(client: TestClient, mix: str) -> None:
    r = client.get(f"/portfolios{mix}")
    assert r.status_code == 200
    text = words(r.text)
    assert NOTE in text
    assert "None of 32 tests rejected" in text
    assert "Not investment advice" in text
    assert "The scores are not used" in text
    assert not re.search(r"\sstyle=|<style|<script|https?://(?!www\.w3\.org)", r.text)
    assert "nan" not in text.lower().split()
    assert ("When would the broker sell?" in text) == ("150" in mix)
    # Bond yields end ten days before the reading: said for the bond mix only.
    assert ("newest day on which every return is known" in text) == ("150" not in mix)


def test_the_margin_view_reads_the_log(client: TestClient) -> None:
    text = words(client.get("/portfolios?mix=us_equity_150").text)
    assert "25% of the stock Usual requirement -54% -56% under 0.1% 0.2% 3.0% 25%" in text
    assert "-40% -44%" in text
    assert "sold it out in 0 of the 5 declines replayed, and in 1 under the stricter" in text
    assert "3-month bill (4.12%) plus 1.5 points" in text


def test_smaller_declines_are_listed_apart_newest_first(client: TestClient) -> None:
    text = words(client.get("/portfolios").text)
    at = [text.index(s) for s in ("Jan 2010 to Oct 2010 -25% -21%", "Mar 2000 to Oct 2002 -49%",
                                  "Jan 1973 to Oct 1974 -48%", "1 smaller declines",
                                  "Jul 1998 to Aug 1998 -19% -11%")]  # fmt: skip
    assert at == sorted(at)


def test_a_reading_behind_the_newest_close_says_so(folder: Path, tmp_path: Path) -> None:
    spx = pages.load(folder).spx
    assert f"{spx.index[-1]:%Y-%m-%d}" == "2011-12-16"
    late = portfolios.view(folder, folder, spx, None)
    assert late is not None
    assert late["late"] == "2011-12-16"
    log(tmp_path, date(2011, 12, 16))
    now = portfolios.view(tmp_path, folder, spx, None)
    assert now is not None
    assert now["late"] is None


def test_unknown_portfolios_and_missing_files(
    client: TestClient, folder: Path, tmp_path: Path
) -> None:
    for mix in ("ca_balanced", "x' or 1"):
        assert client.get("/portfolios", params={"mix": mix}).status_code == 404
    spx = pages.load(folder).spx
    assert portfolios.view(tmp_path, folder, spx, None) is None  # nothing logged yet
    log(tmp_path, date(2011, 12, 16))
    assert portfolios.view(tmp_path, tmp_path, spx, None) is None  # built before this page
    build.write_json(beside(IDS[:1]), tmp_path / build.PORTFOLIOS)
    with pytest.raises(DataError, match="us_equity_150"):
        portfolios.view(tmp_path, tmp_path, spx, None)


def test_the_page_before_the_first_reading(folder: Path, tmp_path: Path) -> None:
    with TestClient(create_app(folder, tmp_path), base_url="http://127.0.0.1") as c:
        assert "No reading yet" in c.get("/portfolios").text


@pytest.mark.parametrize("ids", [IDS, IDS[::-1]])
def test_the_replays_compared_are_ones_every_portfolio_covers(ids: tuple[str, ...]) -> None:
    items = beside(ids)["portfolios"]
    assert portfolios.compared(items) == ["2000-03-24", "2010-01-04"]  # type: ignore[arg-type]


def test_no_forced_sale_is_explained_by_the_monthly_reset() -> None:
    calm: list[portfolios.Replay] = [
        {"peak": "1973-01-11", "trough": "1974-10-03", "index": 0.48, "worst": 0.6,
         "sold_out": {"0.25": None, "0.4": None}}
    ]  # fmt: skip
    assert "not have sold it out in any of the 1 declines" in portfolios.forced_selling(calm)
