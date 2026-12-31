"""The sectors page (spec/decisions.md 2026-12-29, "Sector risk ranking"). Made-up prices whose
order is known by construction."""

import json
import re
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from second_derivative.sectors.registry import load_sectors
from second_derivative.web import build, sectors
from second_derivative.web.app import create_app
from test_web import WEEKS, write_app

AS_OF = date(2026, 12, 30)
IDS = [c.id for c in load_sectors()]


def prices(end: str = "2026-10-09") -> tuple[pd.DataFrame, pd.Series]:
    """A flat market, and sectors that swing more the later they stand in the list and sit as
    far below their high: the last is riskiest on both counts."""
    days = pd.bdate_range("2022-01-03", end)
    swing = np.where(np.arange(len(days)) % 2 == 0, 1.0, -1.0)
    size = 0.001 * np.arange(1, len(IDS) + 1)
    fall = np.linspace(0, 1, len(days))[:, None] * 5 * size
    levels = pd.DataFrame(np.exp(swing[:, None] * size - fall), index=days, columns=IDS)
    return levels, pd.Series(1.0, index=days)


def record(levels: pd.DataFrame, market: pd.Series) -> dict[str, object]:
    return json.loads(json.dumps(build.sector_record(levels, market, AS_OF)))  # type: ignore[no-any-return]  # a dict


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sectors")
    write_app(out, WEEKS)
    return out


@pytest.fixture
def client(folder: Path) -> Iterator[TestClient]:
    (folder / build.SECTORS).unlink(missing_ok=True)
    with TestClient(create_app(folder, folder), base_url="http://127.0.0.1") as c:
        yield c


def words(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).replace("&#39;", "'")


def test_the_riskiest_comes_first_with_its_own_numbers() -> None:
    levels, market = prices()
    r = record(levels, market)
    rows = r["sectors"]
    assert isinstance(rows, list)
    assert [x["id"] for x in rows] == IDS[::-1]
    assert [x["place"] for x in rows] == list(range(1, 16))
    assert (r["as_of"], r["last_day"]) == ("2026-12-30", "2026-10-09")
    first, last = rows[0], rows[-1]
    year = levels[IDS[-1]].iloc[-252:]
    returns = levels[IDS[-1]].pct_change().iloc[-252:]
    assert first["volatility"] == pytest.approx(returns.std() * np.sqrt(252))
    assert first["below"] == pytest.approx(1 - year.iloc[-1] / year.max())
    assert first["before"] == [1, 1]
    assert (first["path"][-1], last["path"][-1]) == (100.0, 0.0)
    assert len(first["path"]) == build.SECTOR_WEEKS + 1


def test_places_move_and_ties_share_the_better_place() -> None:
    levels, market = prices()
    # Until 20 October 2025, just after the data the place of a year ago rests on, the first and
    # the last sector were each other.
    old = levels.copy()
    old[IDS[0]], old[IDS[-1]] = levels[IDS[-1]], levels[IDS[0]]
    mixed = levels.copy()
    turn = levels.index >= "2025-10-20"
    mixed.loc[~turn] = old.loc[~turn]
    rows = {x["id"]: x for x in record(mixed, market)["sectors"]}  # type: ignore[attr-defined]
    assert rows[IDS[-1]]["before"][1] == 15
    assert rows[IDS[-1]]["place"] == 1
    twin = levels.copy()
    twin[IDS[-2]] = twin[IDS[-1]]
    tied = record(twin, market)["sectors"]
    assert isinstance(tied, list)
    assert [(x["place"], x["tied"]) for x in tied[:3]] == [(1, True), (1, True), (3, False)]


def test_a_sector_without_a_full_year_is_left_out_not_guessed() -> None:
    levels, market = prices()
    levels.loc[levels.index < "2026-03-02", IDS[4]] = np.nan
    rows = record(levels, market)["sectors"]
    assert isinstance(rows, list)
    assert len(rows) == 14
    assert IDS[4] not in [x["id"] for x in rows]
    assert [x["place"] for x in rows] == list(range(1, 15))


def test_the_page_says_how_old_and_how_tested_it_is(client: TestClient, folder: Path) -> None:
    build.write_json(record(*prices()), folder / build.SECTORS)
    r = client.get("/sectors")
    assert r.status_code == 200
    text = words(r.text)
    assert "Uses prices to 9 October 2026, 82 days ago" in text
    assert "Built and tested on data before 2000" in text
    assert "This is an order, not a chance" in text
    assert "Not investment advice" in text
    assert text.index(load_sectors()[-1].name) < text.index(load_sectors()[0].name)
    assert r.text.count('"sub">loose stand-in') == sum(c.experimental for c in load_sectors()) == 2
    assert not re.search(r"\sstyle=|<style|<script", r.text)
    assert "nan" not in text.lower().split()
    # The riskiest third stands out; the rest is plain, never green as if it were safe.
    assert r.text.count('class="num big risk"') == 5
    assert r.text.count('class="num big none"') == 10
    assert "calm" not in r.text
    assert "overdue" not in text


def test_a_source_that_stopped_is_called_overdue(client: TestClient, folder: Path) -> None:
    build.write_json(record(*prices("2026-08-31")), folder / build.SECTORS)  # 121 days
    assert "The source is overdue" in words(client.get("/sectors").text)
    build.write_json(record(*prices("2026-09-01")), folder / build.SECTORS)
    assert "overdue" not in words(client.get("/sectors").text)


def test_the_results_it_quotes_are_the_reports(client: TestClient, folder: Path) -> None:
    build.write_json(record(*prices()), folder / build.SECTORS)
    text = words(client.get("/sectors").text)
    report = Path("reports/sector_ranking_v1.md").read_text(encoding="utf-8")
    assert "**Gate: passed.**" in report
    rows = [[c.strip() for c in line.split("|")[1:-1]] for line in report.splitlines()
            if "| 75 days before |" in line]  # fmt: skip
    ours, fixed = (next(r for r in rows if r[0] == k) for k in ("ranking", "fixed list"))
    assert f"{ours[7]} of the sectors in the riskiest third" in text
    assert f"against {ours[8]} in the safest third" in text
    assert f"it scored {float(ours[2]):.2f}" in text
    assert f"risky sectors scored {float(fixed[2]):.2f}" in text


def test_before_the_first_update_it_says_what_to_run(client: TestClient) -> None:
    r = client.get("/sectors")
    assert r.status_code == 200
    assert "uv run sd ui-data" in r.text


def test_moves_in_words() -> None:
    assert sectors._moved(5, 15) == "15th, up 10"
    assert sectors._moved(6, 1) == "1st, down 5"
    assert sectors._moved(3, 3) == "3rd, no change"
    assert sectors._moved(3, None) == "\u2013"
