"""The analogs page (spec/12 screen 4; spec/decisions.md 2026-12-01 and 2026-12-25). What the
page says is checked against closes read here by hand, never against the code that wrote it."""

import json
import re
import shutil
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from second_derivative.analog.library import SCORES
from second_derivative.analog.snapshot import SNAPSHOT_FEATURES
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.web import analogs, build, pages
from second_derivative.web.app import create_app
from test_web import WEEKS, write_app

GRID = pd.DatetimeIndex(weekly_grid(date(1990, 1, 2), date(2001, 12, 28))).as_unit("s")


def market(seed: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return made-up weekly scores, daily closes and an NBER flag on the real weekly grid."""
    rng = np.random.default_rng(seed)
    cols = [*SCORES, *SNAPSHOT_FEATURES]
    walk = np.cumsum(rng.standard_normal((len(GRID), len(cols))), axis=0)
    panel = pd.DataFrame(50 + 45 * np.tanh(walk / 8), index=GRID, columns=cols)
    days = pd.bdate_range("1990-01-02", GRID[-1]).as_unit("s")
    closes = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, len(days)))), index=days)
    months = pd.date_range("1990-01-01", GRID[-1], freq="MS").as_unit("s")
    return panel, closes, pd.Series(0.0, index=months)


def record(
    panel: pd.DataFrame, week: pd.Timestamp, closes: pd.Series, usrec: pd.Series
) -> tuple[dict[str, object], list[analogs.Match]]:
    # Through JSON, as the page gets it: an infinite or missing number fails here.
    text = json.dumps(build.analog_record(panel, week, closes, usrec, {}), allow_nan=False)
    out = json.loads(text)
    return out, out["matches"]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_each_match_says_what_the_closes_say(seed: int) -> None:
    panel, closes, usrec = market(seed)
    out, matches = record(panel, GRID[-1], closes, usrec)
    assert len(matches) >= 3
    # A near miss sets a score against its outcome: the app never does after 1999.
    assert not [k for k in (*out, *matches[0]) if "near" in k]
    for m in matches:
        week, peak = pd.Timestamp(m["week"]), pd.Timestamp(m["peak"])
        at = GRID.get_loc(week)
        end = GRID.get_loc(pd.Timestamp(m["record_end"]))
        assert isinstance(at, int)
        assert isinstance(end, int)
        # The record ends 52 weeks after the week of the low.
        low_week = GRID[end - 52]
        assert at == end - 52 + m["from_low"]
        episode = closes.loc[peak:low_week]
        assert m["depth"] == pytest.approx(1 - episode.min() / closes[peak])
        # Nothing past the weeks seen, which never pass the record's end.
        assert at + m["weeks_seen"] <= end
        assert m["cut"] or m["weeks_seen"] >= 39  # a full year at the slowest pace allowed
        after = closes.loc[week : GRID[at + m["weeks_seen"]]]
        assert m["fall"] == pytest.approx(1 - after.min() / closes[week])
        if m["fall"] > 0:
            assert m["weeks_to_low"] == GRID.searchsorted(pd.Timestamp(str(after.idxmin()))) - at


def test_nothing_after_the_week_reaches_the_record() -> None:
    panel, closes, usrec = market(1)
    week = GRID[500]
    now, matches = record(panel.loc[:week], week, closes.loc[:week], usrec)
    assert matches
    later = panel.copy()
    later.loc[later.index > week] = 1.0
    crash = closes.where(closes.index <= week, closes * 0.2)
    assert record(later, week, crash, usrec)[0] == now


# ---- the page


def match(d: pages.AppData, at: int, end: int, **changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "episode": f"spx-{at}", "part": False, "peak": "2003-02-03", "depth": 0.12,
        "tier": "correction", "tags": ["rate_shock"], "week": f"{d.weeks[at]:%Y-%m-%d}",
        "from_peak": 30, "from_low": 12, "similarity": 97.0, "fall": 0.077, "weeks_to_low": 5,
        "weeks_seen": end - at, "cut": True, "record_end": f"{d.weeks[end]:%Y-%m-%d}",
        "differs": [["recession_risk.earnings", -57.0], ["rebound.breadth", 35.0]],
    }  # fmt: skip
    return base | changes


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("analogs")
    write_app(out, WEEKS)
    d = pages.load(out)
    rows = [
        match(d, 60, 70),
        match(d, 110, 110, fall=0.0, weeks_to_low=0, from_low=52),
        match(d, 140, 200, fall=0.0, weeks_to_low=0, weeks_seen=52, cut=False, from_peak=-9,
              from_low=-40),
    ]  # fmt: skip
    record_ = {
        "week": f"{d.weeks[-1]:%Y-%m-%d}", "candidates": 40, "matches": rows, "best": 97.0,
        "typical": 92.0, "agreement": 8.0, "falls": [0.0, 0.01, 0.03, 0.14, 0.15],
        "benchmark": [0.0, 0.012, 0.034, 0.088, 0.165],
    }  # fmt: skip
    build.write_json(record_, out / build.ANALOGS)
    return out


@pytest.fixture
def client(folder: Path) -> Iterator[TestClient]:
    with TestClient(create_app(folder, folder), base_url="http://127.0.0.1") as c:
        yield c


def words(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


@pytest.mark.parametrize("score", build.OWN_SCORES)
def test_the_page_always_says_no_skill_beside_the_benchmark(client: TestClient, score: str) -> None:
    r = client.get(f"/analogs?score={score}&match=2")
    assert r.status_code == 200
    text = words(r.text)
    assert "No forecast skill" in text
    assert "Every past week 3.4% 1.2 to 8.8% 0.0 to 16.5%" in text
    assert "These matches 3.0% 1.0 to 14.0% 0.0 to 15.0%" in text
    assert "Not investment advice" in text
    assert not re.search(r"\sstyle=|<style|<script", r.text)
    assert "nan" not in text.lower().split()
    footer = "not probabilities; only Recession Risk is a chance"
    assert footer in text
    assert not re.search(r"\b(chance|probab|expect|likely)", text.replace(footer, ""))


def test_an_outcome_the_record_does_not_hold_is_not_called_calm(client: TestClient) -> None:
    text = words(client.get("/analogs").text)
    # August 2008 is such a match: its record stops that week, and the crash came after it.
    assert "Not known the record ends that week" in text
    assert text.count("No lower close") == 1
    assert "No lower close 52 weeks seen" in text
    assert "Fell 7.7% further, low 5 weeks later 10 weeks seen, then the record ends" in text
    assert "2 of the 3 matches have less than a full year on record, and 1 has none" in text


def test_no_line_runs_past_the_end_of_a_record(folder: Path) -> None:
    d = pages.load(folder)
    a = json.loads((folder / build.ANALOGS).read_text(encoding="utf-8"))
    chart = str(analogs.paths_chart(d, a["matches"], 0, "correction_risk"))
    after = {k: len(re.findall(r"[ML]", p)) for p, k in
             re.findall(r'<path d="([^"]*)" class="line (\w+(?: \w+)?) after"', chart)}  # fmt: skip
    # The picked match has 10 weeks on record: its own week and ten more. Today has no future.
    assert after["pick"] == 11
    assert next(n for k, n in after.items() if k.startswith("level")) == 1
    solid = re.findall(r'<path d="([^"]*)" class="line pick"', chart)
    assert len(re.findall(r"[ML]", solid[0])) == 53


def test_where_a_week_stood_and_how_today_differs() -> None:
    assert analogs.clock(-9, -40) == "9 weeks before the peak"
    assert analogs.clock(0, -4) == "The week of the peak"
    assert analogs.clock(3, -1) == "Week 3 of the fall"
    assert analogs.clock(4, 0) == "The week of the low"
    assert analogs.clock(5, 1) == "1 week after the low"
    # The gap is this week minus the match.
    assert analogs.difference("recession_risk.earnings", -57.0) == (
        "Earnings (Recession conditions)", "57 points lower"
    )  # fmt: skip
    assert analogs.difference("rebound.breadth", 35.2)[1] == "35 points higher"


def test_every_category_and_cause_has_a_name() -> None:
    for f in SNAPSHOT_FEATURES:
        analogs.difference(f, 1.0)
    from typing import get_args

    from second_derivative.analog.library import RECESSION_TAG, TriggerTag

    assert set(analogs.TAGS) == {*get_args(TriggerTag), RECESSION_TAG}


def test_bad_input_is_refused_and_a_missing_match_shows_the_last(client: TestClient) -> None:
    for query in ("match=0", "match=11", "match=x", "score=bear_risk", "score=<b>"):
        assert client.get(f"/analogs?{query}").status_code == 422
    assert "How this week differs from" in client.get("/analogs?match=10").text


def test_no_matches_and_no_file_are_said_plainly(tmp_path: Path, folder: Path) -> None:
    shutil.copytree(folder, tmp_path, dirs_exist_ok=True)
    (tmp_path / build.ANALOGS).unlink()
    with TestClient(create_app(tmp_path, tmp_path), base_url="http://127.0.0.1") as c:
        assert "sd ui-data" in c.get("/analogs").text
        build.write_json({"matches": []}, tmp_path / build.ANALOGS)
        assert "No close historical match" in c.get("/analogs").text
