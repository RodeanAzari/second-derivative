"""The web app (spec/12, §19.1; spec/decisions.md 2026-12-25). Made-up percentiles and prices with
the real indicator list; expected values are worked out by hand or come from the spec's rules."""

import json
import re
import shutil
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import readouts_report as rr
from second_derivative.backtest import recession
from second_derivative.backtest.window import holdout
from second_derivative.errors import DataError
from second_derivative.indicators.registry import load_indicators
from second_derivative.scores import readout as ro
from second_derivative.scores.config import load_categories, load_scores
from second_derivative.scores.trend import trend_table
from second_derivative.web import build, charts, pages
from second_derivative.web.app import create_app

WEEKS = 520
PATHS = ["/", *(f"/scores/{s}" for s in build.OWN_SCORES), "/time-machine?date=2008-06-06",
         "/time-machine?date=2008-06-06&followed=true"]  # fmt: skip


def write_app(out: Path, weeks: int) -> None:
    """Write app files for the first `weeks` weeks of one made-up history."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2002-01-04", periods=WEEKS, freq="W-FRI").as_unit("s")
    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)
    names = sorted({i for s in build.OWN_SCORES for i in build.members_of(specs, cfg, s)})
    walk = np.cumsum(rng.standard_normal((WEEKS, len(names))), axis=0)
    pct = 50 + 45 * np.tanh(walk / 8)
    feats = pd.DataFrame(pct, index=idx, columns=[f"pct:{n}" for n in names]).iloc[:weeks]
    days = pd.bdate_range("2002-01-01", idx[-1]).as_unit("s")
    closes = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.012, len(days)))), index=days)
    closes = closes.loc[: idx[weeks - 1]]
    labels = pd.DataFrame(0.0, index=feats.index, columns=list(rr.SCORES))
    vol = pd.DataFrame(0.3, index=feats.index, columns=list(rr.VOLATILITY.values()))
    inp = rr.Inputs(labels, closes, vol)
    tops = ro.market_tops(closes)
    runs = {s: build.score_run(feats, specs, cfg, table, s) for s in build.OWN_SCORES}
    for s, r in runs.items():
        ro.save_outputs(r, out / "scores" / f"{s}.parquet")
    by_name = {str(k): r for k, r in runs.items()}
    for name in rr.SCORES:
        r = by_name[rr.OWN_RUN.get(name, name)]
        table_ = rr.score_readouts(name, r, inp, tops, specs, table, cfg)
        build.write_frame(table_, out / "readouts" / f"{name}.parquet")
    # A curve falling from 3 points to -1, read as a chance, against a normal level of 20%.
    curve = pd.Series(np.linspace(3.0, -1.0, WEEKS), index=idx).iloc[:weeks]
    chance = trend_table(pd.Series(100 / (1 + np.exp(2 * curve)), index=curve.index), ())
    build.write_frame(chance.assign(normal_level=20.0, curve=curve), out / build.RECESSION)
    build.write_frame(pd.DataFrame({"spx": closes, "ndx": closes}), out / "prices.parquet")
    months = pd.date_range("2002-01-01", closes.index[-1], freq="MS").as_unit("s")
    build.write_frame(pd.DataFrame({"usrec": 0.0}, index=months), out / "usrec.parquet")
    members = {s: [{"id": m.id, "name": specs[m.id].name, "category": m.category, "sign": m.sign}
                   for m in r.members] for s, r in runs.items()}  # fmt: skip
    (out / build.MEMBERS).write_text(json.dumps(members), encoding="utf-8")
    (out / build.META).write_text(json.dumps({"built_at": "2012-01-01T18:40:00"}), encoding="utf-8")


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("web")
    write_app(out, WEEKS)
    return out


@pytest.fixture(scope="module")
def data(folder: Path) -> pages.AppData:
    return pages.load(folder)


@pytest.fixture
def client(folder: Path) -> Iterator[TestClient]:
    with TestClient(create_app(folder, folder), base_url="http://127.0.0.1") as c:
        yield c


@pytest.mark.parametrize("path", PATHS)
def test_every_page_answers_with_the_notice_and_nothing_inline(
    client: TestClient, path: str
) -> None:
    r = client.get(path)
    assert r.status_code == 200
    assert "Not investment advice" in r.text
    # The policy below would block these in the browser, silently.
    assert not re.search(r"\sstyle=|<style|<script|https?://(?!www\.w3\.org)", r.text)
    policy = r.headers["content-security-policy"]
    assert "default-src 'none'" in policy
    assert "unsafe" not in policy
    assert "nan" not in re.sub(r"<[^>]+>", " ", r.text).lower().split()


def test_the_pages_say_conditions_index_and_show_how_often_falls_followed(
    client: TestClient,
) -> None:
    for path in PATHS:
        text = client.get(path).text
        assert "Correction Risk" not in text, path
        assert "volatility alone" not in text, path
        assert "Bear Risk" not in text, path
    for path in ("/", "/scores/correction_risk", "/time-machine?date=2008-06-06"):
        text = client.get(path).text
        assert "Conditions index" in text
        assert "no proven skill at predicting falls" in text
        assert all(f"Within {h}" in text for h in ("1 month", "3 months", "12 months"))
    assert "Not a forecast" in client.get("/scores/correction_risk").text
    for other in ("recession_risk", "bottoming", "rebound"):
        text = client.get(f"/scores/{other}").text
        assert "How often a fall followed" not in text, other
        assert "How often the event followed" in text, other
    # Once is enough: the 12-month share stands with the shorter ones, not in the table too.
    assert "How often the event followed" not in client.get("/scores/correction_risk").text


def test_recession_risk_is_a_marked_chance_wherever_it_stands(
    client: TestClient, data: pages.AppData
) -> None:
    for path in ("/", "/scores/recession_risk", "/time-machine?date=2008-06-06"):
        text = client.get(path).text.lower()
        assert "one input, not yet tested after 1999" in text, path
    text = re.sub(r"<[^>]+>", " ", client.get("/scores/recession_risk").text)
    # The sentence beside the figure carries it too, not only the table.
    assert "(one input, not yet tested after 1999)" in client.get("/").text
    # The curve ends at -1: 1 / (1 + e^-2) = 88%, 68 points above how often one followed, 20%.
    assert "88%" in text
    assert "its normal is 20%" in text
    assert "+68.1" in text
    assert "\u22121.00 points" in text
    assert "percentile" not in text
    # The chart's own lines: normal at 20 and elevated from 30, not the ranks' 50 and 60.
    assert "Normal 20" in text
    assert "Elevated from 30" in text
    assert "Normal 50" in client.get("/scores/bottoming").text
    row = pages.score_row(data, "recession_risk", data.week(None))
    assert (row["level"], row["vs"], row["state"], row["kind"]) == (
        "88%", "+68.1", "Elevated", "risk",
    )  # fmt: skip
    # At a curve of +3 the chance is a quarter of a percent: neither zero nor near normal.
    early = pages.score_row(data, "recession_risk", pd.Timestamp("2002-01-04"))
    assert (early["level"], early["state"]) == ("<1%", "Below normal")
    # The average of its indicators keeps another name where weeks are matched.
    assert pages.MATCHED["recession_risk"] != pages.NAMES["recession_risk"]


def test_a_chance_is_elevated_ten_points_above_its_own_normal() -> None:
    for level, want in ((29.9, "Near normal"), (30.0, "Elevated"), (10.0, "Below normal"),
                        (10.1, "Near normal"), (55.0, "Elevated")):  # fmt: skip
        assert pages.state("recession_risk", level, 0.0, 20.0)[0] == want
    assert [pages.percent(x) for x in (0.4, 1.0, 16.7, 99.0, 99.6)] == [
        "<1%", "1%", "17%", "99%", ">99%",
    ]  # fmt: skip
    assert pages.percent(float("nan")) == "\u2013"


def test_a_week_without_the_curve_says_not_published(data: pages.AppData) -> None:
    week = data.week(None)
    blank = data.recession.copy()
    blank.loc[week, ["level", "curve"]] = np.nan
    s = pages.snapshot(replace(data, recession=blank), week, "2y", False)
    row = s["recession"]
    assert isinstance(row, dict)
    assert (row["level"], row["state"]) == ("\u2013", "Not published")


def test_how_often_falls_followed_by_hand(data: pages.AppData) -> None:
    """Sixty weekly closes at 100 with one fall to 89 on the 40th Friday, over at once."""
    weeks = pd.date_range("2002-01-04", periods=60, freq="W-FRI").as_unit("s")
    days = pd.bdate_range(weeks[0], weeks[-1]).as_unit("s")
    spx = pd.Series(100.0, index=days)
    spx = spx.where(days != weeks[39], 89.0)
    prices = pd.DataFrame({"spx": spx, "ndx": 100.0})
    normal = pd.DataFrame({"normal_level": 33.0}, index=weeks)
    deep = pd.DataFrame({"normal_level": 9.0}, index=weeks)
    known = {**data.readouts, "correction_risk": normal, "bear_risk": deep}
    d = replace(data, prices=prices, readouts=known)
    rates = d.fall_rates
    # Before the fall no week had one ahead; the day itself settles nothing that is not over.
    assert rates.loc[weeks[38], 1] == 0.0
    assert np.isnan(rates.loc[weeks[2], 1])
    for h in (1, 3):
        over = [w for w in weeks if w + pd.DateOffset(months=h) <= weeks[-1]]
        hit = [w for w in over if w < weeks[39] <= w + pd.DateOffset(months=h)]
        assert len(hit) == {1: 4, 3: 13}[h]
        assert rates.loc[weeks[-1], h] == pytest.approx(100 * len(hit) / len(over))
    assert (rates[12] == 33.0).all()
    one, three = (f"{rates[h].iloc[-1]:.0f}%" for h in (1, 3))
    assert pages.falls(d, weeks[-1]) == [
        ("Within 1 month", one), ("Within 3 months", three), ("Within 12 months", "33%"),
        ("Twice as deep, within 12 months", "9%"),
    ]  # fmt: skip
    assert len({one, three, "33%"}) == 3
    # The Nasdaq counts on its own from 15%: a fall to 84 is the same event, one to 86 is none.
    for low, same in ((84.0, True), (86.0, False)):
        ndx = pd.Series(100.0, index=days).where(days != weeks[39], low)
        alone = replace(d, prices=pd.DataFrame({"spx": 100.0, "ndx": ndx})).fall_rates
        if same:
            pd.testing.assert_frame_equal(alone, rates)
        else:
            assert (alone[[1, 3]].dropna() == 0.0).all(axis=None)
    # As known then: later prices change no earlier week.
    short = replace(d, prices=prices.loc[: weeks[45]])
    pd.testing.assert_frame_equal(short.fall_rates.loc[: weeks[45]], rates.loc[: weeks[45]])


def test_only_this_machines_names_are_answered(folder: Path) -> None:
    with TestClient(create_app(folder, folder), base_url="http://evil.example") as c:
        assert c.get("/").status_code == 400


def test_a_page_for_a_past_week_is_the_same_when_later_data_do_not_exist(
    tmp_path: Path, data: pages.AppData
) -> None:
    write_app(tmp_path, 400)
    short = pages.load(tmp_path)
    for i in (300, 351, 399):
        week = short.readouts["correction_risk"].index[i]
        assert pages.snapshot(short, week, "2y", True) == pages.snapshot(data, week, "2y", True)
        for s in build.OWN_SCORES:
            assert pages.indicators(short, s, week) == pages.indicators(data, s, week)


def test_the_percentiles_shown_average_to_their_category(data: pages.AppData) -> None:
    # spec/07: a category is the plain average of its members, each turned so that 100 is its
    # warning side. An indicator shown without its turn (as all were at first) breaks this.
    turned = 0
    for s in build.OWN_SCORES:
        week = data.weeks[-1]
        shown = pd.DataFrame(pages.indicators(data, s, week))
        turned += int(shown["turned"].sum())
        for cat, group in shown.groupby("category"):
            key = next(k for k, v in pages.CATEGORIES.items() if v == cat)
            want = float(data.scores[s][f"cat:{key}"].loc[week])
            assert abs(group["pct"].astype(float).mean() - want) <= 0.51, (s, cat)
    assert turned > 0


def test_a_turned_indicators_change_has_the_turned_sign(data: pages.AppData) -> None:
    week = data.weeks[-1]
    t = data.scores["correction_risk"].loc[:week, "pct:excess_cape_yield"]
    row = next(x for x in pages.indicators(data, "correction_risk", week)
               if x["id"] == "excess_cape_yield")  # fmt: skip
    assert row["turned"]
    assert float(str(row["pct"])) == round(100 - t.iloc[-1])
    assert row["d4"] == pages.num(t.iloc[-5] - t.iloc[-1], 0, True)


def test_a_resting_score_shows_no_distance_from_normal(data: pages.AppData) -> None:
    for week in data.weeks[::20]:
        below = float(str(pages.market(data, week)["below"]))
        for s in build.OWN_SCORES:
            if s == pages.CHANCE:
                shown = dict(pages.chance_reading(data, week))["Above or below that, points"]
            else:
                shown = dict(pages.reading(data, s, week))["Above or below normal (50)"]
            rests = s in ("bottoming", "rebound") and below < 0.10
            missing = np.isnan(data.table(s)["level"].loc[week])
            assert (shown == "\u2013") == (rests or missing), (s, week)
            assert shown == pages.score_row(data, s, week)["vs"]


def test_bottoming_and_rebound_pages_are_not_in_the_risk_colour(client: TestClient) -> None:
    quiet = {s: 'class="page quiet"' in client.get(f"/scores/{s}").text for s in build.OWN_SCORES}
    assert quiet == {s: s in ("bottoming", "rebound") for s in build.OWN_SCORES}


def test_the_time_machine_always_says_backtest_and_hides_what_followed(client: TestClient) -> None:
    for q in ("", "?date=2009-03-06", "?date=1900-01-01", "?date=2999-01-01"):
        text = client.get("/time-machine" + q).text
        assert "Backtest: what the model would have said" in text
        assert "What followed is hidden" in text
        assert "Worst point against this date" not in text
    assert "Worst point" in client.get("/time-machine?date=2009-03-06&followed=true").text


def test_bear_risk_has_no_page_of_its_own(client: TestClient) -> None:
    assert client.get("/scores/bear_risk").status_code == 422


def test_bad_input_is_refused(client: TestClient) -> None:
    for path in ("/scores/theme_stress", "/?range=3y", "/time-machine?date=yesterday"):
        assert client.get(path).status_code == 422


def test_pages_asked_for_at_once_right_after_a_start_all_answer(folder: Path) -> None:
    # Two threads reading the files at once broke DuckDB's shared connection.
    with (
        TestClient(create_app(folder, folder), base_url="http://127.0.0.1") as c,
        ThreadPoolExecutor(8) as pool,
    ):
        assert [r.status_code for r in pool.map(c.get, ["/"] * 8)] == [200] * 8


def test_a_rebuild_is_shown_without_a_restart(tmp_path: Path) -> None:
    write_app(tmp_path, 400)
    with TestClient(create_app(tmp_path, tmp_path), base_url="http://127.0.0.1") as c:
        before = c.get("/health").json()
        write_app(tmp_path, 401)
        assert c.get("/health").json() != before


@pytest.mark.parametrize(
    ("score", "level", "below", "want"),
    [
        ("correction_risk", 60.0, 0.0, ("Elevated", "risk")),
        ("correction_risk", 59.9, 0.0, ("Near normal", "calm")),
        ("correction_risk", 40.1, 0.0, ("Near normal", "calm")),
        ("correction_risk", 40.0, 0.0, ("Below normal", "calm")),
        ("correction_risk", np.nan, 0.0, ("Not published", "none")),
        ("bottoming", 95.0, 0.099, ("Resting", "none")),
        ("bottoming", 95.0, 0.10, ("Elevated", "calm")),  # never the risk colour
    ],
)
def test_states_follow_the_written_rule(
    score: str, level: float, below: float, want: tuple[str, str]
) -> None:
    assert pages.state(score, level, below) == want


def test_the_verdict_matches_level_slope_and_acceleration() -> None:
    def say(level: float, slope: float, accel: float, past: bool = False) -> str:
        row = pd.Series({"level": level, "slope_13w": slope, "acceleration": accel})
        return pages.verdict(row, past)

    assert say(85, 1, 1) == (
        "The Conditions index is well above its normal level, and has risen over 13 weeks, "
        "faster than before."
    )
    assert "but has fallen over 13 weeks, faster than before" in say(65, -1, -1)
    assert "but more slowly than before" in say(65, 1, -1)
    assert "was below its normal level, and had fallen" in say(30, -1, 1, past=True)
    assert say(50, np.nan, np.nan) == "The Conditions index is near its normal level."
    assert "not published" in say(np.nan, 1, 1)


def test_what_followed_counts_from_the_chosen_day(data: pages.AppData) -> None:
    week = data.weeks[100]
    days = pd.bdate_range(week, periods=300).as_unit("s")
    closes = pd.Series(100.0, index=days)
    closes.iloc[10:] = 90.0  # exactly 10% down: counts
    closes.iloc[20:] = 80.1  # not quite 20%
    prices = pd.DataFrame({"spx": closes})
    months = pd.date_range(week - pd.DateOffset(months=3), periods=12, freq="MS")
    usrec = pd.Series(0.0, index=months)
    usrec.iloc[6:] = 1.0
    out = pages.followed(replace(data, prices=prices, usrec=usrec), week)
    rows = dict(out["rows"])  # type: ignore[call-overload]
    assert rows["Down 10% or more from this date"] == f"yes, by {days[10]:%-d %B %Y}"
    assert rows["Down 20% or more from this date"] == "no"
    assert rows["First month of a recession"] == f"{months[6]:%B %Y}"
    assert rows["Worst point against this date"] == "\u221220%"
    assert out["whole"]
    cut = replace(data, prices=prices.iloc[:50], usrec=usrec)
    assert not pages.followed(cut, week)["whole"]
    assert dict(pages.followed(cut, week)["rows"])["Down 20% or more from this date"] == "not yet"  # type: ignore[call-overload]


def test_the_points_shown_add_up_to_the_change(data: pages.AppData) -> None:
    for i in (300, 450, 519):
        t = data.readouts["correction_risk"]
        shown = [str(x["points"]).replace("\u2212", "-")
                 for x in pages.moved(data, "correction_risk", t.index[i])]  # fmt: skip
        assert sum(map(float, shown)) == pytest.approx(
            t["change_1w"].iloc[i], abs=0.05 * len(shown)
        )


@pytest.mark.parametrize(
    ("x", "digits", "want"),
    [(-0.04, 1, "0.0"), (0.0, 0, "0"), (-1.25, 2, "\u22121.25"), (3.0, 1, "+3.0")],
)
def test_signed_numbers(x: float, digits: int, want: str) -> None:
    assert charts.signed(x, digits) == want


def test_ordinals() -> None:
    assert [pages.ordinal(x) for x in (1, 2, 3, 11, 12, 13, 21, 89.1, 100)] == [
        "1st", "2nd", "3rd", "11th", "12th", "13th", "21st", "89th", "100th"
    ]  # fmt: skip


def test_an_axis_holds_its_data_and_a_line_breaks_at_a_gap() -> None:
    rng = np.random.default_rng(1)
    for _ in range(300):
        lo = float(rng.uniform(-50, 9000))
        hi = lo + float(10 ** rng.uniform(-3, 4))
        a, b = charts.nice_range(lo, hi)
        assert a <= lo + 1e-9
        assert b >= hi - 1e-9
    assert charts.path([0, 1, 2, 3], [5, np.nan, 7, 8]) == "M0.0 5.0 M2.0 7.0 L3.0 8.0"


# ---- the build


class _Inline:
    """A process pool that runs in this process."""

    def __init__(self, max_workers: int) -> None:
        pass

    def __enter__(self) -> "_Inline":
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    map = staticmethod(map)


def test_a_value_stored_after_a_week_was_computed_still_reaches_that_week(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Friday evening's build runs before Saturday's downloads: a figure public on Thursday is
    # not in the store yet. The next update must give what a build from scratch gives.
    stored = {"value": 1.0}

    def feature(args: tuple[str, str, object, list[date]]) -> pd.DataFrame:
        _, name, _, days = args
        v = [stored["value"] if d >= date(2020, 3, 6) else 0.0 for d in days]
        return pd.DataFrame({f"value:{name}": v, f"pct:{name}": v}, index=pd.DatetimeIndex(days))

    monkeypatch.setattr(build, "ProcessPoolExecutor", _Inline)
    monkeypatch.setattr(build, "_feature", feature)
    specs = load_indicators()
    grid = [d.date() for d in pd.date_range("2020-01-03", periods=10, freq="W-FRI")]
    build.update_features("db", specs, ["cape"], grid, tmp_path / "f.parquet", 1)
    stored["value"] = 2.0
    got, _ = build.update_features("db", specs, ["cape"], grid, tmp_path / "f.parquet", 1)
    whole, _ = build.update_features("db", specs, ["cape"], grid, tmp_path / "g.parquet", 1)
    pd.testing.assert_frame_equal(got, whole)


def test_an_update_computes_only_new_and_unsettled_weeks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[list[date]] = []

    def feature(args: tuple[str, str, object, list[date]]) -> pd.DataFrame:
        _, name, _, grid = args
        asked.append(grid)
        v = [float(d.toordinal()) for d in grid]
        idx = pd.DatetimeIndex(grid)
        return pd.DataFrame({f"value:{name}": v, f"pct:{name}": v}, index=idx)

    monkeypatch.setattr(build, "ProcessPoolExecutor", _Inline)
    monkeypatch.setattr(build, "_feature", feature)
    specs = load_indicators()
    grid = [d.date() for d in pd.date_range("2020-01-03", periods=10, freq="W-FRI")]
    path = tmp_path / "f.parquet"
    build.update_features("db", specs, ["cape"], grid[:7], path, 1)
    asked.clear()
    got, n = build.update_features("db", specs, ["cape"], grid, path, 1)
    # Three new weeks, and the one before them that is less than 28 days old.
    assert n == 4
    assert all(g == grid[6:] for g in asked)
    whole, _ = build.update_features("db", specs, ["cape"], grid, tmp_path / "g.parquet", 1)
    pd.testing.assert_frame_equal(got, whole)
    pd.testing.assert_frame_equal(build.read_frame(path), whole, check_names=False)
    with pytest.raises(DataError, match="indicators differ"):
        build.update_features("db", specs, ["cape", "nfci"], [*grid, date(2020, 3, 20)], path, 1)


def test_the_store_is_free_during_a_build_and_the_copy_goes_away(tmp_path: Path) -> None:
    from second_derivative.store.schema import connect

    db = tmp_path / "s.duckdb"
    connect(db).close()
    with build.store_copy(db, tmp_path / "w") as copy:
        connect(db).close()  # a job can open the real store meanwhile
        connect(copy).close()
    assert not list((tmp_path / "w").iterdir())
    with pytest.raises(RuntimeError), build.store_copy(db, tmp_path / "w"):
        raise RuntimeError
    assert not list((tmp_path / "w").iterdir())


def test_a_dirty_checkout_never_names_a_folder(tmp_path: Path) -> None:
    assert build.folder(tmp_path, "abc-dirty") is None
    assert build.folder(tmp_path, None) is None
    assert build.folder(tmp_path, "abc") == tmp_path / "derived" / "web" / "abc"


def test_no_app_data_says_what_to_run(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="sd ui-data"):
        pages.load(tmp_path)


def test_a_folder_from_before_this_version_says_what_to_run(folder: Path, tmp_path: Path) -> None:
    old = tmp_path / "old"
    shutil.copytree(folder, old)
    (old / build.RECESSION).unlink()
    with TestClient(create_app(old, old), base_url="http://127.0.0.1") as c:
        for path in ("/", "/scores/recession_risk", "/evidence", "/health"):
            r = c.get(path)
            assert r.status_code == 503, path
            assert "sd ui-data" in r.text


def test_a_whole_build_writes_the_chance_the_pages_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`build_all` on made-up inputs from 1950, with only the store's reads replaced."""
    as_of = date(2002, 6, 28)
    grid = pd.DatetimeIndex(bl.grid(holdout(as_of))).as_unit("s")
    specs, table = load_indicators(), load_categories()
    cfg = load_scores(specs, table)
    names = sorted({i for s in build.OWN_SCORES for i in build.members_of(specs, cfg, s)})
    rng = np.random.default_rng(5)
    feats = pd.DataFrame(rng.uniform(0, 100, (len(grid), len(names))), index=grid,
                         columns=[f"pct:{n}" for n in names])  # fmt: skip
    for v in build.VOL:
        feats[f"value:{v}"] = 0.3
    labels = pd.DataFrame(0.0, index=grid, columns=list(rr.SCORES))
    labels["recession_risk"] = (np.arange(len(grid)) % 300 < 50).astype("float64")
    labels["correction_risk"] = (np.arange(len(grid)) % 170 < 60).astype("float64")
    feats["value:curve_10y3m"] = 1.0 - labels["recession_risk"] + rng.normal(0, 1, len(grid))
    days = pd.bdate_range("1950-01-03", as_of).as_unit("s")
    closes = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), index=days)
    months = pd.date_range("1949-01-01", as_of, freq="MS").as_unit("s")

    def read(_con: object, series: str, _as_of: date) -> pd.DataFrame:
        return pd.DataFrame({"value": 0.0}, index=months) if "USREC" in series else (
            closes.to_frame("value"))  # fmt: skip

    monkeypatch.setattr(build, "update_features", lambda *_: (feats, len(grid)))
    monkeypatch.setattr(build, "score_labels", lambda *_: labels.copy())
    monkeypatch.setattr(build, "asof", read)
    monkeypatch.setattr(build, "volatility_history", lambda *_: closes.to_frame("implied_30"))
    monkeypatch.setattr(build, "load_tags", lambda _episodes: {})
    monkeypatch.setattr(build, "analog_record", lambda *_: {"matches": []})
    db = tmp_path / "empty.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE observations (ingested_at TIMESTAMP)")
    con.close()
    monkeypatch.setattr(build, "connect", lambda path: duckdb.connect(str(path)))
    out = tmp_path / "app"
    build.build_all(str(db), out, specs, cfg, table, as_of, datetime(2002, 6, 28), "abc", 1)
    got = build.read_frame(out / build.RECESSION)
    normal = build.read_frame(out / "readouts" / "recession_risk.parquet")["normal_level"]
    want = recession.shown(feats["value:curve_10y3m"], labels["recession_risk"], normal)
    pd.testing.assert_frame_equal(got, want, check_names=False, check_freq=False)
    # The made-up curve is low before the made-up events, so the chance must tell them apart.
    late = got["level"].loc["1970":]
    event = labels["recession_risk"].loc["1970":] == 1
    assert late[event].mean() > late[~event].mean() + 10
    with TestClient(create_app(out, out), base_url="http://127.0.0.1") as c:
        assert "one input, not yet tested" in c.get("/").text
