"""Event library v1 (spec/09, CLAUDE.md §13 phase 3 step 1)."""

import subprocess
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative.analog.events import Decline
from second_derivative.analog.library import (
    WEEKS_AFTER_TROUGH,
    WEEKS_BEFORE_PEAK,
    Episode,
    WarningRun,
    build_episodes,
    in_recession,
    load_tags,
    read_score_cache,
    tag_names,
    warning_runs,
    weekly_history,
)
from second_derivative.backtest import events_v1_report as rep
from second_derivative.errors import ConfigError, DataError
from second_derivative.provenance import matching_cache


def bdays(values: Sequence[float], start: str = "2000-01-03") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="B"))


def usrec(
    months: dict[str, float], start: str = "1999-01-01", end: str = "2002-12-01"
) -> pd.Series:
    idx = pd.date_range(start, end, freq="MS")
    return pd.Series([months.get(f"{m:%Y-%m-%d}", 0.0) for m in idx], index=idx)


# ---- episodes


def test_build_episodes_lists_primary_and_internal_legs_once() -> None:
    # 100 -> 70 (30% primary), rally to 85 (+21%, a zigzag turn), fall to 72 (-15%), new high.
    path = [100, 90, 80, 70, 78, 85, 80, 72, 90, 101]
    eps = build_episodes("spx", bdays(path), usrec({}))
    kinds = [(e.kind, e.decline.peak_close, e.decline.trough_close) for e in eps]
    # The first leg 100 -> 70 is the same decline as the primary episode: listed once.
    assert kinds == [("episode", 100, 70), ("leg", 85, 72)]
    assert [e.id for e in eps] == ["spx-2000-01-03", "spx-leg-2000-01-10"]


def test_build_episodes_drops_declines_under_five_percent() -> None:
    eps = build_episodes("ixic", bdays([100, 95.5, 101, 94, 102]), usrec({}))
    assert [round(e.decline.depth, 2) for e in eps] == [0.07]
    assert eps[0].id.startswith("ixic-")


def test_recession_flag_counts_the_peak_month_and_not_after_the_trough() -> None:
    d = Decline(pd.Timestamp("2000-03-24"), pd.Timestamp("2000-06-15"), None, 100.0, 80.0)
    assert in_recession(d, usrec({"2000-03-01": 1.0}))  # peak's own month
    assert in_recession(d, usrec({"2000-06-01": 1.0}))  # trough's month, before the trough
    assert not in_recession(d, usrec({"2000-07-01": 1.0}))
    assert not in_recession(d, usrec({"2000-02-01": 1.0}))


# ---- tags

TAGS_OK = """
entered_at: 2026-11-27
entered_by: test
hindsight: true
episodes:
  - index: spx
    kind: episode
    peak: 2000-01-03
    trough: 2000-01-06
    tags:
      - tag: credit
        source_url: https://example.org/a
        source_title: A
        note: lenders failed
      - tag: oil
        source_url: https://example.org/b
        source_title: B
        note: oil spiked
"""


@pytest.fixture
def eps() -> list[Episode]:
    return build_episodes("spx", bdays([100, 90, 80, 70, 78, 85, 80, 72, 90, 101]), usrec({}))


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "tags.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_tags_keys_entries_by_episode_and_appends_recession(
    tmp_path: Path, eps: list[Episode]
) -> None:
    tags = load_tags(eps, write(tmp_path, TAGS_OK))
    assert list(tags) == ["spx-2000-01-03"]
    assert tag_names(eps[0], tags) == ["credit", "oil"]
    flagged = Episode("spx", "episode", eps[0].decline, recession=True)
    assert tag_names(flagged, tags) == ["credit", "oil", "recession"]
    assert tag_names(eps[1], tags) == []


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("trough: 2000-01-06", "trough: 2000-01-07", "no spx episode"),
        ("kind: episode", "kind: leg", "no spx leg"),
        ("tag: oil", "tag: credit", "repeats a tag"),
        ("tag: oil", "tag: recession", "tag"),  # recession is computed, never entered
        ("source_url: https://example.org/b", "source_url: not a url", "source_url"),
        ("hindsight: true", "hindsight: false", "hindsight"),
        ("        note: oil spiked\n", "", "note"),
    ],
)
def test_load_tags_rejects_bad_entries(
    tmp_path: Path, eps: list[Episode], old: str, new: str, reason: str
) -> None:
    assert old in TAGS_OK
    with pytest.raises(ConfigError, match=reason):
        load_tags(eps, write(tmp_path, TAGS_OK.replace(old, new)))


def test_load_tags_rejects_an_episode_listed_twice(tmp_path: Path, eps: list[Episode]) -> None:
    entry = TAGS_OK.split("episodes:\n")[1]
    with pytest.raises(ConfigError, match="listed twice"):
        load_tags(eps, write(tmp_path, TAGS_OK + entry))


# ---- weekly history


def grid(n: int = 400) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.date_range("1990-01-05", periods=n, freq="W-FRI")).as_unit("s")


def ep_at(peak: pd.Timestamp, trough: pd.Timestamp) -> Episode:
    return Episode("spx", "episode", Decline(peak, trough, None, 100.0, 80.0), False)


def test_weekly_history_spans_104_weeks_before_peak_to_52_after_trough() -> None:
    g = grid()
    values = pd.DataFrame({"correction_risk": np.arange(len(g), dtype="float64")}, index=g)
    # Peak on a Wednesday: its week is the Friday after.
    peak = g[200] - pd.Timedelta(days=2)
    h = weekly_history(ep_at(peak, g[230]), g, values)
    assert h.index[0] == g[200 - WEEKS_BEFORE_PEAK]
    assert h.index[-1] == g[230 + WEEKS_AFTER_TROUGH]
    assert len(h) == WEEKS_BEFORE_PEAK + 30 + WEEKS_AFTER_TROUGH + 1
    assert h.loc[g[200], "weeks_from_peak"] == 0
    assert h.loc[g[230], "weeks_from_trough"] == 0
    assert h.loc[g[200], "correction_risk"] == 200.0


def test_weekly_history_is_cut_at_the_grid_ends_and_leaves_missing_values_missing() -> None:
    g = grid()
    values = pd.DataFrame({"correction_risk": [1.0] * 10}, index=g[50:60])
    h = weekly_history(ep_at(g[20], g[380]), g, values)
    assert h.index[0] == g[0]
    assert h.index[-1] == g[-1]
    assert h["weeks_from_peak"].iloc[0] == -20
    assert h["correction_risk"].notna().sum() == 10


def test_weekly_history_rejects_a_peak_after_the_grid() -> None:
    g = grid(10)
    with pytest.raises(DataError, match="after the last grid week"):
        weekly_history(ep_at(g[-1] + pd.Timedelta(days=7), g[-1]), g, pd.DataFrame(index=g))


# ---- near misses


def runs_of(scores: list[float], labels: list[float]) -> list[WarningRun]:
    idx = grid(len(scores))
    return warning_runs(pd.Series(scores, index=idx), pd.Series(labels, index=idx), 70.0)


def test_warning_runs_need_13_weeks_at_or_above_the_cutoff() -> None:
    assert runs_of([70.0] * 13, [0.0] * 13)[0].weeks == 13  # the cut-off itself counts
    assert runs_of([75.0] * 12, [0.0] * 12) == []
    assert runs_of([69.99] * 20, [0.0] * 20) == []


def test_a_missing_or_low_week_splits_a_run() -> None:
    scores = [80.0] * 10 + [float("nan")] + [80.0] * 10 + [50.0] + [80.0] * 13
    out = runs_of(scores, [0.0] * len(scores))
    assert len(out) == 1
    assert out[0].start == grid(len(scores))[22]


def test_warning_run_outcomes() -> None:
    assert runs_of([80.0] * 13, [0.0] * 13)[0].outcome == "near_miss"
    assert runs_of([80.0] * 13, [0.0] * 12 + [1.0])[0].outcome == "followed"
    assert runs_of([80.0] * 13, [0.0] * 12 + [float("nan")])[0].outcome == "open"
    assert runs_of([80.0] * 13, [float("nan")] * 12 + [1.0])[0].outcome == "followed"
    assert runs_of([71.0] * 6 + [90.0] + [71.0] * 6, [0.0] * 13)[0].peak_score == 90.0


# ---- cache


def test_read_score_cache_names_scores_and_categories(tmp_path: Path) -> None:
    weeks = pd.DatetimeIndex(["1990-01-05", "1990-01-12"])
    for s in ("correction_risk", "rebound"):
        frame = pd.DataFrame(
            {"week": weeks, "score": [1.0, 2.0], "raw": [0.0, 0.0], "pct:x": [3.0, 4.0],
             "cat:credit": [5.0, 6.0]}
        )  # fmt: skip
        duckdb.from_df(frame).write_parquet(str(tmp_path / f"{s}.parquet"))
    out = read_score_cache(tmp_path, ("correction_risk", "rebound"))
    assert list(out.columns) == [
        "correction_risk", "correction_risk.credit", "rebound", "rebound.credit"
    ]  # fmt: skip
    assert out.index.dtype == "datetime64[s]"
    with pytest.raises(DataError, match="sd readouts"):
        read_score_cache(tmp_path, ("bottoming",))


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_matching_cache_is_invalidated_by_a_change_to_its_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.org")
    git(repo, "config", "user.name", "t")
    (repo / "code.py").write_text("a = 1\n")
    (repo / "other.py").write_text("b = 1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "one")
    first = git(repo, "rev-parse", "HEAD")
    root = tmp_path / "cache"
    (root / first).mkdir(parents=True)
    monkeypatch.chdir(repo)
    # A later commit touching only other files reuses the cache.
    (repo / "other.py").write_text("b = 2\n")
    git(repo, "commit", "-qam", "two")
    assert matching_cache(root, ["code.py"]) == root / first
    # An uncommitted change to an input invalidates it.
    (repo / "code.py").write_text("a = 2\n")
    assert matching_cache(root, ["code.py"]) is None
    assert matching_cache(tmp_path / "nothing", ["code.py"]) is None


# ---- report


def test_report_lists_episodes_tags_and_near_misses(tmp_path: Path, eps: list[Episode]) -> None:
    spx = bdays([100, 90, 80, 70, 78, 85, 80, 72, 90, 101] * 1 + [101.0 + i for i in range(300)])
    g = rep.grid_of(spx)
    scores = pd.DataFrame(
        {"correction_risk": 80.0, "correction_risk.credit": 50.0, "recession_risk": 10.0,
         "bottoming": 10.0, "rebound": 10.0},
        index=g,
    )  # fmt: skip
    inputs = rep.Inputs(
        spx=spx,
        ndx=spx.iloc[2:],
        usrec=usrec({}, end="2002-01-01"),
        scores=scores,
        cache="test-cache",
        tags=load_tags(eps, write(tmp_path, TAGS_OK)),
        fragile_cutoff_pct=70.0,
        as_of=date(2001, 3, 1),
        generated_at=datetime(2001, 3, 1, tzinfo=UTC),
        snapshot="-",
    )
    text = rep.build_report(inputs)
    assert "`spx-2000-01-03`" in text
    assert "`spx-leg-2000-01-10`" in text
    assert "[A](https://example.org/a)" in text
    assert "| credit, oil |" in text
    # One run spanning the grid; its last weeks' 12-month labels are still open.
    assert "1 runs of 13+ weeks: 0 near misses, 0 followed by a 10% decline, 1 with labels" in text
    assert "test-cache" in text


def test_the_committed_tags_file_validates() -> None:
    import yaml

    from second_derivative.analog.library import TAGS_PATH, TagsFile

    cfg = TagsFile.model_validate(yaml.safe_load(TAGS_PATH.read_text(encoding="utf-8")))
    assert cfg.hindsight is True
    keys = [(e.kind, e.peak, e.trough) for e in cfg.episodes]
    assert len(set(keys)) == len(keys)
    assert all(len(e.tags) <= 3 for e in cfg.episodes)
