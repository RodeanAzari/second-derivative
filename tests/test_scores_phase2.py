"""Recession Risk, Bottoming and Rebound (phase 2 step 2; owner decision 2026-11-25): their
member lists, the grade-weighted version and the walk-forward that decides their display."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import scores_report as sr
from second_derivative.backtest.composite_report import Run
from second_derivative.errors import ConfigError
from second_derivative.indicators.registry import load_indicators
from second_derivative.scores.composite import Member, build, rank
from second_derivative.scores.config import load_categories, load_scores
from second_derivative.validation.metrics import log_loss

DATES = pd.date_range("1950-01-06", "1999-12-31", freq="W-FRI")


def _v2() -> list[dict[str, str]]:
    with Path("reports/scorecards_v2.csv").open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["status"] == "tested" and r["tier"] != "N"]


@pytest.mark.parametrize("score", sr.SCORES)
def test_members_are_every_tested_indicator_with_a_weight_and_graded_are_a_or_b(
    score: str,
) -> None:
    # The owner's rule (2026-11-25): every indicator tested for the score whose category has a
    # weight for it, grade ignored; `graded` = the members graded A or B.
    specs = load_indicators()
    table = load_categories()
    d = load_scores(specs, table).display(score)
    w = table.weights(score)
    rows = [r for r in _v2() if r["score"] == score and w[specs[r["indicator"]].category] > 0]
    assert set(d.members) == {r["indicator"] for r in rows}
    assert set(d.graded) == {r["indicator"] for r in rows if r["grade"] in ("A", "B")}


def test_bad_new_score_configs_are_refused(tmp_path: Path) -> None:
    specs = load_indicators()
    table = load_categories()
    good = Path("config/scores.yaml").read_text(encoding="utf-8")
    for bad, error in (
        (good.replace("graded: [mood_safe_haven]", "graded: [cape]"), "not members"),
        (good.replace("    - retrace_half\n", "    - cape\n"), "not an indicator that feeds"),
        (good.replace("    - vu_ratio_off_peak\n", "    - cape\n"), "not an indicator that feeds"),
    ):
        assert bad != good
        p = tmp_path / "s.yaml"
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ConfigError, match=error):
            load_scores(specs, table, p)


def _signal(seed: int, lead: bool) -> tuple[np.ndarray, np.ndarray]:
    """Weekly label from a persistent state; x sees the state (lead) or is unrelated noise."""
    rng = np.random.default_rng(seed)
    n = len(DATES)
    s = np.empty(n)
    s[0] = 0.0
    for t in range(1, n):
        s[t] = 0.97 * s[t - 1] + rng.normal() * np.sqrt(1 - 0.97**2)
    y = (s > 0.8).astype("float64")
    x = s + 0.3 * rng.normal(size=n) if lead else rng.normal(size=n)
    return x, y


def test_a_real_signal_beats_both_baselines_and_noise_does_not() -> None:
    x, y = _signal(1, lead=True)
    noise = _signal(2, lead=False)[0]
    good = sr.score_forecast("graded", x, noise, y, DATES)
    bad = sr.score_forecast("graded", noise, x, y, DATES)
    assert good is not None
    assert bad is not None
    assert good.passes
    assert good.auc > 0.8
    assert not bad.passes  # noise against a real simple baseline
    simple = sr.score_forecast("simple", x, x, y, DATES, is_simple=True)
    assert simple is not None
    assert np.isnan(simple.dm_p_vs_simple)
    assert not simple.passes  # the simple baseline is never "the score"


def test_a_late_feature_is_compared_on_its_own_weeks_only() -> None:
    # A forecast that starts in 1985 must face base rates fitted and scored on 1985-1999 only,
    # never be credited or blamed for the weeks it did not exist.
    x, y = _signal(3, lead=True)
    late = np.where(pd.Timestamp("1985-01-01") > DATES, np.nan, x)
    f = sr.score_forecast("graded", late, np.zeros(len(x)), y, DATES)
    assert f is not None
    assert f.first >= "1985-01-01"
    # The base rate it is scored against is the walk-forward one on the masked weeks.
    yy = np.where(np.isnan(late), np.nan, y)
    base = sr.walk_forward(np.zeros(len(x)), yy, DATES)
    ok = (pd.Timestamp("1970-01-01") <= DATES) & ~np.isnan(base) & ~np.isnan(yy)
    ok &= ~np.isnan(sr.walk_forward(late, yy, DATES))
    assert f.weeks == int(ok.sum())
    assert f.log_loss_base == pytest.approx(log_loss(yy[ok], base[ok]))


def test_walk_forward_skips_years_whose_training_has_one_class() -> None:
    y = np.zeros(len(DATES))
    y[pd.Timestamp("1975-01-01") <= DATES] = np.tile([1.0, 0.0], len(DATES))[
        : int((pd.Timestamp("1975-01-01") <= DATES).sum())
    ]
    p = sr.walk_forward(np.arange(len(DATES), dtype="float64"), y, DATES)
    # Until a training window holds an event (1975 plus the 12-month purge), nothing is fit.
    assert np.isnan(p[pd.Timestamp("1977-01-01") > DATES]).all()
    assert not np.isnan(p[pd.Timestamp("1977-01-01") <= DATES]).any()
    assert np.isnan(sr.walk_forward(np.full(len(DATES), np.nan), y, DATES)).all()


def _run(pct: pd.DataFrame, members: tuple[Member, ...], weights: dict[str, float]) -> Run:
    comp = build(pct, members, weights)
    return Run(members, pct, comp, rank(comp.raw, 10))


def test_graded_version_keeps_only_graded_members_with_prior_weights() -> None:
    idx = DATES[:30]
    rng = np.random.default_rng(0)
    pct = pd.DataFrame(rng.uniform(0, 100, (30, 3)), index=idx, columns=["a", "b", "c"])
    members = (Member("a", "breadth", 1), Member("b", "breadth", -1), Member("c", "credit", 1))
    w = {"breadth": 35.0, "credit": 15.0}
    r = _run(pct, members, w)
    only_b = sr.graded_raw(r, ["b"], w)
    pd.testing.assert_series_equal(only_b, 100.0 - pct["b"], check_names=False)
    b_and_c = sr.graded_raw(r, ["b", "c"], w)
    expected = (35.0 * (100.0 - pct["b"]) + 15.0 * pct["c"]) / 50.0
    pd.testing.assert_series_equal(b_and_c, expected, check_names=False)


def test_only_the_graded_version_can_earn_a_probability() -> None:
    def fc(name: str, ok: bool) -> sr.Forecast:
        p = 0.01 if ok else 0.5
        return sr.Forecast(name, 100, "1970-01-02", 3, 0.2, 0.7, 0.4, 0.5, 0.5, 0.1, p, p)

    r = _run(pd.DataFrame({"a": [1.0]}, index=DATES[:1]), (Member("a", "breadth", 1),),
             {"breadth": 1.0})  # fmt: skip
    composite_only = sr.ScoreResult("rebound", r, (), (fc("simple", True), fc("composite", True)))
    assert not composite_only.probability  # the display composite never earns a probability
    assert sr.ScoreResult("rebound", r, ("a",), (fc("graded", True),), 0.5).probability
    assert not sr.ScoreResult("rebound", r, ("a",), (fc("graded", False),), 0.5).probability
    # Beating the baselines is not enough below the §5 publication floor.
    assert not sr.ScoreResult("rebound", r, ("a",), (fc("graded", True),), 0.35).probability


def test_graded_coverage_is_the_prior_weight_of_the_graded_categories() -> None:
    idx = DATES[:5]
    pct = pd.DataFrame({"a": 50.0, "b": 50.0, "c": 50.0}, index=idx)
    members = (Member("a", "breadth", 1), Member("b", "breadth", 1), Member("c", "credit", 1))
    w = {"breadth": 35.0, "credit": 15.0, "sentiment": 50.0}
    r = _run(pct, members, w)
    assert sr.graded_coverage(r, ["a"], w) == pytest.approx(0.35)
    assert sr.graded_coverage(r, ["a", "b", "c"], w) == pytest.approx(0.50)
    # The raw grade-weighted value is still computed, without the floor.
    assert sr.graded_raw(r, ["a"], w).notna().all()
