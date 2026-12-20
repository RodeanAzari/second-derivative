"""Phase-3d gate (3d step 7): tests, grade, misses and calculator grading."""

import math
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.conventions.calendar import trading_days
from second_derivative.errors import ValidationError
from second_derivative.volatility import evaluate as ev
from second_derivative.volatility import forecast as fc
from second_derivative.volatility import gate as vg
from second_derivative.volatility import gate_report as gr
from second_derivative.volatility import touch as vt
from test_vol_report import full_run  # noqa: F401  # fixture

PUBLISHED = {9: "vol_implied", 30: "vol_implied", 93: "vol_implied"}


def test_benchmark_and_coverage_tests(full_run: fc.WalkForward) -> None:  # noqa: F811
    dm = vg.benchmark_tests(full_run.forecasts, PUBLISHED)
    assert len(dm) == 6
    assert set(dm["against"]) == {"vol_ewma", "vol_garch"}
    assert (dm["beats"] == (dm["p"] < fc.BEATS_P)).all()
    cov = vg.coverage_tests(full_run.forecasts, PUBLISHED)
    assert len(cov) == 6
    assert (cov["p_holm"] >= cov["p"] - 1e-12).all()
    assert (cov["rejects"] == (cov["p_holm"] <= vg.GATE_ALPHA)).all()


def test_met_needs_every_test() -> None:
    dm = pd.DataFrame({"beats": [True, True]})
    cov = pd.DataFrame({"rejects": [False, False]})
    assert gr.met(dm, cov)
    assert not gr.met(dm.assign(beats=[True, False]), cov)
    assert not gr.met(dm, cov.assign(rejects=[False, True]))


def test_grade_of_vol_implied_rests_on_its_range(full_run: fc.WalkForward) -> None:  # noqa: F811
    cov = vg.coverage_tests(full_run.forecasts, PUBLISHED)
    g = vg.grade(full_run.forecasts[30], "vol_implied", 30, cov)
    assert g.skill == pytest.approx(0.0)
    assert g.q == 0.0
    assert g.s == 0.0
    share = float(vg.range_hits(full_run.forecasts[30], "vol_implied", 30).mean())
    cv = max(0.0, min(1.0, 1 - abs(share - 0.20) / 0.15))
    if (cov.loc[cov["window"] == 30, "p"] <= 0.05).any():
        cv = min(cv, 0.5)
    assert g.cv == pytest.approx(cv)
    assert g.accuracy == pytest.approx(40 * cv)
    assert g.letter == ("C" if 40 * cv >= 25 else "U")


def test_grade_rewards_a_better_forecast(full_run: fc.WalkForward) -> None:  # noqa: F811
    frame = full_run.forecasts[30].copy()
    rng = np.random.default_rng(1)
    # A rung that knows the realised variance up to small noise: clearly better than implied.
    frame["vol_har:mean"] = frame["target"] * np.exp(rng.normal(0, 0.05, len(frame)))
    cov = vg.coverage_tests({30: full_run.forecasts[30]}, {30: "vol_implied"})
    g = vg.grade(frame, "vol_har", 30, cov.assign(p=1.0))
    assert g.skill > 0.5
    assert g.skill_10 > 0.1
    assert g.q == 1.0
    assert g.s == 1.0


def test_touch_outcome_by_hand() -> None:
    days = pd.DatetimeIndex(trading_days(date(2015, 3, 2), date(2015, 3, 10)))
    # From 2 March's close, log returns -0.02, +0.01, -0.045: cumulative -0.055, a 5.4% fall.
    returns = pd.Series([0.0, -0.02, 0.01, -0.045, 0.0, 0.0, 0.0], index=days)
    as_of = days[0]
    assert vg.touch_outcome(returns, as_of, -5.0, date(2015, 3, 5))
    assert not vg.touch_outcome(returns, as_of, -5.0, date(2015, 3, 4))
    assert not vg.touch_outcome(returns, as_of, 3.0, date(2015, 3, 10))
    with pytest.raises(Exception, match="no closes"):
        vg.touch_outcome(returns, days[-1], -5.0, date(2015, 3, 10))


def test_score_cells_and_reliability_by_hand() -> None:
    rows = pd.DataFrame(
        {
            "level_pct": [-5.0, -5.0, 5.0, 5.0],
            "days": [30] * 4,
            "model": [0.8, 0.2, 0.5, 0.5],
            "implied": [0.5, 0.5, 0.5, 0.5],
            "ewma": [1.0, 0.0, 0.0, 1.0],
            "touched": [True, False, True, False],
        }
    )
    cells = vg.score_cells(rows)
    below = cells.loc[cells["level_pct"] == -5.0].iloc[0]
    # Model Brier: ((0.8 - 1)^2 + 0.2^2) / 2 = 0.04; implied 0.25; BSS 1 - 0.04 / 0.25 = 0.84.
    assert below["brier_model"] == pytest.approx(0.04)
    assert below["brier_implied"] == pytest.approx(0.25)
    assert below["bss_vs_implied"] == pytest.approx(0.84)
    pooled = cells.loc[cells["level_pct"].isna()].iloc[0]
    assert pooled["n"] == 4
    # Clipped at 1e-4: the ewma column's misses cost about ln(1e4) each.
    assert pooled["logloss_ewma"] > 4.0
    table = vg.reliability(rows)
    assert table["tenth"].tolist() == [2, 5, 8]
    assert table.loc[table["tenth"] == 5, "observed"].iloc[0] == pytest.approx(0.5)


def test_grading_dates_are_fridays_with_complete_windows() -> None:
    sessions = pd.DatetimeIndex(trading_days(date(1989, 12, 1), date(1999, 12, 31))).as_unit("s")
    dates = vg.grading_dates(sessions)
    assert (dates.day_of_week == 4).all()
    assert dates.min() >= pd.Timestamp("1990-01-01")
    assert (dates + pd.Timedelta(days=93)).max() <= pd.Timestamp("1999-12-31")


def test_conditions_and_misses(full_run: fc.WalkForward) -> None:  # noqa: F811
    frame = full_run.forecasts[30]
    common = fc.common_rows(frame, (*fc.LADDER, *fc.BRANCHES))
    events = np.arange(len(common)) % 3
    table = vg.condition_table(frame, "vol_implied", ["vol_implied", "vol_ewma"], events)
    rows = dict(zip(table["condition"], table["rows"], strict=True))
    assert rows["calm start"] + rows["middle start"] + rows["stressed start"] == len(common)
    assert rows["no scheduled event"] == int((events == 0).sum())
    implied = pd.Series(20.0, index=frame.index)
    misses = vg.largest_misses(frame, "vol_implied", 30, implied)
    assert len(misses) == vg.MISSES
    assert misses["as_of"].is_monotonic_increasing
    all_rows = frame[["vol_implied:median", "target"]].dropna()
    spaced = all_rows.loc[ev.non_overlapping(pd.DatetimeIndex(all_rows.index), 30)]
    worst = np.abs(np.log(spaced["target"] / spaced["vol_implied:median"])).max()
    assert np.abs(misses["log_error"]).max() == pytest.approx(worst)


def test_calculator_rows_and_report(full_run: fc.WalkForward) -> None:  # noqa: F811
    inputs_days = pd.DatetimeIndex(trading_days(date(1985, 1, 2), date(1999, 12, 31)))
    rng = np.random.default_rng(2)
    returns = pd.Series(rng.normal(0, 0.01, len(inputs_days)), index=inputs_days)
    stamp = pd.Timestamp("1995-06-02")
    model = vt.option_surface(dict.fromkeys(vg.GRID_CALENDAR_DAYS, 15.0), stamp.date())
    rows = vg.calculator_rows(stamp, model, 15.0, 0.0225, returns)
    assert len(rows) == 21
    # Same 15% volatility for the model stand-in, implied and ewma: identical chances.
    assert all(math.isclose(r["model"], r["implied"]) for r in rows)
    assert all(math.isclose(r["model"], r["ewma"]) for r in rows)
    table = pd.DataFrame(rows)
    cov = vg.coverage_tests(full_run.forecasts, PUBLISHED)
    g = gr.GateInputs(
        published=PUBLISHED,
        dm=vg.benchmark_tests(full_run.forecasts, PUBLISHED),
        coverage=cov,
        grades={d: vg.grade(full_run.forecasts[d], "vol_implied", d, cov) for d in PUBLISHED},
        against_implied=pd.DataFrame(
            [
                {
                    "window": 30,
                    "rung": "vol_har",
                    "qlike": 0.2,
                    "qlike_implied": 0.21,
                    "skill": 0.05,
                    "p_rung": 0.3,
                    "p_implied": 0.7,
                }
            ]
        ),
        conditions={},
        misses={
            30: vg.largest_misses(
                full_run.forecasts[30],
                "vol_implied",
                30,
                pd.Series(20.0, index=full_run.forecasts[30].index),
            )
        },
        cells=vg.score_cells(table),
        reliability={"model": vg.reliability(table)},
        calculator_dates=1,
    )
    text = gr.build_report(g, datetime(2026, 12, 18, tzinfo=UTC), "-", "abc1234")
    assert ("**Gate (spec/20.5): met.**" in text) == gr.met(g.dm, g.coverage)
    assert "## The 20 largest misses, 30-day window" in text
    assert "Pooled over the 21 cells" in text


def _controlled(n_outside_share: float, seed: int = 3) -> pd.DataFrame:
    """Daily rows 1990-1999 with every rung, target and a vol_implied range whose misses we set."""
    days = pd.DatetimeIndex(trading_days(date(1990, 1, 2), date(1999, 12, 31)))
    rng = np.random.default_rng(seed)
    target = np.exp(rng.normal(-3.5, 0.4, len(days)))
    cols: dict[str, np.ndarray] = {"target": target}
    for m in (*fc.LADDER, *fc.BRANCHES):
        noisy = target * np.exp(rng.normal(0, 0.5, len(days)))
        cols[f"{m}:mean"] = noisy
        cols[f"{m}:median"] = noisy
    miss = rng.uniform(size=len(days)) < n_outside_share
    for m in ("vol_implied", "vol_har"):
        cols[f"{m}:low"] = np.where(miss, target * 1.5, target * 0.5)
        cols[f"{m}:high"] = target * 2.0
    return pd.DataFrame(cols, index=days)


def test_a_range_that_always_misses_is_rejected() -> None:
    frame = _controlled(1.0)
    cov = vg.coverage_tests({30: frame}, {30: "vol_implied"})
    assert cov.loc[cov["test"] == "Kupiec", "rejects"].all()
    hits = vg.range_hits(frame, "vol_implied", 30)
    rows = frame.loc[frame.index >= pd.Timestamp("1992-01-01")]
    assert len(hits) == len(ev.non_overlapping(pd.DatetimeIndex(rows.index), 30))


def test_cv_is_capped_when_coverage_rejects() -> None:
    frame = _controlled(0.20)
    share = float(vg.range_hits(frame, "vol_implied", 30).mean())
    cv = max(0.0, 1 - abs(share - 0.20) / 0.15)
    assert cv > 0.5
    passing = pd.DataFrame({"window": [30, 30], "p": [0.5, 0.5]})
    assert vg.grade(frame, "vol_implied", 30, passing).cv == pytest.approx(cv)
    failing = passing.assign(p=[0.5, 0.01])
    assert vg.grade(frame, "vol_implied", 30, failing).cv == 0.5


def test_q_uses_the_pessimistic_skill_and_s_needs_both_halves() -> None:
    frame = _controlled(0.2)
    # Slightly better than implied, with noise: skill about 7%, its 10th percentile lower.
    rng = np.random.default_rng(9)
    frame["vol_har:mean"] = (
        frame["target"] ** 0.05
        * frame["vol_implied:mean"] ** 0.95
        * np.exp(rng.normal(0, 0.08, len(frame)))
    )
    passing = pd.DataFrame({"window": [30, 30], "p": [0.5, 0.5]})
    g = vg.grade(frame, "vol_har", 30, passing)
    assert 0 < g.skill_10 < g.skill < 0.10
    assert g.q == pytest.approx(g.skill_10 / 0.10)
    # Better only in 1990-1994: one half of two, so S = 2 x 0.5 - 1 = 0.
    late = frame.index >= pd.Timestamp("1995-01-01")
    frame.loc[late, "vol_har:mean"] = frame.loc[late, "vol_implied:mean"] * 1.5
    assert vg.grade(frame, "vol_har", 30, passing).s == 0.0


def test_a_dip_that_recovers_still_touches() -> None:
    days = pd.DatetimeIndex(trading_days(date(2015, 3, 2), date(2015, 3, 6)))
    returns = pd.Series([0.0, -0.06, 0.06, 0.0, 0.0], index=days)
    assert vg.touch_outcome(returns, days[0], -5.0, date(2015, 3, 6))


def test_misses_are_ranked_by_absolute_error_and_events_split() -> None:
    frame = _controlled(0.2)
    misses = vg.largest_misses(frame, "vol_implied", 30, pd.Series(20.0, index=frame.index))
    rows = frame[["vol_implied:median", "target"]]
    rows = rows.loc[ev.non_overlapping(pd.DatetimeIndex(rows.index), 30)]
    err = pd.Series(
        np.abs(np.log(rows["target"].to_numpy() / rows["vol_implied:median"].to_numpy())),
        index=rows.index,
    )
    assert set(misses["as_of"]) == set(err.sort_values(ascending=False).index[: vg.MISSES])
    common = fc.common_rows(frame, (*fc.LADDER, *fc.BRANCHES))
    events = np.arange(len(common)) % 3
    table = vg.condition_table(frame, "vol_implied", ["vol_implied"], events)
    rows_by = dict(zip(table["condition"], table["rows"], strict=True))
    assert rows_by["with a scheduled event"] == int((events > 0).sum())


# Holdout parameters (phase 4): the defaults above are the training gate; these move it.


def test_benchmark_tests_can_ignore_a_rung_without_forecasts() -> None:
    frame = _controlled(0.2)
    frame["vol_har_iv_x:mean"] = np.nan  # no Correction Risk input after 1999
    with pytest.raises(ValidationError, match="no rows"):
        vg.benchmark_tests({30: frame}, {30: "vol_implied"})
    models = ("vol_implied", "vol_ewma", "vol_garch")
    dm = vg.benchmark_tests({30: frame}, {30: "vol_implied"}, models)
    assert dm["against"].tolist() == ["vol_ewma", "vol_garch"]
    full = _controlled(0.2)
    expected = vg.benchmark_tests({30: full}, {30: "vol_implied"})
    pd.testing.assert_frame_equal(dm, expected)  # same rows: only the NaN column differs


def test_range_hits_and_coverage_count_from_the_given_start() -> None:
    frame = _controlled(0.2)
    start = pd.Timestamp("1996-01-01")
    hits = vg.range_hits(frame, "vol_implied", 30, start)
    assert hits.index.min() >= start
    rows = frame.loc[frame.index >= start]
    assert len(hits) == len(ev.non_overlapping(pd.DatetimeIndex(rows.index), 30))
    cov = vg.coverage_tests({30: frame}, {30: "vol_implied"}, start)
    assert set(cov["n"]) == {len(hits)}


def test_grade_stability_uses_the_given_periods() -> None:
    frame = _controlled(0.2)
    frame["vol_har:mean"] = frame["vol_implied:mean"] * 1.5  # worse than implied everywhere
    better = frame.index < pd.Timestamp("1993-01-01")
    frame.loc[better, "vol_har:mean"] = frame.loc[better, "target"]
    passing = pd.DataFrame({"window": [30, 30], "p": [0.5, 0.5]})
    one = [(pd.Timestamp("1990-01-01"), pd.Timestamp("1993-01-01"))]
    assert vg.grade(frame, "vol_har", 30, passing, one).s == 1.0
    assert vg.grade(frame, "vol_har", 30, passing).s == 0.0


def test_grading_dates_follow_the_given_window() -> None:
    sessions = pd.DatetimeIndex(trading_days(date(2000, 1, 3), date(2027, 1, 8))).as_unit("s")
    dates = vg.grading_dates(sessions, date(2027, 1, 8), pd.Timestamp("2000-01-01"))
    assert (dates.day_of_week == 4).all()
    assert dates.min() < pd.Timestamp("2000-01-14")
    assert (dates + pd.Timedelta(days=93)).max() <= pd.Timestamp("2027-01-08")
    assert (dates + pd.Timedelta(days=100)).max() > pd.Timestamp("2027-01-08")
