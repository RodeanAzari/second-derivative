"""The pre-2000 gate of the sector risk ranking (spec/decisions.md 2026-12-29)."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import sector_ranking as rk
from second_derivative.errors import DataError

DAYS = pd.bdate_range("1965-01-01", "1999-12-31")


def _levels(vols: np.ndarray, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Sectors that follow a market plus noise of their own; `vols` is days x sectors."""
    rng = np.random.default_rng(seed)
    market = 0.008 * rng.normal(size=len(DAYS))
    own = vols * rng.normal(size=vols.shape)
    levels = pd.DataFrame(np.exp(np.cumsum(market[:, None] + own, axis=0)), index=DAYS,
                          columns=[f"s{j}" for j in range(vols.shape[1])])  # fmt: skip
    return levels, pd.Series(np.exp(np.cumsum(market)), index=DAYS)


def _moving(sectors: int = 12) -> np.ndarray:
    """Volatility that moves between sectors every two years, so no fixed list can follow it."""
    rng = np.random.default_rng(5)
    block = np.arange(len(DAYS)) // 504
    levels = np.linspace(0.003, 0.02, sectors)
    return np.stack([rng.permutation(levels) for _ in range(block[-1] + 1)])[block]


@pytest.fixture(scope="module")
def moving() -> rk.Panel:
    return rk.panel(*_levels(_moving()), rk.ONE_DAY)


def _results(p: rk.Panel) -> dict[str, rk.Result]:
    return {k: rk.score(o, p.outcome) for k, o in rk.orders(p).items()}


def test_inputs_and_outcome_match_a_direct_calculation() -> None:
    levels, market = _levels(_moving())
    p = rk.panel(levels, market, rk.SOURCE_LAG)
    t = p.outcome.index[100]
    known = levels.loc[: t - pd.Timedelta(days=75)]
    rel = (levels["s3"] / market).apply(np.log)
    past = rel.loc[: t - pd.Timedelta(days=75)].iloc[-252:]
    ahead = rel.loc[t:].iloc[1:253] - rel.loc[t]
    returns = known["s3"].pct_change()
    assert p.volatility.loc[t, "s3"] == pytest.approx(returns.iloc[-252:].std())
    assert p.fixed.loc[t, "s3"] == pytest.approx(returns.rolling(252).std().mean())
    assert p.drawdown.loc[t, "s3"] == pytest.approx(past.max() - past.iloc[-1])
    assert p.outcome.loc[t, "s3"] == pytest.approx(max(-ahead.min(), 0.0))


def test_the_outcome_covers_exactly_the_next_252_trading_days(moving: rk.Panel) -> None:
    levels, market = _levels(_moving())
    t = moving.outcome.index[100]
    i = int(DAYS.searchsorted(t))
    before = moving.outcome.loc[t, "s3"]
    for day, seen in ((i, False), (i + 252, True), (i + 253, False)):
        crash = levels.copy()
        crash.iloc[day:, 3] *= 0.2
        after = rk.panel(crash, market, rk.ONE_DAY).outcome.loc[t, "s3"]
        assert (after > before + 1.0) == seen
        if not seen:
            assert after == pytest.approx(before)


def test_a_month_end_one_day_short_of_a_full_year_ahead_is_left_out(moving: rk.Panel) -> None:
    levels, market = _levels(_moving())
    t = moving.outcome.index[100]
    i = int(DAYS.searchsorted(t))
    for days, kept in ((i + 252, False), (i + 253, True)):
        idx = rk.panel(levels.iloc[:days], market, rk.ONE_DAY).outcome.index
        assert (t in idx) == kept


def test_a_sector_without_a_full_year_ahead_is_not_ranked(moving: rk.Panel) -> None:
    levels, market = _levels(_moving())
    t = moving.outcome.index[100]
    levels.iloc[int(DAYS.searchsorted(t)) + 200 :, 3] = np.nan
    p = rk.panel(levels, market, rk.ONE_DAY)
    for frame in (p.volatility, p.drawdown, p.fixed, p.outcome):
        assert np.isnan(frame.loc[t, "s3"])
        assert frame.loc[t].notna().sum() == 11


def test_decades_and_the_20_percent_fall_by_hand() -> None:
    months = pd.DatetimeIndex(["1979-12-31", "1980-01-31", "1989-12-29", "1990-01-31"])
    up = [1.0, 2.0, 3.0]
    order = pd.DataFrame([up] * 4, index=months)
    # The riskiest third is the last column: down exp(-0.21) = 19%, then exp(-0.23) = 21%.
    falls = [[0.0, 0.1, 0.21], [0.0, 0.1, 0.23], [0.23, 0.1, 0.0], [0.0, 0.1, 0.23]]
    r = rk.score(order, pd.DataFrame(falls, index=months))
    assert r.monthly.to_list() == pytest.approx([1.0, 1.0, -1.0, 1.0])
    assert r.decades == pytest.approx({1970: 1.0, 1980: 0.0, 1990: 1.0})
    assert (r.top, r.bottom) == (0.5, 0.25)


def test_no_better_than_the_fixed_list_is_a_miss(moving: rk.Panel) -> None:
    results = _results(moving)
    results[rk.STATIC] = results[rk.RANKING]
    assert [c.met for c in rk.gate(results)] == [True, True, False]


def test_no_input_changes_when_later_prices_do() -> None:
    levels, market = _levels(_moving())
    before = rk.panel(levels, market, rk.SOURCE_LAG)
    t = before.outcome.index[200]
    changed = levels.copy()
    later = changed.index > t - pd.Timedelta(days=75)
    changed.loc[later] *= np.exp(np.random.default_rng(9).normal(size=(later.sum(), 12)))
    after = rk.panel(changed, market, rk.SOURCE_LAG)
    for name in ("volatility", "drawdown", "fixed"):
        a, b = getattr(before, name).loc[:t], getattr(after, name).loc[:t]
        pd.testing.assert_frame_equal(a, b)
    assert not before.outcome.loc[t].equals(after.outcome.loc[t])


def test_months_run_from_1970_to_the_last_with_a_full_year_ahead(moving: rk.Panel) -> None:
    idx = moving.outcome.index
    assert idx[0] == pd.Timestamp("1970-01-30")
    assert idx[-1] < DAYS[-rk.DAYS]
    assert len(idx) == len(pd.period_range("1970-01", idx[-1].strftime("%Y-%m"), freq="M"))


def test_a_ranking_that_follows_moving_risk_passes(moving: rk.Panel) -> None:
    results = _results(moving)
    assert [c.met for c in rk.gate(results)] == [True, True, True]
    assert results[rk.RANKING].top > results[rk.RANKING].bottom


def test_sectors_alike_show_no_skill() -> None:
    r = _results(rk.panel(*_levels(np.full((len(DAYS), 12), 0.01), seed=2), rk.ONE_DAY))
    assert abs(r[rk.RANKING].mean) < 0.15
    assert not all(c.met for c in rk.gate(r))


def test_the_fixed_list_wins_when_risk_never_moves() -> None:
    vols = np.tile(np.linspace(0.003, 0.02, 12), (len(DAYS), 1))
    checks = rk.gate(_results(rk.panel(*_levels(vols, seed=3), rk.ONE_DAY)))
    assert [c.met for c in checks] == [True, True, False]


@pytest.mark.parametrize(
    ("change", "met"),
    [
        ({"p": 0.05}, [False, True, True]),
        ({"p": 0.0499}, [True, True, True]),
        ({"decades": {1970: 0.2, 1980: 0.0, 1990: 0.2}}, [True, False, True]),
        ({"mean": -0.5}, [False, True, False]),
    ],
)
def test_each_condition_decides(
    moving: rk.Panel, change: dict[str, object], met: list[bool]
) -> None:
    results = _results(moving)
    results[rk.RANKING] = replace(results[rk.RANKING], **change)  # type: ignore[arg-type]  # by name
    assert [c.met for c in rk.gate(results)] == met
    text = rk.build_report(
        results, results, np.zeros(3), moving.outcome, datetime(2026, 12, 29, tzinfo=UTC), "x", "y"
    )
    assert ("**Gate: passed.**" in text) == all(met)


def test_the_placebo_finds_nothing(moving: rk.Panel) -> None:
    draws = rk.placebo(rk.ranking(moving), moving.outcome, np.random.default_rng(1), draws=30)
    assert len(draws) == 30
    assert abs(draws.mean()) < 0.03


def test_mean_test_allows_for_overlap() -> None:
    rng = np.random.default_rng(4)
    noise = rng.normal(size=600)
    assert rk.mean_test(noise + 0.2, lag=0)[1] < 0.001
    slow = np.convolve(noise, np.ones(12) / 12, mode="valid") + 0.05
    assert rk.mean_test(slow)[1] > 1.5 * rk.mean_test(slow, lag=0)[1]
    # By hand: mean 2, variance of the mean (2/3) / 3.
    mean, p = rk.mean_test(np.array([1.0, 2.0, 3.0]), lag=0)
    assert mean == 2.0
    assert p == pytest.approx(1.1045e-05, rel=1e-3)
    # Deviations -1, 0, 2, -1: 6/4 plus 2 x half of -2/4 is 1; over 4 months, z = 2 / 0.5.
    assert rk.mean_test(np.array([1.0, 2.0, 4.0, 1.0]), lag=1)[1] == pytest.approx(3.167e-05, 1e-3)


def test_too_few_sectors_or_a_missing_market_day_is_an_error() -> None:
    levels, market = _levels(_moving(sectors=9))
    with pytest.raises(DataError, match="9 sectors"):
        rk.panel(levels, market, rk.ONE_DAY)
    with pytest.raises(DataError, match="without a market return"):
        rk.panel(levels, market.drop(DAYS[500]), rk.ONE_DAY)


def test_the_shown_order_is_the_tested_one(moving: rk.Panel) -> None:
    levels, market = _levels(_moving())
    for lag in (rk.ONE_DAY, rk.SOURCE_LAG):
        p = rk.panel(levels, market, lag)
        s = rk.standing(levels, market, list(p.outcome.index), lag)
        pd.testing.assert_frame_equal(s.score, rk.ranking(p), check_freq=False)
        assert (p.outcome.index - s.last_day >= pd.Timedelta(days=lag)).all()
        assert (p.outcome.index - s.last_day <= pd.Timedelta(days=lag + 3)).all()  # weekends


def test_the_shown_order_reads_nothing_after_its_last_day() -> None:
    levels, market = _levels(_moving())
    dates = [pd.Timestamp("1990-06-15"), pd.Timestamp("1995-03-01")]
    whole = rk.standing(levels, market, dates)
    last = whole.last_day.iloc[-1]
    assert last == pd.Timestamp("1994-12-16")  # the last trading day by 75 days before
    crash = levels.copy()
    crash.loc[crash.index > last, "s3"] *= 0.1
    pd.testing.assert_frame_equal(rk.standing(crash, market, dates).score, whole.score)
    cut = rk.standing(levels.loc[:last], market.loc[:last], dates)
    pd.testing.assert_frame_equal(cut.score, whole.score)
    crash.loc[crash.index >= last, "s3"] *= 0.1
    assert not rk.standing(crash, market, dates).score.equals(whole.score)


def test_the_shown_order_needs_enough_sectors() -> None:
    levels, market = _levels(_moving(sectors=9))
    with pytest.raises(DataError, match="9 sectors"):
        rk.standing(levels, market, [pd.Timestamp("1990-06-15")])
    with pytest.raises(DataError, match="less than a year"):
        rk.standing(levels, market, [pd.Timestamp("1965-06-15")])
