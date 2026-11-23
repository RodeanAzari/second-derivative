"""Custom transforms added with wave 1, batch 2 (spec/08 §8.4): hand-computed fixtures and
reference implementations."""

from functools import partial

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.indicators.custom import (
    avg_correlation,
    coppock,
    drawdown_speed,
    industry_drawdown_breadth,
    retrace_half,
    return_dispersion,
)


def _days(n: int, start: str = "2000-01-03") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def test_return_dispersion_is_the_std_of_one_month_returns() -> None:
    idx = _days(60)
    panel = pd.DataFrame(0.0, index=idx, columns=["a", "b", "c", "d"])
    t = idx[-1]
    inside = idx[idx > t - pd.DateOffset(months=1)]
    # one move each inside the last month (percent): +10, -10, +20; d flat
    panel.loc[inside[3], "a"] = 10.0
    panel.loc[inside[5], "b"] = -10.0
    panel.loc[inside[0], "c"] = 20.0
    # a move exactly a month back is the window's start close, so it is not counted
    panel.loc[idx[idx <= t - pd.DateOffset(months=1)][-1], "d"] = 50.0
    out = return_dispersion(panel, months=1, min_assets=3)
    assert out.iloc[-1] == pytest.approx(np.std([0.10, -0.10, 0.20, 0.0], ddof=1))
    assert out.loc[: idx[0] + pd.DateOffset(months=1) - pd.Timedelta(days=1)].isna().all()
    # a missing return inside the window drops that column; too few columns -> NaN
    gap = panel.copy()
    gap.loc[inside[1], ["a", "b"]] = np.nan
    assert gap.loc[inside[1]].isna().sum() == 2
    out2 = return_dispersion(gap, months=1, min_assets=2)
    assert out2.iloc[-1] == pytest.approx(np.std([0.20, 0.0], ddof=1))
    assert np.isnan(return_dispersion(gap, months=1, min_assets=3).iloc[-1])


def test_avg_correlation_matches_numpy_and_skips_gaps_and_flat_columns() -> None:
    rng = np.random.default_rng(3)
    idx = _days(40)
    common = rng.normal(size=40)
    data = {f"i{k}": common * (k + 1) * 0.3 + rng.normal(size=40) for k in range(5)}
    panel = pd.DataFrame(data, index=idx)
    out = avg_correlation(panel, window=21, min_assets=3)
    assert out.iloc[:20].isna().all()
    for i in (20, 39):
        c = np.corrcoef(panel.iloc[i - 20 : i + 1].to_numpy(), rowvar=False)
        assert out.iloc[i] == pytest.approx(c[~np.eye(5, dtype=bool)].mean())
    bad = panel.copy()
    bad["flat"] = 1.0
    bad.loc[idx[30], "i0"] = np.nan
    c = np.corrcoef(panel.iloc[19:40, 1:].to_numpy(), rowvar=False)
    got = avg_correlation(bad, window=21, min_assets=3).iloc[39]
    assert got == pytest.approx(c[~np.eye(4, dtype=bool)].mean())
    assert np.isnan(avg_correlation(bad, window=21, min_assets=5).iloc[39])


def test_industry_drawdown_breadth_counts_columns_ten_percent_below_their_high() -> None:
    idx = _days(400)
    panel = pd.DataFrame(0.0, index=idx, columns=["a", "b", "c", "d"])
    panel.iloc[300, 0] = -10.0  # a: exactly 10% below its high -> counts
    panel.iloc[300, 1] = -9.0  # b: 9% -> does not
    panel.iloc[100, 2] = 20.0  # c: rose then fell 25%: below the high inside the window
    panel.iloc[310, 2] = -25.0
    panel.iloc[10, 3] = -50.0  # d: fell long before the window; high is its later level
    out = industry_drawdown_breadth(panel, depth=0.10, months=12, min_assets=4)
    assert out.iloc[-1] == pytest.approx(0.5)
    assert out.loc[: idx[0] + pd.DateOffset(months=12) - pd.Timedelta(days=1)].isna().all()
    assert out.iloc[299] == 0.0
    # a one-day spike: counted while its close is in the window, which runs from the close
    # 12 months back (inclusive) to t
    spike = pd.DataFrame(0.0, index=_days(600), columns=["a", "b"])
    spike.iloc[100, 0] = 20.0
    spike.iloc[101, 0] = -100.0 / 6.0  # back to where it was: 1/6 below the spike
    sp = industry_drawdown_breadth(spike, depth=0.10, months=12, min_assets=2)
    leaves = spike.index[100] + pd.DateOffset(months=12)
    assert sp.loc[leaves] == pytest.approx(0.5)
    assert sp.loc[sp.index > leaves].max() == 0.0
    gap = panel.copy()
    gap.iloc[350, 0] = np.nan
    assert np.isnan(industry_drawdown_breadth(gap, 0.10, 12, 4).iloc[-1])
    assert industry_drawdown_breadth(gap, 0.10, 12, 3).iloc[-1] == pytest.approx(1 / 3)


CLOSES = [100.0, 95.0, 92.0, 89.0, 85.0, 80.0, 90.0, 91.0, 99.0, 101.0, 96.0]
#            0     1     2     3      4     5     6     7     8      9     10


def test_retrace_half_and_drawdown_speed_on_a_hand_episode() -> None:
    p = pd.Series(CLOSES, index=_days(len(CLOSES)))
    r = retrace_half(p, depth=0.10, quiet_months=12).to_numpy()
    s = drawdown_speed(p, depth=0.10, quiet_months=12).to_numpy()
    # days 0-2: no 10% decline yet; day 3 (89) is the first close 10% below 100
    np.testing.assert_allclose(r[:3], 1.0)
    np.testing.assert_allclose(s[:3], 0.0)
    assert r[3] == 0.0
    assert s[3] == 3
    assert r[5] == 0.0  # new low
    assert r[6] == pytest.approx(10 / 20)
    assert r[7] == pytest.approx(11 / 20)
    assert r[8] == pytest.approx(19 / 20)
    np.testing.assert_allclose(s[3:9], 3.0)
    # day 9 is a new high: the decline is over; day 10 is only 5% below it
    assert r[9] == 1.0
    assert r[10] == 1.0
    assert s[9] == 0.0
    assert s[10] == 0.0


def test_episode_transforms_skip_missing_closes() -> None:
    p = pd.Series(CLOSES, index=_days(len(CLOSES)))
    q = p.copy()
    q.iloc[1] = np.nan
    s = drawdown_speed(q, 0.10, 12)
    assert np.isnan(s.iloc[1])
    assert s.iloc[3] == 2.0  # the missing day is not a trading day of the series
    pd.testing.assert_series_equal(retrace_half(q, 0.10, 12).drop(q.index[1]),
                                   retrace_half(p.drop(p.index[1]), 0.10, 12))  # fmt: skip


def _coppock_reference(p: pd.Series) -> pd.Series:
    roc = (p / p.shift(14) - 1.0) + (p / p.shift(11) - 1.0)
    w = np.arange(1, 11, dtype=float)  # oldest weight 1, newest 10
    curve = roc.rolling(10).apply(lambda x: float(np.dot(x, w) / w.sum()), raw=True)
    flag = ((curve < 0) & (curve > curve.shift(1))).astype(float)
    return flag.where(curve.notna() & curve.shift(1).notna())


def test_coppock_matches_the_month_end_definition_on_monthly_data() -> None:
    rng = np.random.default_rng(8)
    idx = pd.date_range("1950-01-01", periods=120, freq="MS") + pd.Timedelta(days=14)
    p = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.05, 120))), index=idx)
    got = coppock(p, long_months=14, short_months=11, wma_months=10)
    want = _coppock_reference(p)
    pd.testing.assert_series_equal(got, want, check_names=False)
    assert got.notna().sum() == 120 - 24
    assert set(got.dropna().unique()) == {0.0, 1.0}


@settings(max_examples=40, deadline=None)
@given(st.lists(st.floats(-8.0, 8.0), min_size=30, max_size=80), st.data())
def test_batch2_transforms_never_look_ahead(steps: list[float], data: st.DataObject) -> None:
    n = len(steps)
    idx = _days(n)
    p = pd.Series(100 * np.exp(np.cumsum(np.array(steps) / 100)), index=idx)
    rets = np.array(steps)
    panel = pd.DataFrame({"a": rets, "b": np.roll(rets, 3), "c": -rets + 1.0}, index=idx)
    k = data.draw(st.integers(1, n))
    for f in (partial(retrace_half, depth=0.05, quiet_months=1),
              partial(drawdown_speed, depth=0.05, quiet_months=1),
              partial(coppock, long_months=2, short_months=1, wma_months=2)):  # fmt: skip
        pd.testing.assert_series_equal(f(p).iloc[:k], f(p.iloc[:k]))
    for g in (partial(return_dispersion, months=1, min_assets=2),
              partial(avg_correlation, window=5, min_assets=2),
              partial(industry_drawdown_breadth, depth=0.05, months=1, min_assets=2)):  # fmt: skip
        pd.testing.assert_series_equal(g(panel).iloc[:k], g(panel.iloc[:k]))


def test_a_close_back_at_the_old_high_ends_the_decline() -> None:
    p = pd.Series([100.0, 88.0, 100.0, 95.0], index=_days(4))
    assert retrace_half(p, 0.10, 12).tolist() == [1.0, 0.0, 1.0, 1.0]
    assert drawdown_speed(p, 0.10, 12).tolist() == [0.0, 1.0, 0.0, 0.0]


def test_coppock_is_off_when_the_curve_is_flat_at_zero() -> None:
    idx = pd.date_range("1950-01-01", periods=40, freq="MS") + pd.Timedelta(days=14)
    out = coppock(pd.Series(100.0, index=idx), 14, 11, 10)
    assert (out.dropna() == 0.0).all()
    assert out.notna().sum() == 40 - 24


def test_a_decline_ends_twelve_months_after_its_lowest_close() -> None:
    idx = pd.bdate_range("2000-01-03", "2002-06-28")
    p = pd.Series(95.0, index=idx)
    p.iloc[0] = 100.0  # the high is the first close
    low = pd.Timestamp("2000-03-01")
    p[idx > pd.Timestamp("2000-02-01")] = 85.0  # first 10% close on 2000-02-02
    p[idx == low] = 80.0
    p[idx > low] = 85.0  # never back at 100, never below 80
    r = retrace_half(p, 0.10, quiet_months=12)
    s = drawdown_speed(p, 0.10, quiet_months=12)
    end = low + pd.DateOffset(months=12)
    assert r[end] == pytest.approx(0.25)  # 5 of the 20-point loss back, still under way
    assert s[end] == 22.0  # business days 2000-01-03 to 2000-02-02
    after = idx[idx > end]
    assert (r[after] == 1.0).all()
    assert (s[after] == 0.0).all()
    # a new low restarts the clock
    q = p.copy()
    q[idx == pd.Timestamp("2001-06-01")] = 79.0
    assert drawdown_speed(q, 0.10, 12)[pd.Timestamp("2002-05-31")] == 22.0
    # an equal close does not: the low is its first close, as the event labels take it
    e = p.copy()
    e[idx == pd.Timestamp("2000-09-01")] = 80.0
    assert drawdown_speed(e, 0.10, 12)[end + pd.Timedelta(days=7)] == 0.0
