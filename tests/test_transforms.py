"""Transforms (CLAUDE.md §6): one hand-computed fixture each, plus no look-ahead for all."""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import DataError
from second_derivative.indicators import transforms as tf
from second_derivative.indicators.transforms import Window


def s(values: Sequence[float], start: str = "2000-01-03", freq: str = "D") -> pd.Series:
    return pd.Series(
        values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float
    )


def same(actual: pd.Series, expected: Sequence[float]) -> None:
    np.testing.assert_allclose(actual.to_numpy(dtype=float), np.asarray(expected, dtype=float))


nan = np.nan


def test_window_needs_exactly_one_size() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Window()
    with pytest.raises(ValueError, match="exactly one"):
        Window(periods=1, days=1)
    with pytest.raises(ValueError, match="at least 1"):
        Window(periods=0)


def test_level_and_change() -> None:
    x = s([1, 3, 6, 10])
    same(tf.level(x), [1, 3, 6, 10])
    same(tf.change(x, Window(periods=2)), [nan, nan, 5, 7])
    same(tf.pct_change(x, Window(periods=1)), [nan, 2.0, 1.0, 4 / 6])


def test_pct_change_ignores_non_positive_base() -> None:
    same(tf.pct_change(s([0, 5, -1, 2]), Window(periods=1)), [nan, nan, -1.2, nan])


def test_day_windows_use_the_last_value_on_or_before() -> None:
    # Monthly: 365 days before 2001-03-01 is 2000-03-01 (leap year), before 2001-02-01 is
    # 2000-02-02, so the January 2000 value is used.
    x = s(list(range(1, 15)), start="2000-01-01", freq="MS")
    out = tf.yoy(x)
    assert np.isnan(out.loc["2000-12-01"])
    assert out.loc["2001-01-01"] == pytest.approx(13 / 1 - 1)
    assert out.loc["2001-02-01"] == pytest.approx(14 / 2 - 1)
    lag = tf.lagged(x, Window(days=365))
    assert lag.loc["2001-02-01"] == 2.0


def test_distance_from_rolling_extremes() -> None:
    x = s([5, 4, 6, 3, 8])
    w = Window(periods=3)
    same(tf.distance_from_rolling_min(x, w, ratio=False), [nan, nan, 2, 0, 5])
    same(tf.distance_from_rolling_min(x, w, ratio=True), [nan, nan, 0.5, 0, 8 / 3 - 1])
    same(tf.distance_from_rolling_max(x, w, ratio=False), [nan, nan, 0, -3, 0])
    same(tf.drawdown(x, w), [nan, nan, 0, -0.5, 0])


def test_day_window_starts_only_when_full() -> None:
    x = s([5, 4, 6, 3, 8])  # daily
    # 2 days: (t-2, t] holds t-1 and t; complete from the third day.
    same(tf.distance_from_rolling_max(x, Window(days=2), ratio=False), [nan, nan, 0, -3, 0])


def test_zscore() -> None:
    out = tf.zscore_rolling(s([1, 2, 3, 10]), Window(periods=3))
    same(out.iloc[:2], [nan, nan])
    assert out.iloc[2] == pytest.approx(1.0)  # mean 2, sd 1
    assert out.iloc[3] == pytest.approx((10 - 5) / np.std([2, 3, 10], ddof=1))
    assert np.isnan(tf.zscore_rolling(s([2, 2, 2]), Window(periods=3)).iloc[2])  # zero sd


def test_above_ma_and_crosses() -> None:
    x = s([10, 10, 13, 7, 13, 13])
    same(tf.above_ma(x, 2), [nan, 0, 13 / 11.5 - 1, 7 / 10 - 1, 13 / 10 - 1, 0])
    # Sides vs the 2-period mean: nan, 0, +, -, +, 0 -> crosses at days 4 and 5.
    same(tf.ma_cross_count(x, 2, Window(periods=3)), [nan, nan, nan, nan, 2, 2])


def test_two_series_align_to_the_last_earlier_value() -> None:
    x = s([10, 12, 14, 16])
    y = pd.Series([2.0, 4.0], index=pd.DatetimeIndex(["2000-01-04", "2000-01-06"]))
    same(tf.ratio(x, y), [nan, 6, 7, 4])
    same(tf.spread(x, y), [nan, 10, 12, 12])
    same(tf.ratio(x, s([0, 1, 1, 1])), [nan, 12, 14, 16])


def test_align_to_an_empty_series_is_all_nan() -> None:
    assert tf.align(s([]), pd.DatetimeIndex(["2000-01-03"])).isna().all()
    assert tf.ratio(s([1, 2]), s([])).isna().all()


def test_excess_over() -> None:
    x = s([100, 110, 121])
    y = s([100, 100, 105])
    same(tf.excess_over(x, y, Window(periods=1)), [nan, 0.10, 0.10 - 0.05])


def test_streak() -> None:
    same(tf.streak(s([-1, -2, 1, -3, nan, -1, 0]), negative=True), [1, 2, 0, 1, nan, 1, 0])
    same(tf.streak(s([1, 1, 0]), negative=False), [1, 2, 0])


def test_count_in_window() -> None:
    x = s([0.9, 0.1, 0.95, 0.92, 0.2])
    same(tf.count_in_window(x, 0.9, True, Window(periods=3)), [nan, nan, 2, 2, 2])
    same(tf.count_in_window(x, 0.1, False, Window(periods=2)), [nan, 1, 1, 0, 0])


def test_detrend_removes_a_line_and_uses_only_the_past() -> None:
    line = s([3 + 2 * i for i in range(6)])
    out = tf.detrend(line, min_periods=3)
    assert out.iloc[:2].isna().all()
    np.testing.assert_allclose(out.iloc[2:], 0, atol=1e-9)
    # A jump at the end is measured against the trend of earlier data plus itself.
    jumped = s([0, 1, 2, 3, 10])
    assert tf.detrend(jumped, 3).iloc[2] == pytest.approx(0.0)
    assert tf.detrend(jumped, 3).iloc[-1] > 0


def test_unsorted_input_raises() -> None:
    bad = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2000-01-02", "2000-01-01"]))
    with pytest.raises(DataError):
        tf.check_series(bad)


W3, D10 = Window(periods=3), Window(days=10)
TRANSFORMS: dict[str, Callable[[pd.Series], pd.Series]] = {
    "level": tf.level,
    "change_p": lambda x: tf.change(x, W3),
    "change_d": lambda x: tf.change(x, D10),
    "pct_change": lambda x: tf.pct_change(x, D10),
    "yoy": tf.yoy,
    "dist_min": lambda x: tf.distance_from_rolling_min(x, D10, ratio=True),
    "dist_max": lambda x: tf.distance_from_rolling_max(x, W3, ratio=False),
    "drawdown": lambda x: tf.drawdown(x, D10),
    "zscore": lambda x: tf.zscore_rolling(x, W3),
    "above_ma": lambda x: tf.above_ma(x, 4),
    "ma_cross": lambda x: tf.ma_cross_count(x, 3, D10),
    "ratio": lambda x: tf.ratio(x, x.shift(2).dropna()),
    "spread": lambda x: tf.spread(x, x.iloc[::3]),
    "excess": lambda x: tf.excess_over(x, x.iloc[::2], W3),
    "streak": lambda x: tf.streak(tf.change(x, W3), negative=True),
    "count": lambda x: tf.count_in_window(x, 50.0, True, D10),
    "detrend": lambda x: tf.detrend(x, 3),
}


@settings(max_examples=60, deadline=None)
@given(
    values=st.lists(st.floats(1.0, 100.0), min_size=5, max_size=60),
    gaps=st.lists(st.integers(1, 9), min_size=60, max_size=60),
    cut=st.integers(1, 59),
    name=st.sampled_from(sorted(TRANSFORMS)),
)
def test_no_transform_looks_ahead(
    values: list[float], gaps: list[int], cut: int, name: str
) -> None:
    dates = pd.Timestamp("1990-01-01") + pd.to_timedelta(np.cumsum(gaps[: len(values)]), "D")
    x = pd.Series(values, index=pd.DatetimeIndex(dates), dtype=float)
    cut = min(cut, len(x) - 1)
    full = TRANSFORMS[name](x)
    truncated = TRANSFORMS[name](x.iloc[: cut + 1])
    np.testing.assert_allclose(
        truncated.to_numpy(dtype=float), full.iloc[: cut + 1].to_numpy(dtype=float), rtol=1e-9
    )
