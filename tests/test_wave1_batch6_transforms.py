"""Custom transforms added with wave 1, batch 6 (spec/08 §8.4): hand-computed fixtures."""

from functools import partial

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.indicators.custom import (
    overnight_minus_intraday,
    panel_sahm_share,
    panel_share_above_ma,
    panel_share_falling,
    panel_share_rising_yoy,
    relative_return,
    temperature_anomaly,
)


def _months(n: int, start: str = "1990-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="MS")


def test_share_falling_counts_known_members_only() -> None:
    idx = _months(5)
    cols = {"a": [1, 2, 3, 4, 3.0], "b": [5, 5, 5, 4, 4.0], "c": [1, 1, 1, 1, 1.0],
            "d": [np.nan, 1, 2, 3, 2.0]}  # fmt: skip
    panel = pd.DataFrame(cols, index=idx)
    out = panel_share_falling(panel, periods=3, min_members=3)
    # row 3: a up, b down, c flat, d not known 3 rows back -> 1 of 3
    # row 4: a up (3 vs 2), b down (4 vs 5), c flat, d up (2 vs 1) -> 1 of 4
    np.testing.assert_allclose(out.to_numpy(), [1 / 3, 1 / 4])
    assert out.index.tolist() == idx[3:].tolist()
    assert panel_share_falling(panel, 3, min_members=4).index.tolist() == [idx[4]]


def test_sahm_share_uses_the_previous_twelve_months_and_includes_the_trigger() -> None:
    idx = _months(16)
    low = [4.0] * 16
    up = [4.0] * 13 + [4.5] * 3  # 3-month mean 4.5 vs a 4.0 low: exactly 0.5
    near = [4.0] * 13 + [4.4] * 3
    panel = pd.DataFrame({"a": low, "b": up, "c": near}, index=idx)
    out = panel_sahm_share(panel, trigger=0.5, min_members=3)
    assert out.index[0] == idx[14]  # 3 rows for the mean, then 12 earlier means
    assert out.iloc[-1] == pytest.approx(1 / 3)
    # the low comes from earlier months only: a series rising all along is not triggered
    # until its 3-month mean is 0.5 above the lowest of the previous 12
    # (the lowest earlier mean is 12 rows back: gap = 12 x slope)
    for slope, hit in ((0.04, 0.0), (0.045, 1.0)):  # gaps 0.48 and 0.54
        steady = pd.DataFrame({"x": np.arange(16) * slope}, index=idx)
        assert panel_sahm_share(steady, 0.5, 1).iloc[-1] == hit


def test_share_above_ma_includes_the_current_row() -> None:
    idx = _months(4)
    panel = pd.DataFrame({"a": [1, 1, 1, 1.0], "b": [3, 3, 3, 0.0], "c": [1, 2, 3, 4.0]},
                         index=idx)  # fmt: skip
    out = panel_share_above_ma(panel, periods=3, min_members=3)
    # row 2: a = mean (counts), b = mean, c above -> 3/3; row 3: a yes, b below, c above
    np.testing.assert_allclose(out.to_numpy(), [1.0, 2 / 3])


def test_share_rising_yoy_compares_the_same_week_a_year_earlier() -> None:
    idx = pd.date_range("2000-01-01", periods=60, freq="W-SAT")
    a = np.full(60, 100.0)
    a[56:] = 121.0  # last 4 weeks 21% above a year earlier
    b = np.full(60, 100.0)
    b[56:] = 120.0  # exactly 20%: not more than 20%
    panel = pd.DataFrame({"a": a, "b": b}, index=idx)
    out = panel_share_rising_yoy(panel, avg_periods=4, rise=0.2, min_members=2)
    assert out.index[0] == idx[55]  # 52 weeks + the 4-week mean
    assert out.iloc[-1] == pytest.approx(0.5)
    assert out.iloc[0] == 0.0
    gapped = panel.drop(idx[7])  # the week a year before the last week is missing
    assert idx[59] not in panel_share_rising_yoy(gapped, 4, 0.2, 2).index


def test_relative_return_is_x_minus_y_over_calendar_months() -> None:
    idx = pd.date_range("2000-01-15", periods=5, freq="MS") + pd.Timedelta(days=14)
    x = pd.Series([100, 110, 120, 130, 140.0], index=idx)
    y = pd.Series([50, 50, 60, 60, 75.0], index=idx)
    out = relative_return(x, y, months=3)
    assert out.iloc[0] == pytest.approx((130 / 100 - 1) - (60 / 50 - 1))
    assert out.iloc[1] == pytest.approx((140 / 110 - 1) - (75 / 50 - 1))


def test_overnight_minus_intraday_by_hand() -> None:
    idx = pd.bdate_range("1971-12-29", periods=6)
    close = pd.Series([100, 101, 102, 101, 103, 104.0], index=idx)
    opn = pd.Series([99, 100, 103, 102, 102, 105.0], index=idx)
    out = overnight_minus_intraday(close, opn, days=2, start="1972-01-01")
    gaps = [np.log(opn.iloc[i] / close.iloc[i - 1]) - np.log(close.iloc[i] / opn.iloc[i])
            for i in range(1, 6)]  # fmt: skip
    # opens before 1972 are not trusted: days 3-5 (1972-01-03 on) are used, so the 2-day
    # sums are on days 4 and 5; gaps[i - 1] belongs to day i
    want = [gaps[2] + gaps[3], gaps[3] + gaps[4]]
    np.testing.assert_allclose(out.to_numpy(), want)


def test_temperature_anomaly_uses_earlier_years_only() -> None:
    idx = pd.date_range("2000-01-01", "2003-12-31", freq="D")
    x = pd.Series(10.0, index=idx)
    x[idx.year == 2003] = 13.0
    out = temperature_anomaly(x, years=2, days=1)
    assert out.index[0].year == 2001  # 2000 has no earlier year
    year = pd.DatetimeIndex(out.index).year
    assert (out[year == 2002] == 0.0).all()
    assert (out[year == 2003] == 3.0).all()  # the 2003 heat does not enter its norm
    smooth = temperature_anomaly(x, years=2, days=3)
    assert smooth[pd.Timestamp("2003-01-01")] == pytest.approx(1.0)  # 0, 0, 3 averaged


@settings(max_examples=30, deadline=None)
@given(st.integers(20, 70), st.integers(0, 10_000), st.data())
def test_batch6_transforms_never_look_ahead(n: int, seed: int, data: st.DataObject) -> None:
    rng = np.random.default_rng(seed)
    idx = _months(n)
    panel = pd.DataFrame(np.cumsum(rng.normal(0, 1, (n, 5)), axis=0) + 50, index=idx)
    panel.iloc[: n // 4, 0] = np.nan
    k = data.draw(st.integers(1, n))
    for f in (partial(panel_share_falling, periods=3, min_members=3),
              partial(panel_sahm_share, trigger=0.5, min_members=3),
              partial(panel_share_above_ma, periods=10, min_members=3)):  # fmt: skip
        full = f(panel)
        pd.testing.assert_series_equal(full[full.index <= idx[k - 1]], f(panel.iloc[:k]),
                                       check_freq=False)  # fmt: skip
    x = panel[1].abs() + 1
    y = panel[2].abs() + 1
    full = relative_return(x, y, 3)
    pd.testing.assert_series_equal(full[full.index <= idx[k - 1]],
                                   relative_return(x.iloc[:k], y.iloc[:k], 3),
                                   check_freq=False)  # fmt: skip
