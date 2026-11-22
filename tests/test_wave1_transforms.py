"""Custom transforms added with wave 1, batch 1 (spec/08 §8.4): hand-computed fixtures."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import DataError
from second_derivative.indicators.custom import january_return, month_window, quadratic_gap


def _s(pairs: dict[str, float]) -> pd.Series:
    return pd.Series(list(pairs.values()), index=pd.DatetimeIndex(list(pairs)))


def test_january_return_is_known_from_february_and_carried_to_the_next_january() -> None:
    p = _s({
        "2019-12-30": 90.0, "2019-12-31": 100.0,  # last close of 2019
        "2020-01-15": 120.0, "2020-01-31": 95.0,  # January 2020: -5%
        "2020-02-03": 96.0, "2020-12-31": 110.0,
        "2021-01-04": 111.0, "2021-01-29": 121.0,  # January 2021: +10%
        "2021-02-01": 122.0,
    })  # fmt: skip
    out = january_return(p)
    assert out.loc["2019-12-31"] != out.loc["2019-12-31"]  # NaN: no complete January yet
    assert np.isnan(out.loc["2020-01-15"])  # January 2020 not complete; 2019's needs 2018
    assert np.isnan(out.loc["2020-01-31"])
    assert out.loc["2020-02-03"] == pytest.approx(-0.05)
    assert out.loc["2020-12-31"] == pytest.approx(-0.05)
    assert out.loc["2021-01-29"] == pytest.approx(-0.05)  # still 2020's during January 2021
    assert out.loc["2021-02-01"] == pytest.approx(0.10)


def test_january_return_never_uses_later_closes() -> None:
    p = _s({"2019-12-31": 100.0, "2020-01-31": 95.0, "2020-02-03": 96.0, "2020-06-01": 1.0})
    full = january_return(p)
    cut = january_return(p.iloc[:3])
    pd.testing.assert_series_equal(full.iloc[:3], cut)


def test_month_window_plain_and_wrapping() -> None:
    idx = pd.date_range("2020-01-01", periods=12, freq="MS") + pd.Timedelta(days=14)
    x = pd.Series(1.0, index=idx)
    assert month_window(x, 5, 10).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    assert month_window(x, 11, 4).tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1]
    with pytest.raises(DataError):
        month_window(x, 0, 4)


def test_quadratic_gap_is_zero_on_an_exact_quadratic_and_sees_a_bump() -> None:
    idx = pd.date_range("1950-01-01", periods=120, freq="MS")
    t = (idx - idx[0]).days.to_numpy() / 365.25
    x = pd.Series(np.exp(1.0 + 0.03 * t - 0.001 * t**2), index=idx)
    out = quadratic_gap(x, min_periods=24)
    assert out.iloc[:23].isna().all()
    np.testing.assert_allclose(out.iloc[23:], 0.0, atol=1e-8)
    bumped = x.copy()
    bumped.iloc[-1] *= np.exp(0.05)
    g = quadratic_gap(bumped, 24).iloc[-1]
    assert 0.0 < g < 0.05  # the bump, less what the refitted trend absorbs
    assert quadratic_gap(bumped, 24).iloc[-2] == pytest.approx(out.iloc[-2], abs=1e-8)


def test_quadratic_gap_skips_non_positive_values_and_checks_its_minimum() -> None:
    idx = pd.date_range("1950-01-01", periods=10, freq="MS")
    x = pd.Series([1.0, 2, 3, 0, 5, 6, 7, 8, 9, 10], index=idx)
    out = quadratic_gap(x, 3)
    assert np.isnan(out.iloc[3])
    assert out.iloc[:2].isna().all()
    with pytest.raises(DataError):
        quadratic_gap(x, 2)


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(0.5, 2.0), min_size=8, max_size=40), st.data())
def test_quadratic_gap_no_look_ahead(steps: list[float], data: st.DataObject) -> None:
    idx = pd.date_range("1960-01-01", periods=len(steps), freq="MS")
    x = pd.Series(np.cumsum(steps), index=idx)
    k = data.draw(st.integers(1, len(steps)))
    full = quadratic_gap(x, 5)
    cut = quadratic_gap(x.iloc[:k], 5)
    pd.testing.assert_series_equal(full.iloc[:k], cut)
