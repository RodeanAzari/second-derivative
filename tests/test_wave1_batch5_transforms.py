"""Custom transforms added with wave 1, batch 5 (spec/08 §8.4): hand-computed fixtures and a
loop-by-loop reference for the Michaillat-Saez rule."""

from functools import partial

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import DataError
from second_derivative.indicators.custom import (
    ipo_first_day_avg,
    spliced_vacancy_rate,
    uv_min_rule,
    vu_off_peak,
)


def _months(n: int, start: str = "1995-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="MS")


def test_ipo_first_day_avg_weights_by_count_over_the_window() -> None:
    idx = _months(5)
    ret = pd.Series([10.0, np.nan, 40.0, 0.0, 100.0], index=idx)
    n = pd.Series([2.0, 0.0, 1.0, 3.0, 1.0], index=idx)
    out = ipo_first_day_avg(ret, n, months=3)
    want = [10.0, 10.0, (20 + 40) / 3, (40 + 0) / 4, (40 + 0 + 100) / 5]
    np.testing.assert_allclose(out.to_numpy(), want)
    # a month with a count but no return adds nothing; no IPO in the window: NaN
    dry = ipo_first_day_avg(pd.Series([np.nan, np.nan], index=idx[:2]),
                            pd.Series([0.0, 4.0], index=idx[:2]), months=3)  # fmt: skip
    assert dry.isna().all()
    with pytest.raises(DataError):
        ipo_first_day_avg(ret, n, 0)


def test_vacancy_rate_switches_to_jolts_at_the_splice() -> None:
    idx = _months(4, "2000-11-01")
    hwi = pd.Series([3.0, 3.1, 9.9, 9.9], index=idx)
    jolts = pd.Series([9.0, 5000.0, 4000.0], index=idx[1:])  # thousands
    lf = pd.Series([140_000.0, 100_000.0, 100_000.0, 80_000.0], index=idx)
    out = spliced_vacancy_rate(idx, hwi, jolts, lf, "2001-01-01")
    np.testing.assert_allclose(out.to_numpy(), [3.0, 3.1, 5.0, 5.0])
    gap = spliced_vacancy_rate(idx, hwi, jolts.drop(idx[3]), lf, "2001-01-01")
    assert np.isnan(gap.iloc[3])  # no HWI fallback after the splice


def _uv_inputs(n: int, seed: int) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = _months(n, "1995-01-01")
    u = pd.Series(5 + np.cumsum(rng.normal(0, 0.15, n)), index=idx).clip(lower=2.0)
    hwi = pd.Series(3 + np.cumsum(rng.normal(0, 0.1, n)), index=idx).clip(lower=0.5)
    lf = pd.Series(140_000.0, index=idx)
    jolts = hwi * lf / 100 * 1.01  # slightly different after the splice
    return u, hwi, jolts, lf


def _min_rule_reference(u: pd.Series, v: pd.Series) -> pd.Series:
    out = {}
    uu, vv = u.to_numpy(), v.to_numpy()
    for t in range(14, len(u)):
        u3 = [uu[k - 2 : k + 1].mean() for k in range(t - 12, t + 1)]
        v3 = [vv[k - 2 : k + 1].mean() for k in range(t - 12, t + 1)]
        out[u.index[t]] = min(u3[-1] - min(u3[:-1]), max(v3[:-1]) - v3[-1])
    return pd.Series(out, dtype="float64")


def test_uv_min_rule_matches_a_loop_and_takes_the_smaller_gap() -> None:
    u, hwi, jolts, lf = _uv_inputs(60, seed=1)
    got = uv_min_rule(u, hwi, jolts, lf, "2001-01-01")
    v = spliced_vacancy_rate(pd.DatetimeIndex(u.index), hwi, jolts, lf, "2001-01-01")
    want = _min_rule_reference(u, v)
    pd.testing.assert_series_equal(got, want, check_names=False, check_freq=False)
    # hand case: unemployment up 0.5 and vacancies down 0.2 -> 0.2; vacancies rising -> negative
    idx = _months(16)
    flat_u = pd.Series([4.0] * 13 + [4.5] * 3, index=idx)
    v_down = pd.Series([3.0] * 13 + [2.8] * 3, index=idx)
    lf = pd.Series(100_000.0, index=idx)
    out = uv_min_rule(flat_u, v_down, v_down * 1000, lf, "2099-01-01")
    assert out.iloc[-1] == pytest.approx(0.2)
    v_up = pd.Series([3.0] * 13 + [3.6] * 3, index=idx)
    # the previous 12 months include month 14, whose 3-month mean is already 3.4
    assert uv_min_rule(flat_u, v_up, v_up, lf, "2099-01-01").iloc[-1] == pytest.approx(-0.2)


def test_vu_off_peak_is_relative_to_the_window_high() -> None:
    idx = _months(5)
    u = pd.Series([4.0, 4.0, 5.0, 4.0, 8.0], index=idx)
    v = pd.Series([4.0, 6.0, 6.0, 2.0, 4.0], index=idx)  # v/u: 1, 1.5, 1.2, 0.5, 0.5
    lf = pd.Series(1.0, index=idx)
    out = vu_off_peak(u, v, v, lf, months=3, splice="2099-01-01")
    assert out.index[0] == idx[2]  # needs a full window
    np.testing.assert_allclose(out.to_numpy(), [1.2 / 1.5 - 1, 0.5 / 1.5 - 1, 0.5 / 1.2 - 1])


@settings(max_examples=30, deadline=None)
@given(st.integers(30, 90), st.integers(0, 10_000), st.data())
def test_batch5_transforms_never_look_ahead(n: int, seed: int, data: st.DataObject) -> None:
    u, hwi, jolts, lf = _uv_inputs(n, seed)
    k = data.draw(st.integers(1, n))
    end = u.index[k - 1]
    cut = [s[s.index <= end] for s in (hwi, jolts, lf)]
    for f in (partial(uv_min_rule, splice="1997-01-01"),
              partial(vu_off_peak, months=12, splice="1997-01-01")):  # fmt: skip
        full = f(u, hwi, jolts, lf)
        pd.testing.assert_series_equal(full[full.index <= end], f(u.iloc[:k], *cut),
                                       check_freq=False)  # fmt: skip
    rng = np.random.default_rng(seed)
    ret = pd.Series(rng.normal(15, 10, n), index=u.index)
    cnt = pd.Series(rng.integers(0, 5, n).astype(float), index=u.index)
    g = partial(ipo_first_day_avg, months=12)
    pd.testing.assert_series_equal(g(ret, cnt).iloc[:k], g(ret.iloc[:k], cnt.iloc[:k]),
                                   check_freq=False)  # fmt: skip
