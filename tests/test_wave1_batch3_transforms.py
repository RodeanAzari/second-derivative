"""Custom transforms added with wave 1, batch 3 (spec/08 §8.4): hand-computed fixtures and
reference implementations."""

from functools import partial

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.indicators.custom import (
    follow_through,
    log_leverage_change,
    ratio_change,
    return_drawdown,
    sos_indicator,
    spliced_spread,
    sum_of_parts,
    technical_pca,
    technical_signals,
)


def _monthly(values: list[float], start: str = "1996-10-01") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"))


def test_spliced_spread_switches_at_the_new_series_first_date() -> None:
    bill = _monthly([5.0, 5.0, 5.0, 5.0, 5.0, 5.0])  # 1996-10 .. 1997-03
    old = _monthly([5.5, 5.6, 5.7, 5.8, 5.9])  # to 1997-02, overlapping the new one
    new = _monthly([5.4, 5.3, 5.2], start="1997-01-01")
    out = spliced_spread(bill, old, new)
    np.testing.assert_allclose(out, [0.5, 0.6, 0.7, 0.4, 0.3, 0.2])
    # before the new series exists, the old one alone (what was known then)
    np.testing.assert_allclose(spliced_spread(bill.iloc[:3], old.iloc[:3], new.iloc[:0]),
                               [0.5, 0.6, 0.7])  # fmt: skip
    # a month the spliced rate lacks is NaN, not the previous month carried forward
    gap = spliced_spread(bill, old.drop(old.index[1]), new)
    assert np.isnan(gap.iloc[1])


def test_sos_indicator_by_hand() -> None:
    x = pd.Series([1.0, 1.0, 3.0, 1.0, 1.0, 5.0], index=pd.date_range("2000-01-01", periods=6))
    out = sos_indicator(x, ma_periods=2, low_periods=3)
    # moving averages: nan, 1, 2, 2, 1, 3; lowest of the last 3: -, -, -, 1, 1, 1
    np.testing.assert_allclose(out.iloc[3:], [1.0, 0.0, 2.0])
    assert out.iloc[:3].isna().all()


def test_ratio_change_uses_the_last_known_denominator() -> None:
    x = _monthly([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0], start="2000-01-01")
    y = pd.Series([100.0, 200.0], index=pd.DatetimeIndex(["2000-01-01", "2000-04-01"]))
    out = ratio_change(x, y, months=3)
    # ratios: .10 .11 .12 | .065 .07 .075 | .08 ; change over 3 months
    assert out.iloc[:3].isna().all()
    np.testing.assert_allclose(out.iloc[3:], [0.065 - 0.10, 0.07 - 0.11, 0.075 - 0.12,
                                              0.08 - 0.065])  # fmt: skip
    zero = ratio_change(x, pd.Series([0.0], index=x.index[:1]), 1)
    assert zero.isna().all()


def test_log_leverage_change_by_hand_and_negative_equity() -> None:
    idx = pd.date_range("2000-01-01", periods=3, freq="QS")
    assets = pd.Series([10.0, 12.0, 12.0], index=idx)
    liab = pd.Series([5.0, 9.0, 13.0], index=idx)  # equity 5, 3, -1
    out = log_leverage_change(assets, liab, periods=1)
    assert np.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx(np.log(4.0) - np.log(2.0))
    assert np.isnan(out.iloc[2])  # no leverage without positive equity


def test_sum_of_parts_is_dividend_yield_plus_real_earnings_growth() -> None:
    idx = pd.date_range("1950-01-01", periods=25, freq="MS")
    t = np.arange(25)
    price = pd.Series(100.0, index=idx)
    dividend = pd.Series(3.0, index=idx)
    cpi = pd.Series(1.01 ** (t / 12), index=idx)  # 1% inflation a year
    earnings = pd.Series(5.0 * 1.0302 ** (t / 12), index=idx)  # ~2% real growth
    out = sum_of_parts(price, dividend, earnings, cpi, years=1)
    assert out.iloc[:12].isna().all()
    np.testing.assert_allclose(out.iloc[12:], 0.03 + np.log(1.0302 / 1.01))
    two = sum_of_parts(price, dividend, earnings, cpi, years=2)
    assert two.iloc[24] == pytest.approx(0.03 + np.log(1.0302 / 1.01))
    bad = earnings.copy()
    bad.iloc[13] = -1.0
    assert np.isnan(sum_of_parts(price, dividend, bad, cpi, 1).iloc[13])


def test_return_drawdown_by_hand() -> None:
    idx = pd.bdate_range("2000-01-03", periods=300)
    r = pd.Series(0.0, index=idx)
    r.iloc[30] = 10.0
    r.iloc[40] = -50.0
    out = return_drawdown(r, months=12)
    assert out.loc[: idx[0] + pd.DateOffset(months=12) - pd.Timedelta(days=1)].isna().all()
    assert out.iloc[-1] == pytest.approx(-0.5)
    # the high left the window: within the last month the index is flat
    assert return_drawdown(r, months=1).iloc[-1] == 0.0
    gap = r.copy()
    gap.iloc[290] = np.nan
    assert np.isnan(return_drawdown(gap, 12).iloc[-1])


def _monthly_prices(n: int, seed: int) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1950-01-01", periods=n, freq="MS") + pd.Timedelta(days=14)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.005, 0.04, n))), index=idx)
    volume = pd.Series(rng.uniform(1e6, 2e6, n), index=idx)
    return close, volume


def test_technical_signals_match_the_monthly_definitions() -> None:
    close, volume = _monthly_prices(60, 2)
    got = technical_signals(close, volume)
    direction = np.where(close.diff() >= 0, 1.0, -1.0)
    obv = (volume * direction).cumsum()  # a constant offset cancels in every rule
    for s in (1, 2, 3):
        for long in (9, 12):
            ma = (close.rolling(s).mean() >= close.rolling(long).mean()).astype(float)
            ob = (obv.rolling(s).mean() >= obv.rolling(long).mean()).astype(float)
            pd.testing.assert_series_equal(got[f"ma_{s}_{long}"].iloc[12:], ma.iloc[12:],
                                           check_names=False)  # fmt: skip
            pd.testing.assert_series_equal(got[f"vol_{s}_{long}"].iloc[13:], ob.iloc[13:],
                                           check_names=False)  # fmt: skip
    for m in (9, 12):
        mom = (close >= close.shift(m)).astype(float)
        pd.testing.assert_series_equal(got[f"mom_{m}"].iloc[12:], mom.iloc[12:],
                                       check_names=False)  # fmt: skip
    assert got.iloc[:11].isna().any(axis=1).all()
    assert got.iloc[12:].notna().all().all()


def test_technical_pca_is_the_expanding_first_component_signed_to_the_signals() -> None:
    close, volume = _monthly_prices(120, 4)
    sig = technical_signals(close, volume).to_numpy()
    out = technical_pca(close, volume, min_periods=30)
    first = int(np.flatnonzero(~np.isnan(sig).any(axis=1))[0])
    assert out.iloc[: first + 29].isna().all()
    for i in (first + 29, 119):
        x = sig[first : i + 1]
        _, vecs = np.linalg.eigh(np.cov(x, rowvar=False, ddof=0))
        v = vecs[:, -1] * (1 if vecs[:, -1].sum() > 0 else -1)
        assert out.iloc[i] == pytest.approx(float(v @ (sig[i] - x.mean(axis=0))))


def test_follow_through_day_by_hand() -> None:
    #        0      1     2     3     4     5     6      7     8     9     10
    c = [100.0, 89.0, 88.0, 89.0, 88.5, 89.5, 91.0, 92.0, 90.0, 87.0, 88.4]
    v = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 2.0, 1.0, 1.0, 2.0]
    idx = pd.bdate_range("2000-01-03", periods=len(c))
    out = follow_through(pd.Series(c, idx), pd.Series(v, idx), 0.10, 12, 4, 0.015)
    # day 1 starts the decline; the low is day 2. Day 6 is +1.7% but on lower volume;
    # day 7 (5 days after the low) is +1.1%: too small; nothing fires until a new low.
    assert out.tolist()[:9] == [0.0] * 9
    # day 9 is a new low; day 10 is only 1 day after it, though +1.6% on more volume
    assert out.iloc[10] == 0.0
    c2 = [*c[:7], 93.0, 92.0, 87.0]  # day 7: +2.2% on more volume, 5 days after the low
    out2 = follow_through(pd.Series(c2, idx[:10]), pd.Series(v[:10], idx[:10]), 0.10, 12, 4,
                          0.015)  # fmt: skip
    assert out2.tolist() == [0.0] * 7 + [1.0, 1.0, 0.0]  # on until the new low
    # exactly `min_day` days after the low counts; one day fewer does not
    c3 = [100.0, 89.0, 88.0, 88.1, 88.2, 88.3, 90.0]
    i3 = idx[:7]
    v3 = pd.Series([1.0] * 6 + [2.0], i3)
    assert follow_through(pd.Series(c3, i3), v3, 0.10, 12, 4, 0.015).iloc[6] == 1.0
    assert follow_through(pd.Series(c3, i3), v3, 0.10, 12, 5, 0.015).iloc[6] == 0.0
    # missing volume is unknown, not "no follow-through"
    assert np.isnan(follow_through(pd.Series(c3, i3), v3.where(v3 > 1.5), 0.10, 12, 4,
                                   0.015).iloc[0])  # fmt: skip


@settings(max_examples=30, deadline=None)
@given(st.lists(st.floats(-8.0, 8.0), min_size=40, max_size=90), st.data())
def test_batch3_transforms_never_look_ahead(steps: list[float], data: st.DataObject) -> None:
    n = len(steps)
    idx = pd.date_range("1990-01-01", periods=n, freq="MS") + pd.Timedelta(days=14)
    p = pd.Series(100 * np.exp(np.cumsum(np.array(steps) / 100)), index=idx)
    q = pd.Series(50 + np.cumsum(np.abs(steps)), index=idx)
    r = pd.Series(np.array(steps), index=idx)
    k = data.draw(st.integers(1, n))
    one = (partial(sos_indicator, ma_periods=3, low_periods=4),
           partial(return_drawdown, months=3))  # fmt: skip
    for f in one:
        pd.testing.assert_series_equal(f(r).iloc[:k], f(r.iloc[:k]))
    two = (partial(ratio_change, months=2), partial(log_leverage_change, periods=1),
           partial(technical_pca, min_periods=3),
           partial(follow_through, depth=0.05, quiet_months=3, min_day=2, gain=0.01))  # fmt: skip
    for g in two:
        pd.testing.assert_series_equal(g(q, p).iloc[:k], g(q.iloc[:k], p.iloc[:k]))
    pd.testing.assert_series_equal(spliced_spread(p, q, r).iloc[:k],
                                   spliced_spread(p.iloc[:k], q.iloc[:k], r.iloc[:k]))  # fmt: skip
    sop = partial(sum_of_parts, years=1)
    pd.testing.assert_series_equal(sop(p, q, q, q).iloc[:k],
                                   sop(p.iloc[:k], q.iloc[:k], q.iloc[:k], q.iloc[:k]))  # fmt: skip


def test_boundaries_ties_and_zero_equity() -> None:
    idx = pd.date_range("2000-01-01", periods=2, freq="QS")
    zero = log_leverage_change(pd.Series([10.0, 12.0], idx), pd.Series([5.0, 12.0], idx), 1)
    assert np.isnan(zero.iloc[1])  # zero equity: no leverage
    # the close exactly `months` back is inside the drawdown window
    days = pd.bdate_range("2000-01-03", periods=60)
    r = pd.Series(0.0, index=days)
    r.iloc[0] = 10.0
    r.iloc[1] = -50.0
    out = return_drawdown(r, months=1)
    on_edge = days[days <= days[0] + pd.DateOffset(months=1)][-1]
    assert on_edge == days[0] + pd.DateOffset(months=1)  # a weekday, so it is in the index
    assert out.loc[on_edge] == pytest.approx(-0.5)
    assert out.loc[days[days > on_edge][0]] == 0.0
    # flat prices: every moving-average and momentum rule is on (>=), and a flat month counts
    # as an up month for on-balance volume
    close = pd.Series(100.0, index=pd.date_range("1950-01-01", periods=30, freq="MS")
                      + pd.Timedelta(days=14))  # fmt: skip
    vol = pd.Series(np.arange(1.0, 31.0) * 1e6, index=close.index)  # rising volume
    sig = technical_signals(close, vol).iloc[13:]
    assert (sig == 1.0).all().all()
    # a close equal to the low is not a new low: the follow-through day still counts
    c = [100.0, 89.0, 88.0, 89.0, 88.0, 88.5, 88.7, 91.0]
    i = pd.bdate_range("2000-01-03", periods=len(c))
    v = pd.Series([1.0] * 7 + [2.0], i)
    assert follow_through(pd.Series(c, i), v, 0.10, 12, 5, 0.015).iloc[7] == 1.0
