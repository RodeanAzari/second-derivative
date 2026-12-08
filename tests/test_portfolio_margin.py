"""Margin and liquidation (phase 3c-i step 3, spec/09c "Leverage and liquidation").

From the definitions: excess liquidity = L - D - m L; liquidation when it reaches 0 and a
warning at 10% of the requirement; brokers liquidate intraday, so a breach at the day's low
counts even if the close recovers; a higher requirement or more leverage can only bring the
liquidation nearer.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from second_derivative.errors import DataError
from second_derivative.portfolio import engine as en
from second_derivative.portfolio import margin as mg
from second_derivative.portfolio.config import ModelPortfolio


def test_falls_to_liquidation_and_warning_by_hand() -> None:
    # 1.5x: the loan is a third of the stock; liquidation when 0.75 x stock = loan.
    assert mg.fall_to(1.5, 0.25) == pytest.approx(1 - (1 / 3) / 0.75)
    assert mg.fall_to(1.5, 0.25, 0.10) == pytest.approx(1 - (1 / 3) / 0.725)
    assert mg.fall_to(1.5, 0.40) == pytest.approx(1 - (1 / 3) / 0.60)
    assert mg.fall_to(1.0, 0.25) == 1.0  # no loan: only a total loss empties the account
    assert mg.fall_to(5.0, 0.25) == 0.0  # 80% borrowed is already past 25% maintenance
    with pytest.raises(DataError, match="leverage"):
        mg.fall_to(0.9, 0.25)
    with pytest.raises(DataError, match="requirement"):
        mg.fall_to(1.5, 1.0)


@given(lev=st.floats(1.01, 3.0), dl=st.floats(0.01, 1.0), m=st.floats(0.05, 0.6),
       dm=st.floats(0.01, 0.3))  # fmt: skip
def test_more_leverage_or_a_higher_requirement_brings_liquidation_nearer(
    lev: float, dl: float, m: float, dm: float
) -> None:
    assert mg.fall_to(lev + dl, m) <= mg.fall_to(lev, m)
    if m + dm < 0.9:
        assert mg.fall_to(lev, m + dm) <= mg.fall_to(lev, m)
    assert mg.fall_to(lev, m, mg.WARNING_SHARE) <= mg.fall_to(lev, m)


def test_the_closed_form_fall_is_exactly_where_the_paths_breach() -> None:
    f = mg.fall_to(1.5, 0.25)
    long_low = np.array([[1.5 * (1 - f) * (1 + 1e-9)], [1.5 * (1 - f) * (1 - 1e-9)]])
    loan = np.full((2, 1), 0.5)
    assert mg.first_breach(long_low, loan, 0.25).tolist() == [-1, 0]


def test_an_intraday_breach_counts_even_if_the_close_recovers() -> None:
    f = mg.fall_to(1.5, 0.25)
    # Closes 5% above the liquidation level every day; the day-1 low dips below it.
    long_close = np.full((1, 3), 1.5 * (1 - f) * 1.05)
    loan = np.full((1, 3), 0.5)
    vol = np.full((1, 3), 0.01)
    dip = np.array([[0.0, 6.0, 0.0]])  # 6 volatilities = 6% below the lower close
    got = mg.margin_outlook(long_close, loan, vol, dip, 1.5, {"a": 1, "b": 2, "c": 3})
    assert got.prob_liquidation[0.25] == {"a": 0.0, "b": 1.0, "c": 1.0}
    calm = mg.margin_outlook(long_close, loan, vol, np.zeros((1, 3)), 1.5, {"c": 3})
    assert calm.prob_liquidation[0.25]["c"] == 0.0
    assert calm.prob_warning[0.25]["c"] == 0.0


def test_the_dip_is_measured_from_the_lower_of_the_two_closes() -> None:
    level = 1.5 * (1 - mg.fall_to(1.5, 0.25))
    # Day 1 closes 10% above the liquidation level but dipped 4% below day 0's lower close.
    long_close = np.array([[level * 1.03, level * 1.10]])
    got = mg.margin_outlook(long_close, np.full((1, 2), 0.5), np.full((1, 2), 0.01),
                            np.array([[0.0, 4.0]]), 1.5, {"b": 2})  # fmt: skip
    assert got.prob_liquidation[0.25]["b"] == 1.0


def test_excursions_by_hand_from_1962_with_bad_lows_counted_as_zero() -> None:
    days = pd.bdate_range("1961-12-01", "1964-06-30")
    rng = np.random.default_rng(1)
    close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, len(days))), index=days)
    low = close * 0.99
    low.iloc[-1] = close.iloc[-1] * 1.01  # a low above the close: bad data
    got = mg.excursions(close, low, date(1964, 6, 30), 0.94)
    # Day 1 has no previous close and day 2 no volatility forecast yet.
    real = close.loc["1962-01-02":]
    assert len(got) == len(real) - 2
    assert got[-1] == 0.0
    r = real.pct_change()
    var = r.pow(2).ewm(alpha=0.06, adjust=False).mean().shift(1)
    i = 300
    lower = min(real.iloc[i - 1], real.iloc[i])
    expected = (lower - 0.99 * real.iloc[i]) / real.iloc[i - 1] / np.sqrt(var.iloc[i])
    assert got[i - 2] == pytest.approx(expected, rel=1e-12)
    with pytest.raises(DataError, match="real intraday lows"):
        mg.excursions(close, low, date(1962, 6, 1), 0.94)


def _assets(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    days = pd.bdate_range("1990-01-01", periods=n)
    return pd.DataFrame({"sp500": rng.standard_t(4, n) * 0.01,
                         "treasury_10y": rng.normal(0, 0.004, n)}, index=days)  # fmt: skip


def _lev(weights: dict[str, float], leverage: float) -> ModelPortfolio:
    return ModelPortfolio(id="p", name="p", weights=weights, leverage=leverage, shown=True)


def test_the_engine_gives_a_consistent_margin_outlook_for_the_leveraged_portfolio() -> None:
    assets = _assets(2_000)
    as_of = assets.index[-1].date()
    settings = en.EngineSettings(paths=4_000)
    out = en.outlook(assets, _lev({"sp500": 1.0}, 2.0), 6.0, as_of, settings,
                     excursion_pool=np.array([0.0, 0.5, 1.0]))  # fmt: skip
    m = out.margin
    assert m is not None
    for req in (mg.MAINTENANCE, mg.HOUSE_STRESS):
        liq = list(m.prob_liquidation[req].values())
        assert liq == sorted(liq)  # longer horizons can only add breaches
        for h in en.HORIZONS:
            assert m.prob_warning[req][h] >= m.prob_liquidation[req][h]
    for h in en.HORIZONS:
        assert m.prob_liquidation[mg.HOUSE_STRESS][h] >= m.prob_liquidation[mg.MAINTENANCE][h]
    assert m.prob_liquidation[mg.HOUSE_STRESS]["1y"] > 0.0
    plain = en.outlook(assets, _lev({"sp500": 1.0}, 1.0), 0.0, as_of, settings)
    assert plain.margin is None


def test_leveraged_portfolios_need_one_stock_asset_and_the_excursions() -> None:
    assets = _assets(2_000)
    as_of = assets.index[-1].date()
    settings = en.EngineSettings(paths=100)
    with pytest.raises(DataError, match="one stock asset"):
        en.outlook(assets, _lev({"sp500": 0.6, "treasury_10y": 0.4}, 1.5), 6.0, as_of,
                   settings, excursion_pool=np.array([0.5]))  # fmt: skip
    with pytest.raises(DataError, match="intraday excursions"):
        en.outlook(assets, _lev({"sp500": 1.0}, 1.5), 6.0, as_of, settings)
