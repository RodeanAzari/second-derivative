"""Historical stress replay (phase 3c-i step 4, spec/09c).

An unleveraged one-asset portfolio replayed over a decline must fall exactly as the index did;
only recovered declines (final troughs) inside the assets' history are replayed; a leveraged
account is checked at the real intraday low.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from second_derivative.errors import DataError
from second_derivative.portfolio import margin as mg
from second_derivative.portfolio import replay as rp
from second_derivative.portfolio.config import ModelPortfolio


def _p(weights: dict[str, float], leverage: float = 1.0) -> ModelPortfolio:
    return ModelPortfolio(id="p", name="p", weights=weights, leverage=leverage, shown=True)


def _market() -> tuple[pd.Series, pd.DataFrame]:
    """Closes from 1970: up to 120 by day 10, down 25% to 90 by day 40, back above 120 at 80,
    then a 15% decline from day 90 that never recovers."""
    path = np.concatenate([np.linspace(100, 120, 11), np.linspace(118, 90, 30),
                           np.linspace(92, 121, 40), np.linspace(122, 125, 10),
                           np.linspace(124, 106, 20)])  # fmt: skip
    days = pd.bdate_range("1970-01-01", periods=len(path))
    close = pd.Series(path, index=days)
    r = close.pct_change()
    assets = pd.DataFrame({"sp500": r, "treasury_10y": 0.0002, "bill": 0.0001}, index=days)
    return close, assets


def test_an_unleveraged_index_portfolio_falls_exactly_as_the_index() -> None:
    close, assets = _market()
    got = rp.replay_all(assets, _p({"sp500": 1.0}), 1.5, close, close, date(1971, 1, 1))
    assert len(got) == 1  # the open decline at the end is left out
    x = got[0]
    assert (x.peak, x.trough) == (close.index[10], close.index[40])
    assert x.worst_drawdown == pytest.approx(0.25, abs=1e-12)
    assert x.index_depth == pytest.approx(0.25, abs=1e-12)
    assert x.end_return == pytest.approx(-0.25, abs=1e-12)
    assert x.first_breach_day == {}
    assert x.intraday_lows  # 1970 is after real lows begin


def test_declines_outside_the_assets_history_are_not_replayed() -> None:
    close, assets = _market()
    assets.loc[assets.index[20], "treasury_10y"] = np.nan
    got = rp.replay_all(assets, _p({"sp500": 0.6, "treasury_10y": 0.4}), 1.5, close, close,
                        date(1971, 1, 1))  # fmt: skip
    assert got == []
    # Recovered only after the as-of date: not final yet.
    assert rp.replay_all(assets, _p({"sp500": 1.0}), 1.5, close, close,
                         close.index[60].date()) == []  # fmt: skip


def test_a_leveraged_replay_is_checked_at_the_real_intraday_low() -> None:
    days = pd.bdate_range("1990-01-01", periods=4)
    close = pd.Series([100.0, 70.0, 75.0, 100.0], index=days)
    assets = pd.DataFrame({"sp500": close.pct_change(), "bill": 0.0}, index=days)
    # 1.5x: liquidation at a 55.6% fall at 25% maintenance (40% house: 44.4%) from the peak.
    low = close.copy()
    low.iloc[1] = 54.0  # an intraday low 46% below the peak: house stress breaches, normal not
    got = rp.replay_one(assets, _p({"sp500": 1.0}, 1.5), 0.0, (low / close).clip(upper=1.0),
                        days[0], days[1])  # fmt: skip
    dd, end, breach, cushion = got
    assert end == pytest.approx(-0.45)
    assert dd == pytest.approx(0.45)  # at the close: 1.5 x 30%
    assert breach == {mg.MAINTENANCE: None, mg.HOUSE_STRESS: 1}
    long_low, loan = 1.5 * 0.54, 0.5
    expected = (long_low - loan - 0.25 * long_low) / (long_low - loan)
    assert cushion[mg.MAINTENANCE] == pytest.approx(expected)
    assert cushion[mg.HOUSE_STRESS] < 0
    with pytest.raises(DataError, match="returns missing"):
        rp.replay_one(assets.drop(columns="bill").assign(bill=np.nan),
                      _p({"sp500": 1.0}, 1.5), 0.0, low / close, days[0], days[1])  # fmt: skip
