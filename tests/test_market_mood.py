"""Market mood (spec/decisions.md 2026-11-21): its parts, fixtures and no look-ahead."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.indicators import custom
from second_derivative.indicators.transforms import CUSTOM

PARAMS = {
    "momentum_periods": 5,
    "vix_ma_periods": 5,
    "credit_periods": 3,
    "haven_periods": 3,
    "put_call_periods": 2,
    "maturity_years": 10.0,
    "rank_periods": 20,
    "min_rank_periods": 10,
    "max_age_days": 7,
    "min_components": 3,
}


def daily(values: np.ndarray | list[float], start: str = "2000-01-01") -> pd.Series:
    return pd.Series(
        values, index=pd.date_range(start, periods=len(values), freq="D"), dtype="float64"
    )


def inputs(seed: int, n: int = 80) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    return {
        "prices": daily(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))),
        "vix": daily(20.0 + np.cumsum(rng.normal(0, 0.5, n)).clip(-15, None)),
        "yield10_pct": daily(5.0 + np.cumsum(rng.normal(0, 0.03, n))),
        "credit_spread_pct": daily(2.0 + np.cumsum(rng.normal(0, 0.02, n))),
        "put_call": daily(0.9 + rng.normal(0, 0.05, n)),
    }


def mood(data: dict[str, pd.Series], **overrides: float) -> pd.Series:
    return custom.market_mood(**data, **{**PARAMS, **overrides})  # type: ignore[arg-type]


def test_registered() -> None:
    assert {"rolling_mean", "stock_bond_gap", "market_mood"} <= set(CUSTOM)


def test_rolling_mean() -> None:
    out = custom.rolling_mean(daily([1.0, 2.0, 6.0, 4.0]), 2)
    assert np.isnan(out.iloc[0])
    assert out.iloc[1:].tolist() == [1.5, 4.0, 5.0]


def test_midrank_hand_values_and_flat_series() -> None:
    out = custom.trailing_midrank(np.array([1.0, 2.0, 3.0, 2.0]), 3, 1)
    # Ranked among the last three values present, including itself; ties count half:
    # last value 2 in [2, 3, 2]: none below, two equal -> 100 x 1 / 3.
    np.testing.assert_allclose(out, [50.0, 75.0, 250.0 / 3.0, 100.0 / 3.0])
    np.testing.assert_allclose(custom.trailing_midrank(np.full(6, 4.0), 3, 1), 50.0)


def test_midrank_needs_enough_values_and_skips_gaps() -> None:
    out = custom.trailing_midrank(np.array([1.0, np.nan, 3.0, 2.0]), 4, 3)
    assert np.isnan(out[:3]).all()  # value missing, or only 1-2 values present
    assert out[3] == pytest.approx(100.0 * 1.5 / 3.0)
    assert len(custom.trailing_midrank(np.array([]), 3, 1)) == 0


def test_stock_bond_gap_carry_only_when_yield_flat() -> None:
    prices = daily([100.0] * 21)
    out = custom.stock_bond_gap(prices, daily([5.0] * 21), 20, 10.0)
    assert np.isnan(out.iloc[:20]).all()
    # Flat stocks; a par bond repriced at the same yield is still at par: coupon for 20 days.
    assert out.iloc[20] == pytest.approx(-0.05 * 20 / 365.25)


def test_stock_bond_gap_reprices_the_bond() -> None:
    # A 10-year 5% bond at a 6% yield is worth 92.56 per 100 (standard bond table value).
    out = custom.stock_bond_gap(daily([100.0, 110.0]), daily([5.0, 6.0]), 1, 10.0)
    carry = 0.05 / 365.25
    assert out.iloc[1] == pytest.approx(0.10 - (0.92561 - 1.0 + carry), abs=1e-5)


def test_flat_market_scores_fifty() -> None:
    n = 40
    flat = {
        "prices": daily([100.0] * n),
        "vix": daily([20.0] * n),
        "yield10_pct": daily([4.0] * n),
        "credit_spread_pct": daily([2.0] * n),
        "put_call": daily([0.9] * n),
    }
    out = mood(flat).dropna()
    assert len(out) > 0
    np.testing.assert_allclose(out.to_numpy(), 50.0)


@pytest.mark.parametrize(
    ("name", "factor", "direction"),
    [
        ("prices", 1.05, +1),  # rally: momentum and stocks-vs-bonds up = greed
        ("vix", 1.5, -1),  # VIX jumps above its average = fear
        ("credit_spread_pct", 1.3, -1),  # spread widens = fear
        ("yield10_pct", 0.8, -1),  # Treasuries rally, stocks lag = fear
        ("put_call", 1.5, -1),  # put buying = fear
    ],
)
def test_each_part_moves_the_mood_its_stated_way(name: str, factor: float, direction: int) -> None:
    strict = 0
    for seed in range(8):
        data = inputs(seed)
        base = mood(data).iloc[-1]
        bumped = dict(data)
        s = data[name].copy()
        s.iloc[-1] *= factor
        bumped[name] = s
        moved = mood(bumped).iloc[-1] - base
        # Never the wrong way; no change only when the part was already at its window's extreme.
        assert np.sign(moved) in (0, direction), (seed, moved)
        strict += int(np.sign(moved) == direction)
    assert strict >= 5


def test_needs_min_components() -> None:
    data = inputs(1)
    empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    two = {**data, "vix": empty, "credit_spread_pct": empty, "put_call": empty}
    assert mood(two).isna().all()  # momentum and stocks-vs-bonds only
    three = {**two, "credit_spread_pct": data["credit_spread_pct"]}
    assert mood(three).notna().any()


def test_stopped_feed_drops_out() -> None:
    data = inputs(2)
    empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    stopped = {**data, "put_call": data["put_call"].iloc[:40]}
    without = mood({**data, "put_call": empty})
    out = mood(stopped)
    # More than max_age_days after its last value, the put/call part is left out.
    cutoff = data["put_call"].index[39] + pd.Timedelta(days=PARAMS["max_age_days"])
    late = out.index > cutoff
    pd.testing.assert_series_equal(out[late], without[late])
    both = ~late & out.notna() & without.notna()
    assert not np.allclose(out[both], without[both])


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), cut=st.integers(1, 79))
def test_no_look_ahead(seed: int, cut: int) -> None:
    data = inputs(seed)
    end = data["prices"].index[cut]
    short = mood({k: v.loc[:end] for k, v in data.items()})
    full = mood(data).loc[:end]
    pd.testing.assert_series_equal(short, full, rtol=1e-9)
    gap_short = custom.stock_bond_gap(data["prices"].loc[:end], data["yield10_pct"], 3, 10.0)
    gap_full = custom.stock_bond_gap(data["prices"], data["yield10_pct"], 3, 10.0).loc[:end]
    pd.testing.assert_series_equal(gap_short, gap_full, rtol=1e-9)
