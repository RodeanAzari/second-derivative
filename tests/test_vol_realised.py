"""Realised variance: window arithmetic, estimators and no look-ahead (spec/20.2; 3d step 2).

Window session lists below are written out by hand from the NYSE holiday calendar, not taken
from the code under test.
"""

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from second_derivative.conventions.calendar import trading_days
from second_derivative.errors import ConfigError, DataError
from second_derivative.volatility import config as vconfig
from second_derivative.volatility import realised as rv

YEAR = 252


def _ordinal_variance(start: date, end: date) -> pd.Series:
    """Daily variance on every session, equal to the date's ordinal x 1e-9 (each day distinct)."""
    days = trading_days(start, end)
    return pd.Series([d.toordinal() * 1e-9 for d in days], index=pd.DatetimeIndex(days))


def _expected(sessions: list[date]) -> float:
    return YEAR * sum(d.toordinal() * 1e-9 for d in sessions) / len(sessions)


def _one(daily: pd.Series, as_of: date, days: int, side: rv.Side) -> float:
    out = rv.window_variance(daily, [as_of], days, side=side, trading_days_per_year=YEAR)
    return float(out.iloc[0])


@pytest.mark.parametrize(
    ("as_of", "days", "side", "sessions"),
    [
        # Christmas 2024 (Wed) closed; window ends Sunday 29th.
        (date(2024, 12, 20), 9, "forward", [date(2024, 12, d) for d in (23, 24, 26, 27)]),
        # Month end into a leap February with Presidents' Day (19th) closed, to Friday 1 March.
        (
            date(2024, 1, 31),
            30,
            "forward",
            [date(2024, 2, d) for d in (1, 2, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16)]
            + [date(2024, 2, d) for d in (20, 21, 22, 23, 26, 27, 28, 29)]
            + [date(2024, 3, 1)],
        ),
        # Good Friday 2023 (7 April) closed; as-of on a Friday month end.
        (date(2023, 3, 31), 9, "forward", [date(2023, 4, d) for d in (3, 4, 5, 6)]),
        # Trailing from a Saturday: (19 Dec, 28 Dec].
        (date(2024, 12, 28), 9, "trailing", [date(2024, 12, d) for d in (20, 23, 24, 26, 27)]),
        # Forward from a Saturday starts on Monday: (28 Dec, 6 Jan], New Year's Day closed,
        # Monday 6 January the last day in.
        (
            date(2024, 12, 28),
            9,
            "forward",
            [date(2024, 12, 30), date(2024, 12, 31)] + [date(2025, 1, d) for d in (2, 3, 6)],
        ),
    ],
)
def test_window_sessions_by_hand(
    as_of: date, days: int, side: rv.Side, sessions: list[date]
) -> None:
    daily = _ordinal_variance(date(2022, 12, 1), date(2025, 3, 31))
    assert _one(daily, as_of, days, side) == pytest.approx(_expected(sessions), rel=1e-12)


def test_constant_daily_variance_annualises() -> None:
    days = trading_days(date(2020, 1, 2), date(2020, 12, 31))
    daily = pd.Series(1e-4, index=pd.DatetimeIndex(days))
    out = rv.window_variance(
        daily, [date(2020, 3, 2), date(2020, 6, 30)], 93, side="forward", trading_days_per_year=YEAR
    )
    assert out.to_numpy() == pytest.approx([0.0252, 0.0252], rel=1e-12)
    assert rv.volatility_pct(out).to_numpy() == pytest.approx([100 * math.sqrt(0.0252)] * 2)


def test_window_outside_data_is_nan_and_edges_count() -> None:
    daily = _ordinal_variance(date(2024, 1, 2), date(2024, 3, 28))
    # Forward window ending exactly on the last session (28 March) is covered...
    assert not math.isnan(_one(daily, date(2024, 3, 19), 9, "forward"))
    # ...one ending a day later (29 March is Good Friday, so 1 April) is not.
    assert math.isnan(_one(daily, date(2024, 3, 23), 9, "forward"))
    # Trailing window starting with the first session (2 Jan) is covered...
    assert _one(daily, date(2024, 1, 5), 4, "trailing") == pytest.approx(
        _expected([date(2024, 1, d) for d in (2, 3, 4, 5)])
    )
    # ...one reaching back to 29 December is not.
    assert math.isnan(_one(daily, date(2024, 1, 5), 9, "trailing"))
    # A window holding no session at all is unknown, never zero.
    assert math.isnan(_one(daily, date(2024, 1, 5), 2, "forward"))


def test_window_ignores_the_size_of_values_outside_it() -> None:
    """A huge day outside a window must not change one digit of the window's variance."""
    daily = _ordinal_variance(date(2024, 1, 2), date(2024, 3, 28))
    shocked = daily.copy()
    shocked.iloc[0] = 1e12
    for side in ("forward", "trailing"):
        as_of = date(2024, 2, 16)
        assert _one(shocked, as_of, 9, side) == _one(daily, as_of, 9, side)


def test_log_returns_dated_by_later_close() -> None:
    days = pd.DatetimeIndex(trading_days(date(2024, 1, 2), date(2024, 1, 4)))
    closes = pd.Series([100.0, 110.0, 99.0], index=days)
    returns = rv.log_returns(closes)
    assert [ts.date() for ts in returns.index] == [date(2024, 1, 3), date(2024, 1, 4)]
    assert returns.to_numpy() == pytest.approx([math.log(1.1), math.log(0.9)])
    assert rv.close_to_close_variance(closes).to_numpy() == pytest.approx(
        [math.log(1.1) ** 2, math.log(0.9) ** 2]
    )


def _ohlc(rows: list[tuple[float, float, float, float]], start: date) -> pd.DataFrame:
    days = trading_days(start, start + timedelta(days=10))[: len(rows)]
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=days)


def test_range_estimators_against_formulas() -> None:
    # O 100, H 110, L 100, C 105. Parkinson: ln(1.1)^2 / (4 ln 2) = 0.0032763714.
    # Garman-Klass: 0.5 ln(1.1)^2 - (2 ln 2 - 1) ln(1.05)^2 = 0.0036224491.
    frame = _ohlc([(100.0, 110.0, 100.0, 105.0), (50.0, 50.0, 50.0, 50.0)], date(2024, 1, 2))
    park = rv.parkinson_variance(frame, date(2024, 1, 2))
    gk = rv.garman_klass_variance(frame, date(2024, 1, 2))
    assert park.to_numpy() == pytest.approx([0.0032763714, 0.0], abs=1e-10)
    assert gk.to_numpy() == pytest.approx([0.0036224491, 0.0], abs=1e-10)


def test_range_estimators_start_at_from_date() -> None:
    # Before the start the open, high and low are copies of the close (H < O here would fail).
    frame = _ohlc(
        [(100.0, 90.0, 95.0, 100.0), (100.0, 104.0, 98.0, 101.0), (101.0, 103.0, 99.0, 100.0)],
        date(2024, 1, 2),
    )
    out = rv.parkinson_variance(frame, date(2024, 1, 3))
    assert [ts.date() for ts in out.index] == [date(2024, 1, 3), date(2024, 1, 4)]


def test_range_estimators_recover_known_variance() -> None:
    """Both are unbiased for a driftless Brownian path (the papers' assumption)."""
    rng = np.random.default_rng(20261218)
    n_days, steps, sigma = 3000, 2000, 0.01
    paths = np.cumsum(rng.normal(0.0, sigma / math.sqrt(steps), (n_days, steps)), axis=1)
    log_open = np.zeros(n_days)
    log_high = np.maximum(paths.max(axis=1), 0.0)
    log_low = np.minimum(paths.min(axis=1), 0.0)
    days = trading_days(date(2000, 1, 3), date(2015, 12, 31))[:n_days]
    frame = pd.DataFrame(
        {
            "open": np.exp(log_open),
            "high": np.exp(log_high),
            "low": np.exp(log_low),
            "close": np.exp(paths[:, -1]),
        },
        index=days,
    )
    # Discrete sampling shortens the range by about 0.58 sigma / sqrt(steps) (2-3% of variance).
    for estimator in (rv.parkinson_variance, rv.garman_klass_variance):
        mean = estimator(frame, days[0]).mean()
        assert mean == pytest.approx(sigma**2, rel=0.06), estimator.__name__


@pytest.mark.parametrize(
    "rows",
    [
        [(100.0, 104.0, 98.0, 105.0)],  # close above high
        [(97.0, 104.0, 98.0, 100.0)],  # open below low
        [(100.0, 104.0, 0.0, 100.0)],  # zero price
    ],
)
def test_bad_ohlc_refused(rows: list[tuple[float, float, float, float]]) -> None:
    with pytest.raises(DataError):
        rv.garman_klass_variance(_ohlc(rows, date(2024, 1, 2)), date(2024, 1, 2))


def test_bad_closes_refused() -> None:
    days = trading_days(date(2024, 1, 2), date(2024, 1, 10))
    closes = pd.Series(100.0, index=pd.DatetimeIndex(days))
    with pytest.raises(DataError, match="sessions missing"):
        rv.log_returns(closes.drop(closes.index[2]))
    saturday = pd.Series(100.0, index=pd.DatetimeIndex([date(2024, 1, 6)]))
    with pytest.raises(DataError, match="other days"):
        rv.log_returns(pd.concat([closes, saturday]).sort_index())
    with pytest.raises(DataError, match="positive"):
        rv.log_returns(closes.where(closes.index != closes.index[3], -1.0))
    with pytest.raises(DataError, match="non-finite"):
        rv.log_returns(closes.where(closes.index != closes.index[3], np.nan))
    with pytest.raises(DataError, match="no data"):
        rv.log_returns(closes.iloc[:0])
    with pytest.raises(DataError, match="negative"):
        rv.window_variance(
            closes - 101.0, [date(2024, 1, 3)], 9, side="forward", trading_days_per_year=YEAR
        )


SESSIONS = trading_days(date(2019, 1, 2), date(2020, 12, 31))


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    position=st.integers(100, len(SESSIONS) - 100),
    days=st.sampled_from([9, 30, 93]),
    weekend_shift=st.integers(0, 2),
)
# A difference of running sums let rounding from outside the window in (relative 7e-11).
@example(seed=1358091, position=360, days=9, weekend_shift=2)
def test_no_look_ahead(seed: int, position: int, days: int, weekend_shift: int) -> None:
    """Target sees only days after A; a trailing input only days on or before A."""
    rng = np.random.default_rng(seed)
    index = pd.DatetimeIndex(SESSIONS)
    closes = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(index)))), index=index)
    as_of = SESSIONS[position] + timedelta(days=weekend_shift)  # sometimes not a session
    stamp = pd.Timestamp(as_of)
    boundary = index[index <= stamp][-1]  # the last close known at A

    def value(c: pd.Series, side: rv.Side) -> float:
        daily = rv.close_to_close_variance(c)
        return _one(daily, as_of, days, side)

    forward, trailing = value(closes, "forward"), value(closes, "trailing")
    # Changing every close before A's last close leaves the target unchanged.
    shaken = closes.where(index >= boundary, closes * rng.uniform(0.5, 1.5, len(index)))
    assert value(shaken, "forward") == pytest.approx(forward, rel=1e-12)
    # Dropping everything after A, or changing it, leaves the trailing input unchanged.
    assert value(closes[index <= stamp], "trailing") == pytest.approx(trailing, rel=1e-12)
    moved = closes.where(index <= stamp, closes * rng.uniform(0.5, 1.5, len(index)))
    assert value(moved, "trailing") == pytest.approx(trailing, rel=1e-12)
    # And the target does move when a day inside its window moves (it is not constant).
    inside = index[(index > stamp) & (index <= stamp + pd.Timedelta(days=days))][0]
    bumped = closes.where(index < inside, closes * 1.05)
    assert value(bumped, "forward") != pytest.approx(forward, rel=1e-9)


def test_config_loads_and_rejects_bad_files(tmp_path: Path) -> None:
    config = vconfig.load_volatility_config()
    assert config.windows_calendar_days == (9, 30, 93)
    assert config.trading_days_per_year == YEAR
    bad = tmp_path / "volatility.yaml"
    bad.write_text(
        "windows_calendar_days: [9, 9]\ntrading_days_per_year: 252\nrange_inputs_from: 1982-04-21\n"
    )
    with pytest.raises(ConfigError, match=str(bad)):
        vconfig.load_volatility_config(bad)
    with pytest.raises(ConfigError):
        vconfig.load_volatility_config(tmp_path / "missing.yaml")
