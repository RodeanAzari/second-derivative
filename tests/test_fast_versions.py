"""The fast versions of the loops that simulated markets run most, each against the plain loop
that defines it. Simulated p values come from comparing AUCs, so equal means equal, not close."""

from typing import Literal

import numpy as np
import pandas as pd
import pytest

from second_derivative.analog.events import decline_positions, declines_from_highs
from second_derivative.backtest.labels import drawdown_episodes, forward_min_return, rebound_label
from second_derivative.backtest.simulated import _rank_at
from second_derivative.backtest.simulated_sector_run import _cell, _cells_without
from second_derivative.conventions.calendar import count_to
from second_derivative.errors import DataError
from second_derivative.indicators.custom import _absorption_ratios, _range_max
from second_derivative.indicators.transforms import streak
from second_derivative.sectors.history import sector_returns
from second_derivative.validation.panel import Panel


def walk(n: int, seed: int, sd: float = 0.02) -> np.ndarray:
    steps = np.random.default_rng(seed).normal(0.0, sd, n)
    return np.asarray(100.0 * np.exp(np.cumsum(steps)))


# --- Calendar months ----------------------------------------------------------------------------


@pytest.mark.parametrize("unit", ["ns", "s"])
@pytest.mark.parametrize("months", [-14, -1, 0, 1, 12])
def test_count_to_equals_a_plain_count_at_month_ends_too(
    months: int, unit: Literal["ns", "s"]
) -> None:
    days = pd.bdate_range("1999-10-20", "2001-04-10").as_unit(unit)
    for side in ("left", "right"):
        want = []
        for d in days:
            end = d + pd.DateOffset(months=months)
            want.append(sum((x < end) if side == "left" else (x <= end) for x in days))
        np.testing.assert_array_equal(count_to(days, months, side), want)


def test_count_to_tells_dates_apart_and_gives_each_caller_its_own_array() -> None:
    a = pd.date_range("2000-01-31", periods=40, freq="D")
    first = count_to(a, 1)
    kept = first.copy()
    first[:] = -1
    np.testing.assert_array_equal(count_to(a, 1), kept)
    b = pd.DatetimeIndex([*a[:-1], "2002-01-01"]).as_unit(a.unit)  # only the last date differs
    assert count_to(b, 12)[-2] == 39
    assert count_to(a, 12)[-2] == 40


def test_count_to_keeps_time_units_apart() -> None:
    stamps = np.arange(40) * 86400
    seconds, nanoseconds = (pd.DatetimeIndex(stamps.view(f"M8[{u}]")) for u in ("s", "ns"))
    assert count_to(seconds, 1)[0] == 32  # to 1 February
    assert count_to(nanoseconds, 1)[0] == 40  # all within one millisecond


def test_an_open_window_stays_unknown_and_one_that_ends_on_the_last_day_is_known() -> None:
    days = pd.date_range("2000-01-01", "2000-03-01", freq="D")
    fwd = forward_min_return(pd.Series(np.linspace(10.0, 9.0, len(days)), index=days), 1)
    assert fwd.last_valid_index() == pd.Timestamp("2000-02-01")


# --- Ranks among the values so far --------------------------------------------------------------


def plain_rank(v: np.ndarray, at: np.ndarray, value: np.ndarray, ready: np.ndarray) -> np.ndarray:
    out = np.full(len(at), np.nan)
    for i in np.flatnonzero(ready):
        past = v[: at[i]].tolist()
        below, equal = sum(p < value[i] for p in past), sum(p == value[i] for p in past) + 1
        out[i] = 100.0 * (below + 0.5 * equal) / (len(past) + 1)
    return out


@pytest.mark.parametrize("seed", range(60))
def test_rank_among_past_values_equals_a_plain_count(seed: int) -> None:
    g = np.random.default_rng(seed)
    n, weeks = int(g.integers(1, 90)), int(g.integers(0, 50))
    v = g.integers(-3, 4, n).astype("float64") if seed % 2 else g.normal(size=n)
    if seed % 5 == 0:
        v[g.random(n) < 0.2] = np.inf
    at = np.sort(g.integers(-1, n, weeks))
    value = np.where(at >= 0, v[np.clip(at, 0, None)], np.nan)
    if seed % 3 == 0:  # a late input: the value read is not the one in the history, or missing
        value = value + g.integers(-1, 2, weeks) * 0.5
        value[g.random(weeks) < 0.2] = np.nan
    ready = (at >= 0) & (g.random(weeks) < 0.8)
    np.testing.assert_array_equal(_rank_at(v, at, value, ready), plain_rank(v, at, value, ready))


# --- Transforms ---------------------------------------------------------------------------------


def test_range_maximum_equals_a_plain_loop() -> None:
    g = np.random.default_rng(3)
    v = g.normal(size=(200, 3))
    start = g.integers(0, 199, 300)
    stop = np.minimum(start + g.integers(1, 140, 300), 200)
    want = [v[a:b].max(axis=0) for a, b in zip(start, stop, strict=True)]
    np.testing.assert_array_equal(_range_max(v, start, stop), want)
    assert _range_max(v, start[:0], stop[:0]).shape == (0, 3)


@pytest.mark.parametrize("negative", [True, False])
def test_streak_equals_a_plain_loop(negative: bool) -> None:
    v = np.random.default_rng(5).integers(-2, 3, 400).astype("float64")
    v[[0, 7, 8, 150, 399]] = np.nan
    want, run = [], 0
    for x in v:
        run = run + 1 if (x < 0 if negative else x > 0) else 0
        want.append(np.nan if np.isnan(x) else run)
    np.testing.assert_array_equal(streak(pd.Series(v), negative), want)


def test_absorption_equals_the_weighted_covariance_of_each_window_as_columns_come_and_go() -> None:
    g = np.random.default_rng(9)
    window, half_life, rows = 40, 20.0, 700  # more rows than one batch holds
    x = g.normal(size=(rows, 7)) + 0.6 * g.normal(size=(rows, 1))
    x[:300, 5] = np.nan  # joins in the middle of a batch
    x[410:415, 2] = np.nan
    x[60:90, :4] = np.nan  # too few columns for a while
    got = _absorption_ratios(x, window, half_life, 0.3, 4)
    w = np.exp2(-np.arange(window)[::-1] / half_life)
    w = w / w.sum()
    for i in range(rows):
        part = x[max(i - window + 1, 0) : i + 1]
        part = part[:, ~np.isnan(part).any(axis=0)]
        if len(part) < window or part.shape[1] < 4:
            assert np.isnan(got[i])
            continue
        dev = part - w @ part
        eig = np.linalg.eigvalsh((w[:, None] * dev).T @ dev)
        top = max(1, round(0.3 * part.shape[1]))
        assert got[i] == pytest.approx(eig[-top:].sum() / eig.sum(), rel=1e-10)


@pytest.mark.parametrize("rows", [1, 39, 40, 41])
def test_a_panel_shorter_than_the_absorption_window_has_no_value(rows: int) -> None:
    x = np.random.default_rng(1).normal(size=(rows, 5))
    got = _absorption_ratios(x, 40, 20.0, 0.2, 4)
    assert np.isnan(got[:39]).all()
    assert not np.isnan(got[39:]).any()


# --- Declines and labels ------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("depth", [0.0, 0.05, 0.2])
def test_declines_equal_a_plain_walk_through_the_closes(seed: int, depth: float) -> None:
    v = walk(400, seed)
    if seed % 2:
        v = np.round(v)  # equal closes: a tie with the high ends a decline, a tied low does not
    want, peak, trough = [], 0, 0
    for i in range(1, len(v)):
        if v[i] >= v[peak]:
            if trough != peak:
                want.append((peak, trough, i))
            peak = trough = i
        elif v[i] < v[trough]:
            trough = i
    if trough != peak:
        want.append((peak, trough, len(v)))
    want = [w for w in want if 1.0 - v[w[1]] / v[w[0]] >= depth - 1e-12]
    assert decline_positions(v, depth) == want
    days = pd.bdate_range("1980-01-01", periods=len(v))
    found = declines_from_highs(pd.Series(v, index=days), depth)
    assert [(d.peak, d.trough) for d in found] == [(days[a], days[b]) for a, b, _ in want]
    assert [d.recovery for d in found] == [days[r] if r < len(v) else None for *_, r in want]


def test_no_close_has_no_decline() -> None:
    assert decline_positions(np.empty(0), 0.1) == []


@pytest.mark.parametrize("seed", range(6))
def test_rebound_equals_its_definition_day_by_day(seed: int) -> None:
    days = pd.bdate_range("1980-01-01", periods=2200)
    v = walk(len(days), seed, 0.012) * np.exp(0.0004 * np.arange(len(days)))
    closes = pd.Series(v, index=days)
    want = np.full(len(v), np.nan)
    for e in drawdown_episodes(closes):
        for t in range(e.start, e.end + 1):
            year = days[t] + pd.DateOffset(months=12)
            if year > days[-1]:
                continue
            ahead = v[t + 1 : days.searchsorted(year, side="right")]
            half = int(days.searchsorted(days[t] + pd.DateOffset(months=6), side="right"))
            low = v[e.start : t + 1].min()
            want[t] = ahead.min() >= low - 1e-9 and v[half - 1] > v[t] and ahead[-1] > v[t]
    assert {0.0, 1.0} <= set(want.tolist())
    np.testing.assert_array_equal(rebound_label(closes), want)


# --- Sector returns and AUCs --------------------------------------------------------------------


def holdings() -> tuple[pd.DataFrame, pd.DataFrame]:
    g = np.random.default_rng(11)
    days = pd.bdate_range("1990-01-10", "1991-02-20")
    names = [f"i{k}" for k in range(10)]
    daily = pd.DataFrame(g.normal(0.0, 1.5, (len(days), 10)), index=days, columns=names)
    months = pd.date_range("1990-01-01", "1991-02-01", freq="MS")
    w = pd.DataFrame(g.random((len(months), 10)), index=months, columns=names)
    w.iloc[:4, 3] = 0.0  # joins in May
    w = w.div(w.sum(axis=1), axis=0)
    w.iloc[1] = np.nan  # a month with no industry in
    daily.loc["1990-01":"1990-04", "i3"] = np.nan
    return daily, w


def test_sector_return_equals_a_buy_and_hold_month_by_month() -> None:
    daily, w = holdings()
    want = []
    for month, part in daily.groupby(pd.DatetimeIndex(daily.index).to_period("M")):
        value = w.loc[month.to_timestamp()].to_numpy()
        for r in part.to_numpy() / 100.0:
            new = np.where(value > 0, value * (1.0 + np.nan_to_num(r)), value)
            want.append(float(new.sum()) / float(value.sum()) - 1.0)
            value = new
    np.testing.assert_allclose(sector_returns(daily, w), want, rtol=0, atol=1e-14)


def test_a_missing_return_or_weight_is_named_by_its_first_day() -> None:
    daily, w = holdings()
    daily.loc["1990-09-12", "i2"] = np.nan
    daily.loc["1990-07-03", "i7"] = np.inf
    with pytest.raises(DataError, match="missing industry return on 1990-07-03"):
        sector_returns(daily, w)
    with pytest.raises(DataError, match="no weights for month 1990-06"):
        sector_returns(daily, w.drop(pd.to_datetime(["1990-08-01", "1990-06-01"])))


@pytest.mark.parametrize("seed", range(8))
def test_leaving_weeks_out_at_once_equals_scoring_the_rest_each_time(seed: int) -> None:
    g = np.random.default_rng(seed)
    n = 150
    x = np.round(g.normal(size=(n, 2)), 1 if seed % 2 else 6)  # with and without ties
    y = (np.sin(np.arange(n) / 9.0)[:, None] + g.normal(0, 0.3, (n, 2)) > 0.6).astype("float64")
    y[g.random((n, 2)) < 0.1] = np.nan
    days = pd.date_range("1980-01-31", periods=n, freq="ME")
    flat = np.ones((n, 2), dtype=bool)
    p = Panel(("a", "b"), days, x, y, flat, flat.astype("float64"), 12, ((), ()))
    rows = ~np.isnan(y[:, 1]) & (np.arange(n) > 10)
    last_event = int(np.flatnonzero(y[:, 1] == 1.0)[-1])
    spans = [(0, 5), (20, 60), (90, n), (40, 40), (0, last_event + 1), (0, n)]
    want = []
    for a, b in spans:
        keep = rows.copy()
        keep[a:b] = False
        want.append(_cell(p, 1, keep))
    assert _cells_without(p, 1, rows, spans) == want
    assert want[-1] == want[-2] == (0.0, 0)
