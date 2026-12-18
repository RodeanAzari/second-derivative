"""Level calculator (spec/20.7; 3d step 6a): schedule, model and option-priced surfaces.

The required properties (§15.3 (6), spec/20.7): touch chance never below finish chance; falls
as the level moves away; rises with the date; 1 at the last close; driftless touch close to
twice finish; no look-ahead; same seed, same surface.
"""

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from second_derivative.conventions.calendar import trading_days
from second_derivative.errors import DataError
from second_derivative.volatility import models as vm
from second_derivative.volatility import touch as vt

YEAR = 252
AS_OF = date(2015, 3, 2)


def test_variance_schedule_by_hand() -> None:
    # 9 days: 6 sessions at 0.04 / 252; 30 days: 21 sessions totalling 0.05 x 21 / 252, so the
    # next 15 sessions carry (0.05 x 21 - 0.04 x 6) / 252 / 15 each.
    sched = vt.variance_schedule({9: (6, 0.04), 30: (21, 0.05)}, YEAR)
    assert len(sched) == 21
    assert sched[:6] == pytest.approx([0.04 / YEAR] * 6)
    assert sched[6:] == pytest.approx([(0.05 * 21 - 0.04 * 6) / YEAR / 15] * 15)
    assert sched[:6].sum() == pytest.approx(0.04 * 6 / YEAR)
    assert sched.sum() == pytest.approx(0.05 * 21 / YEAR)


def test_variance_schedule_floor_and_errors() -> None:
    # 30-day total below the 9-day total: the increment is floored at 1% of the 9-day daily.
    sched = vt.variance_schedule({9: (6, 0.04), 30: (21, 0.01)}, YEAR)
    assert sched[6:] == pytest.approx([0.01 * 0.04 / YEAR] * 15)
    with pytest.raises(DataError, match="not more"):
        vt.variance_schedule({9: (6, 0.04), 30: (6, 0.05)}, YEAR)
    with pytest.raises(DataError, match="positive"):
        vt.variance_schedule({9: (6, float("nan"))}, YEAR)
    with pytest.raises(DataError):
        vt.variance_schedule({}, YEAR)


def test_standardised_residuals() -> None:
    days = pd.DatetimeIndex(trading_days(date(2000, 1, 3), date(2004, 12, 31)))
    rng = np.random.default_rng(1)
    var = pd.Series(rng.uniform(1e-5, 4e-4, len(days)), index=days)
    returns = pd.Series(0.001 + np.sqrt(var) * rng.normal(0, 1, len(days)), index=days)
    z = vt.standardised_residuals(returns, var)
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert np.mean(z**2) == pytest.approx(1.0)
    with pytest.raises(DataError, match="positive"):
        vt.standardised_residuals(returns, var * 0.0)
    with pytest.raises(DataError, match="500"):
        vt.standardised_residuals(returns.iloc[:100], var.iloc[:100])


def test_garch_conditional_variance_follows_the_recursion() -> None:
    days = pd.DatetimeIndex(trading_days(date(2000, 1, 3), date(2003, 12, 31)))
    rng = np.random.default_rng(2)
    returns = pd.Series(rng.normal(0, 0.01, len(days)), index=days)
    fit = vm.GarchFit(omega=0.02, alpha=0.03, gamma=0.10, beta=0.88, nu=6.0, n_obs=0)
    v = vm.garch_conditional_variance(returns, fit).to_numpy() * 100**2  # percent squared
    r = returns.to_numpy() * 100
    t = 500
    expected = 0.02 + (0.03 + 0.10 * (r[t - 1] < 0)) * r[t - 1] ** 2 + 0.88 * v[t - 1]
    assert v[t] == pytest.approx(expected, rel=1e-10)


def _iid_surface(seed: int = 3, daily_sd: float = 0.01) -> vt.Surface:
    rng = np.random.default_rng(seed)
    residuals = rng.standard_normal(60_000)
    dates = vt.sessions_ahead(AS_OF)
    schedule = np.full(len(dates), daily_sd**2)
    paths = vt.model_log_paths(residuals, schedule, rng)
    return vt.surface_from_paths(paths, vt.LEVELS_PCT, AS_OF, dates)


@pytest.fixture(scope="module")
def iid() -> vt.Surface:
    return _iid_surface()


def _option() -> vt.Surface:
    return vt.option_surface({9: 18.0, 30: 20.0, 93: 22.0}, AS_OF)


def _check_properties(s: vt.Surface) -> None:
    zero = int(np.flatnonzero(s.levels_pct == 0.0)[0])
    assert (s.touch[zero] == 1.0).all()
    assert np.isnan(s.finish[zero]).all()
    defined = ~np.isnan(s.finish)
    assert (s.touch[defined] >= s.finish[defined] - 1e-12).all()
    # Falls as the level moves away from the close, on each side.
    assert (np.diff(s.touch[: zero + 1], axis=0) >= -1e-12).all()
    assert (np.diff(s.touch[zero:], axis=0) <= 1e-12).all()
    # Rises with the date.
    assert (np.diff(s.touch, axis=1) >= -1e-12).all()
    assert ((s.touch >= 0) & (s.touch <= 1)).all()


def test_model_surface_properties(iid: vt.Surface) -> None:
    _check_properties(iid)


def test_option_surface_properties() -> None:
    _check_properties(_option())


def test_driftless_touch_close_to_twice_finish(iid: vt.Surface) -> None:
    """Reflection principle; daily closes miss some touches, so a little below twice."""
    for level in (-5.0, -10.0, 5.0, 10.0):
        row = int(np.flatnonzero(iid.levels_pct == level)[0])
        ratio = iid.touch[row, -1] / iid.finish[row, -1]
        assert 1.6 < ratio < 2.02, (level, ratio)


def test_model_finish_matches_the_normal_law(iid: vt.Surface) -> None:
    """With i.i.d. normal residuals the finish chance is Phi(ln(level) / (sd sqrt(n)))."""
    n = len(iid.dates)
    for level in (-10.0, -5.0, 3.0, 7.0):
        row = int(np.flatnonzero(iid.levels_pct == level)[0])
        z = math.log1p(level / 100.0) / (0.01 * math.sqrt(n))
        expected = norm.cdf(z) if level < 0 else norm.sf(z)
        se = math.sqrt(expected * (1 - expected) / vt.PATHS)
        assert iid.finish[row, -1] == pytest.approx(expected, abs=4 * se + 0.004), level


def test_option_surface_by_hand() -> None:
    s = vt.option_surface({9: 20.0, 30: 20.0, 93: 20.0}, AS_OF)
    col = next(i for i, d in enumerate(s.dates) if (d.date() - AS_OF).days == 30)
    w = 0.04 * 30 / 365
    row = int(np.flatnonzero(s.levels_pct == -5.0)[0])
    assert s.finish[row, col] == pytest.approx(norm.cdf(math.log(0.95) / math.sqrt(w)))
    n = col + 1
    shifted = abs(math.log(0.95)) + vt.BGK_BETA * math.sqrt(w / n)
    assert s.touch[row, col] == pytest.approx(2 * norm.sf(shifted / math.sqrt(w)))
    # The correction makes daily-close touches rarer than continuous ones (2 x finish).
    assert s.touch[row, col] < 2 * s.finish[row, col]
    assert "ignores skew" in s.note


def test_implied_total_variance_by_hand() -> None:
    implied = {9: 18.0, 30: 20.0, 93: 22.0}
    w9, w30 = 0.0324 * 9 / 365, 0.04 * 30 / 365
    out = vt.implied_total_variance(implied, np.array([3.0, 9.0, 19.5, 30.0]))
    assert out == pytest.approx([0.0324 * 3 / 365, w9, (w9 + w30) / 2, w30])


def test_model_surface_no_look_ahead_and_seed() -> None:
    days = pd.DatetimeIndex(trading_days(date(2010, 1, 4), date(2015, 6, 30)))
    rng = np.random.default_rng(4)
    returns = pd.Series(rng.normal(0, 0.01, len(days)), index=days)
    var = pd.Series(1e-4, index=days)
    windows = {9: (6, 0.04), 30: (21, 0.045), 93: (len(vt.sessions_ahead(AS_OF)), 0.05)}

    def run(r: pd.Series, seed: int = vt.SEED) -> vt.Surface:
        return vt.model_surface(r, var, windows, AS_OF, YEAR, np.random.default_rng(seed), 4000)

    base = run(returns)
    moved = returns.where(returns.index <= pd.Timestamp(AS_OF), returns * 3.0)
    np.testing.assert_array_equal(run(moved).touch, base.touch)
    np.testing.assert_array_equal(run(returns).touch, base.touch)  # same seed, same surface
    assert not np.array_equal(run(returns, seed=1).touch, base.touch)
    with pytest.raises(DataError, match="schedule covers"):
        vt.model_surface(returns, var, {9: (6, 0.04)}, AS_OF, YEAR, np.random.default_rng(1), 10)


def test_lookup() -> None:
    s = _option()
    on = s.dates[20].date()
    col = 20
    row_5, row_55 = (int(np.flatnonzero(s.levels_pct == x)[0]) for x in (-5.0, -5.5))
    touch, finish = vt.lookup(s, -5.25, on)
    assert touch == pytest.approx((s.touch[row_5, col] + s.touch[row_55, col]) / 2)
    assert finish == pytest.approx((s.finish[row_5, col] + s.finish[row_55, col]) / 2)
    assert vt.lookup(s, 0.0, on)[0] == 1.0
    assert math.isnan(vt.lookup(s, 0.0, on)[1])
    assert math.isnan(vt.lookup(s, 0.25, on)[1])  # between the close and the first level
    with pytest.raises(DataError, match="outside"):
        vt.lookup(s, -30.0, on)
    with pytest.raises(DataError, match="not a session"):
        vt.lookup(s, -5.0, date(2015, 3, 7))


def test_grid_and_level_text(iid: vt.Surface) -> None:
    option = _option()
    lines = vt.grid_lines(iid, option)
    text = "\n".join(lines)
    assert f"by {vt.last_session_within(iid, 93)}" in text
    assert len([ln for ln in lines if ln.lstrip().startswith(("+", "-"))]) == len(
        vt.GRID_LEVELS_PCT
    )
    assert "ignores skew" in text
    assert vt.CLOSING_NOTE in text
    assert vt.PRICE_NOTE in text
    on = vt.last_session_within(iid, 30)
    mt, mf = vt.lookup(iid, -5.0, on)
    (line,) = vt.level_lines(iid, option, -5.0, on)
    assert f"model touch {mt:.1%}, finish {mf:.1%}" in line
    # 2015-03-02 + 30 days = 1 April, a Wednesday session.
    assert on == date(2015, 4, 1)


def test_surface_from_paths_by_hand() -> None:
    """Four paths over two sessions; a close exactly at the level counts ("at or beyond")."""
    at = float(np.log1p(-0.05))  # bit-for-bit the grid level
    paths = np.array([[at, 0.0], [0.0, 0.0], [0.01, at - 0.01], [0.06, 0.06]])
    dates = vt.sessions_ahead(AS_OF)[:2]
    s = vt.surface_from_paths(paths, np.array([-5.0, 0.0, 5.0]), AS_OF, dates)
    # -5%: touched by path 1 on day 1, path 3 on day 2; finish on day 2: path 3 only.
    assert s.touch[0].tolist() == [0.25, 0.5]
    assert s.finish[0].tolist() == [0.25, 0.25]
    # +5% (log 0.0488): path 4 from day 1.
    assert s.touch[2].tolist() == [0.25, 0.25]
    assert s.touch[1].tolist() == [1.0, 1.0]
