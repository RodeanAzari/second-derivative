"""Custom transforms added with wave 1, batch 4 (spec/08 §8.4): hand-computed fixtures, rows of
the Fed's published curve, known astronomical dates and reference implementations."""

import math
from functools import partial

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import DataError
from second_derivative.indicators.custom import (
    cp_factor,
    full_moon_window,
    near_term_forward_spread,
    night_hours,
    sad_fall,
    storm_recent,
    svensson_yield,
)

COLS = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]

# Rows of feds200628.csv with the Fed's own zero-coupon yields (SVENY01, 02, 05). 1961 is a
# Nelson-Siegel day (BETA3 = 0, TAU2 stored as missing); the others are Svensson days.
REAL = [
    ("1961-06-14", [3.91760612208239, -1.2779552459795, -1.94939709504669, 0.0,
                    0.339217585301823, np.nan], (2.9825, 3.3771, 3.6987)),
    ("1990-03-01", [8.56925013778089, -1.49820811902686, 0.619838781927864, 2.35345177205539,
                    0.773951939982968, 0.111956099519056], (8.169047852669, 8.339960048732,
                                                            8.48522676146)),
    ("2026-11-13", [2.44987582349815e-14, 4.12572501585, 4.92617241312704, 16.6249118257037,
                    1.83445465299628, 15.7018761009905], (4.6294, 4.829, 4.9276)),
]  # fmt: skip


def _params(rows: list[list[float]], dates: list[str] | pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLS, index=pd.DatetimeIndex(dates))


def test_svensson_yield_reproduces_the_feds_published_zero_yields() -> None:
    params = _params([r[1] for r in REAL], [r[0] for r in REAL])
    for k, n in enumerate((1, 2, 5)):
        got = svensson_yield(params, n).to_numpy()
        want = [r[2][k] for r in REAL]
        np.testing.assert_allclose(got, want, atol=1e-4)


def test_svensson_yield_by_hand_and_its_limits() -> None:
    # 5 - 1*(1-e^-1) + 2*((1-e^-1) - e^-1) = 4.8964; Svensson hump 1*((1-e^-.5)/.5 - e^-.5)
    p = _params([[5.0, -1.0, 2.0, 0.0, 1.0, np.nan], [5.0, -1.0, 2.0, 1.0, 1.0, 2.0]],
                ["2000-01-03", "2000-01-04"])  # fmt: skip
    g = 1 - math.exp(-1)
    hump = (1 - math.exp(-0.5)) / 0.5 - math.exp(-0.5)
    want = 5 - g + 2 * (g - math.exp(-1))
    np.testing.assert_allclose(svensson_yield(p, 1.0).to_numpy(), [want, want + hump])
    assert svensson_yield(p, 1e-6).iloc[0] == pytest.approx(4.0, abs=1e-5)  # beta0 + beta1
    assert svensson_yield(p, 1e5).iloc[0] == pytest.approx(5.0, abs=1e-3)  # beta0
    gap = p.copy()
    gap.loc[gap.index[1], "TAU2"] = np.nan  # a Svensson day needs TAU2
    assert np.isnan(svensson_yield(gap, 1.0).iloc[1])
    with pytest.raises(DataError):
        svensson_yield(p.drop(columns="TAU2"), 1.0)
    with pytest.raises(DataError):
        svensson_yield(p, 0.0)


def test_near_term_forward_spread_is_the_forward_bill_rate_minus_the_bill() -> None:
    flat = _params([[4.0, 0.0, 0.0, 0.0, 1.0, np.nan]], ["2000-01-03"])
    assert near_term_forward_spread(flat).iloc[0] == pytest.approx(0.0, abs=1e-12)
    p = _params([REAL[1][1]], [REAL[1][0]])
    y = {m: svensson_yield(p, m).iloc[0] for m in (0.25, 1.5, 1.75)}
    want = (1.75 * y[1.75] - 1.5 * y[1.5]) / 0.25 - y[0.25]
    assert near_term_forward_spread(p).iloc[0] == pytest.approx(want)
    # an upward-sloping curve prices rate rises: positive; a falling one: negative
    up = _params([[6.0, -2.0, 0.0, 0.0, 1.0, np.nan]], ["2000-01-03"])
    down = _params([[4.0, 2.0, 0.0, 0.0, 1.0, np.nan]], ["2000-01-03"])
    assert near_term_forward_spread(up).iloc[0] > 0
    assert near_term_forward_spread(down).iloc[0] < 0


def _random_curves(n_months: int, seed: int) -> pd.DataFrame:
    """Two curve dates a month (mid-month and month-end), parameters moving at random."""
    rng = np.random.default_rng(seed)
    ends = pd.date_range("1970-01-31", periods=n_months, freq="ME")
    dates = ends.append(ends - pd.Timedelta(days=14)).sort_values()
    k = len(dates)
    b0 = 6 + np.cumsum(rng.normal(0, 0.15, k))
    b1 = -1 + np.cumsum(rng.normal(0, 0.15, k))
    b2 = np.cumsum(rng.normal(0, 0.2, k))
    b3 = np.where(np.arange(k) < k // 3, 0.0, 1 + rng.normal(0, 0.3, k))
    t1 = 1.0 + rng.uniform(0, 1, k)
    t2 = np.where(b3 == 0.0, np.nan, 5 + rng.uniform(0, 3, k))
    return pd.DataFrame(np.column_stack([b0, b1, b2, b3, t1, t2]), columns=COLS, index=dates)


def _cp_reference(params: pd.DataFrame, min_months: int) -> pd.Series:
    """Refit from scratch on each date, on every month-end pair whose outcome month ended
    before the date's month; month-ends are each month's last complete curve."""
    ok = params.dropna(subset=COLS[:5])
    ok = ok[(ok["BETA3"] == 0) | ok["TAU2"].notna()]
    oi = pd.DatetimeIndex(ok.index)
    ends = ok.groupby([oi.year, oi.month]).tail(1)
    ei = pd.DatetimeIndex(ends.index)
    em = list(ei.year * 12 + ei.month)

    def design(c: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.column_stack([svensson_yield(c, n).to_numpy() / 100 for n in range(1, 6)])
        p = -y * np.arange(1, 6)
        f = [p[:, n - 2] - p[:, n - 1] for n in range(2, 6)]
        return y, p, np.column_stack([np.ones(len(c)), y[:, 0], *f])

    y, p, x = design(ends)
    _, _, xd = design(ok)
    out = {}
    for k, d in enumerate(ok.index):
        m = d.year * 12 + d.month
        rows = [(s, em.index(em[s] + 12)) for s in range(len(em))
                if em[s] + 12 < m and em[s] + 12 in em]  # fmt: skip
        if len(rows) < min_months:
            continue
        target = [np.mean([p[o, n - 2] - p[s, n - 1] - y[s, 0] for n in range(2, 6)])
                  for s, o in rows]  # fmt: skip
        gamma = np.linalg.lstsq(x[[s for s, _ in rows]], np.array(target), rcond=None)[0]
        out[d] = float(xd[k] @ gamma) * 100
    return pd.Series(out, dtype="float64")


def test_cp_factor_matches_a_refit_from_scratch_on_each_date() -> None:
    params = _random_curves(60, seed=4)
    got = cp_factor(params, min_months=24)
    want = _cp_reference(params, min_months=24)
    pd.testing.assert_series_equal(got, want, check_names=False, check_freq=False, rtol=1e-6)
    # 24 pairs need outcome months 13..36 (1-based); 36 is complete in month 37 (1973-01)
    assert (got.index[0].year - 1970) * 12 + got.index[0].month == 37


def test_cp_factor_skips_incomplete_curves_and_months_ending_on_one() -> None:
    params = _random_curves(60, seed=5)
    broken = params.copy()
    month_ends = broken.index[pd.DatetimeIndex(broken.index).is_month_end]
    end = month_ends[40]
    broken.loc[end, "TAU1"] = np.nan  # this month's last complete curve is mid-month
    svensson = month_ends[45]
    assert broken.loc[svensson, "BETA3"] != 0
    broken.loc[svensson, "TAU2"] = np.nan  # a Svensson day without TAU2 is incomplete too
    got = cp_factor(broken, min_months=24)
    assert end not in got.index
    assert svensson not in got.index
    pd.testing.assert_series_equal(got, _cp_reference(broken, 24), check_names=False,
                                   check_freq=False, rtol=1e-6)  # fmt: skip


def test_storm_recent_flags_the_storm_day_and_the_next_five() -> None:
    idx = pd.date_range("2000-01-01", periods=20, freq="D")
    ap = pd.Series(5.0, index=idx)
    ap.iloc[3] = 30.0  # exactly the threshold counts
    ap.iloc[12] = 29.9  # just below does not
    out = storm_recent(ap, threshold=30.0, days=6)
    assert out.iloc[:3].eq(0.0).all()
    assert out.iloc[3:9].eq(1.0).all()
    assert out.iloc[9:].eq(0.0).all()
    gap = ap.copy()
    gap.iloc[14:] = np.nan
    g = storm_recent(gap, 30.0, 6)
    assert g.iloc[18] == 0.0  # days 13-18: day 13 is known and quiet
    assert np.isnan(g.iloc[19])  # days 14-19: nothing known
    assert storm_recent(pd.Series(np.nan, index=idx), 30.0, 6).isna().all()
    with pytest.raises(DataError):
        storm_recent(ap, 30.0, 0)


def test_full_moon_window_on_lunar_eclipses_and_new_moons() -> None:
    eclipses = ["2000-01-21", "2015-09-28", "2019-01-21", "2022-11-08"]  # always full moons
    new_moons = ["2000-01-06", "2017-08-21", "2024-04-08"]  # the last two: solar eclipses
    s = pd.Series(0.0, index=pd.DatetimeIndex(eclipses + new_moons))
    assert full_moon_window(s, 1.0).tolist() == [1.0] * 4 + [0.0] * 3
    days = pd.Series(0.0, index=pd.date_range("1950-01-01", "1999-12-31", freq="D"))
    share = full_moon_window(days, 7.0).mean()
    assert share == pytest.approx(14 / 29.530588853, abs=0.005)  # a 14-day window


def test_night_hours_and_the_autumn_sad_leg() -> None:
    nights = night_hours(pd.DatetimeIndex(["2000-12-21", "2000-06-21", "2000-03-20"]), 40.7128)
    # KKL's constant 7.72 (not 24/pi) lengthens the day a little: New York's June night is
    # 8.91 hours (a 15h05m day), December's 14.83, and the equator's 24 - 7.72 pi / 2
    assert nights[0] == pytest.approx(14.83, abs=0.02)
    assert nights[1] == pytest.approx(8.91, abs=0.02)
    assert nights[2] == pytest.approx(11.9, abs=0.1)
    np.testing.assert_allclose(
        night_hours(pd.date_range("2000-01-01", periods=365), 0.0), 24 - 7.72 * math.pi / 2
    )
    idx = pd.DatetimeIndex(["2001-09-20", "2001-09-21", "2001-12-20", "2001-12-21", "2001-03-01"])
    out = sad_fall(pd.Series(0.0, index=idx), 40.7128)
    assert out.iloc[0] == 0.0
    assert out.iloc[1] == pytest.approx(night_hours(idx[1:2], 40.7128)[0] - 12)
    assert out.iloc[2] == pytest.approx(14.83 - 12, abs=0.02)
    assert out.iloc[3] == 0.0
    assert out.iloc[4] == 0.0  # winter, not autumn


@settings(max_examples=30, deadline=None)
@given(st.integers(30, 80), st.integers(0, 10_000), st.data())
def test_batch4_transforms_never_look_ahead(n_months: int, seed: int, data: st.DataObject) -> None:
    params = _random_curves(n_months, seed)
    k = data.draw(st.integers(1, len(params)))
    end = params.index[k - 1]
    full, cut = near_term_forward_spread(params), near_term_forward_spread(params.iloc[:k])
    pd.testing.assert_series_equal(full[full.index <= end], cut, check_freq=False)
    full, cut = cp_factor(params, min_months=12), cp_factor(params.iloc[:k], min_months=12)
    pd.testing.assert_series_equal(full[full.index <= end], cut, check_freq=False)
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=60, freq="D")
    ap = pd.Series(rng.gamma(1.0, 12.0, 60), index=idx)
    j = data.draw(st.integers(1, 60))
    f2 = partial(storm_recent, threshold=30.0, days=6)
    pd.testing.assert_series_equal(f2(ap).iloc[:j], f2(ap.iloc[:j]), check_freq=False)
