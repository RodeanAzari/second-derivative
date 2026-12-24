"""Custom transforms: hand-computed fixtures and no look-ahead."""

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import DataError
from second_derivative.indicators import custom
from second_derivative.indicators.transforms import CUSTOM


def _trend_last(y: np.ndarray, lam: float) -> float:
    return float(custom._hp_last_weights(len(y), lam) @ y)


def monthly(values: Sequence[float], start: str = "2000-01-01") -> pd.Series:
    return pd.Series(
        values, index=pd.date_range(start, periods=len(values), freq="MS"), dtype=float
    )


def test_customs_are_registered() -> None:
    assert {"uninversion", "annualised_3m_minus_yoy", "excess_cape_yield"} <= set(CUSTOM)


def test_uninversion_needs_three_months_inverted_within_a_year() -> None:
    zero = monthly([0.0] * 24)
    # Inverted Mar-Jun (four months), positive from July.
    x = monthly([1, 1, -1, -1, -1, -1, 1, 1, -1, 1] + [1] * 14)
    out = custom.uninversion(x, zero, 91, 365)
    assert out.tolist()[:10] == [0, 0, 0, 0, 0, 0, 1, 1, 0, 1]
    # Inverted days in the trailing year, counted from the next observation: on 2001-05-01,
    # May and June 2000 (61) plus September (30) = 91, enough; on 2001-06-01 only 60 remain.
    assert out.loc["2001-05-01"] == 1.0
    assert out.loc["2001-06-01"] == 0.0
    # Two inverted months (about 60 days) are not enough.
    short = monthly([1, -1, -1, 1, 1])
    assert custom.uninversion(short, monthly([0.0] * 5), 91, 365).sum() == 0.0


def test_annualised_3m_minus_yoy() -> None:
    # Prices flat for a year, then up 1% a month: 3m annualised 12.6%, yoy over 365 days.
    x = monthly([100.0] * 13 + [101.0, 102.01, 103.0301])
    out = custom.annualised_3m_minus_yoy(x)
    last = out.iloc[-1]
    assert last == pytest.approx(1.030301**4 - 1 - (103.0301 / 100 - 1))
    assert out.iloc[12] == pytest.approx(0.0)  # flat: 0 - 0
    assert np.isnan(out.iloc[11])  # no year of history yet


def test_excess_cape_yield() -> None:
    n = 125
    cape = monthly([25.0] * n)
    gs10 = monthly([5.0] * n)
    cpi = monthly([100.0 * 1.02 ** (i / 12) for i in range(n)])  # 2% a year
    out = custom.excess_cape_yield(cape, gs10, cpi)
    assert out.iloc[:120].isna().all()  # needs ten years of CPI
    # 100 / 25 = 4%; real rate 5% - 2% = 3%; ECY 1%.
    assert out.iloc[-1] == pytest.approx(1.0, abs=1e-6)


CASES: dict[str, Callable[[pd.Series], pd.Series]] = {
    "uninversion": lambda x: custom.uninversion(x - 50.0, x.iloc[::2] * 0.0, 20, 120),
    "annualised": custom.annualised_3m_minus_yoy,
    "ecy": lambda x: custom.excess_cape_yield(x, x / 10.0, x.cumsum()),
}


@settings(max_examples=60, deadline=None)
@given(
    values=st.lists(st.floats(1.0, 100.0), min_size=5, max_size=80),
    gaps=st.lists(st.integers(1, 120), min_size=80, max_size=80),
    cut=st.integers(1, 79),
    name=st.sampled_from(sorted(CASES)),
)
def test_no_custom_looks_ahead(values: list[float], gaps: list[int], cut: int, name: str) -> None:
    dates = pd.Timestamp("1950-01-01") + pd.to_timedelta(np.cumsum(gaps[: len(values)]), "D")
    x = pd.Series(values, index=pd.DatetimeIndex(dates), dtype=float)
    cut = min(cut, len(x) - 1)
    np.testing.assert_allclose(
        CASES[name](x.iloc[: cut + 1]).to_numpy(dtype=float),
        CASES[name](x).iloc[: cut + 1].to_numpy(dtype=float),
        rtol=1e-9,
    )


# --- Research-paper transforms (spec/08 §8.1, final pass) ---------------------------------------


def test_new_customs_are_registered() -> None:
    assert {
        "vol_paradox",
        "variance_risk_premium",
        "absorption_shift",
        "industry_runup",
        "industry_runup_accel",
        "vol_touch_prob",
    } <= set(CUSTOM)


def test_hp_trend_hand_solution_and_properties() -> None:
    # n = 3, lambda = 1, y = (0, 0, 3): (I + D'D) tau = y gives tau_3 = 18/7 (solved by hand).
    assert _trend_last(np.array([0.0, 0.0, 3.0]), 1.0) == pytest.approx(18 / 7)
    # A straight line has no curvature, so the trend is the line itself, whatever lambda.
    line = np.arange(10.0) * 0.3 + 2.0
    assert _trend_last(line, 5000.0) == pytest.approx(line[-1])
    # The trend minimises sum (y - tau)^2 + lambda * sum (second difference of tau)^2.
    rng = np.random.default_rng(7)
    y = rng.normal(size=12)
    lam = 50.0
    n = len(y)
    d = np.diff(np.eye(n), 2, axis=0)
    tau = np.linalg.solve(np.eye(n) + lam * d.T @ d, y)
    assert tau[-1] == pytest.approx(_trend_last(y, lam))

    def objective(t: np.ndarray) -> float:
        return float(((y - t) ** 2).sum() + lam * ((d @ t) ** 2).sum())

    for _ in range(20):
        assert objective(tau + 1e-3 * rng.normal(size=n)) > objective(tau)


def alternating_prices(amplitudes: Sequence[float], start: str = "1950-01-01") -> pd.Series:
    """Month-start prices whose log returns alternate +a, -a; a changes each year."""
    rets = [a * (1 if m % 2 == 0 else -1) for a in amplitudes for m in range(12)]
    logp = np.concatenate([[0.0], np.cumsum(rets)])
    dates = pd.date_range(start, periods=len(logp), freq="MS")
    return pd.Series(np.exp(logp), index=dates)


def test_vol_paradox_constant_volatility_is_never_low() -> None:
    out = custom.vol_paradox(alternating_prices([0.04] * 20), 5000.0, 5, 10)
    assert out.notna().sum() > 0
    np.testing.assert_allclose(out.dropna(), 0.0, atol=1e-9)


def test_hp_trend_last_solves_the_filters_equations() -> None:
    y = np.random.default_rng(2).normal(size=30)
    d = np.diff(np.eye(30), 2, axis=0)
    trend = np.linalg.solve(np.eye(30) + 5000.0 * d.T @ d, y)
    assert _trend_last(y, 5000.0) == pytest.approx(trend[-1], rel=1e-9)
    assert _trend_last(y, 1.0) != pytest.approx(trend[-1], rel=1e-3)


def test_vol_paradox_hand_values() -> None:
    # 15 years at 4% monthly swings, then 6 calm years at 1%.
    amps = [0.04] * 15 + [0.01] * 6
    x = alternating_prices(amps)
    out = custom.vol_paradox(x, 5000.0, 5, 10)
    # Annual volatility of 12 alternating +a/-a returns: a * sqrt(12/11) * sqrt(12).
    t = x.index[-1]
    chain = [t - pd.DateOffset(months=12 * j) for j in range(21)][::-1]  # oldest first
    sigma = {d: amps[i] * math.sqrt(12 / 11) * math.sqrt(12) for i, d in enumerate(chain)}
    lows = []
    for j in range(5):
        end = len(chain) - j
        ys = np.array([sigma[d] for d in chain[:end]])
        trend = _trend_last(ys, 5000.0)
        lows.append(max(trend - ys[-1], 0.0))
    assert out.loc[t] == pytest.approx(np.mean(lows))
    assert out.loc[t] > 0.01  # calm years sit well below the slow trend
    # Before the calm years start, volatility equals its trend: no low volatility.
    assert out.loc[chain[14]] == pytest.approx(0.0, abs=1e-9)
    # First sigma at chain[0]; 10 annual points for a trend 9 years later; 4 more years for the
    # five averaged points: the first value is 13 years after chain[0].
    first = chain[0] + pd.DateOffset(years=13)
    assert out.loc[: first - pd.Timedelta(days=1)].isna().all()
    assert not np.isnan(out.loc[first])


def test_variance_risk_premium_hand_value() -> None:
    # Daily prices alternating up and down 1% in log terms: every squared return is 1 (%^2).
    dates = pd.date_range("2000-01-03", periods=60, freq="D")
    logp = np.where(np.arange(60) % 2 == 0, 0.0, 0.01)
    prices = pd.Series(100.0 * np.exp(logp), index=dates)
    vix = pd.Series(20.0, index=dates[::5])
    out = custom.variance_risk_premium(vix, prices, 30)
    # 30-day window (t - 30, t] holds 30 daily returns: RV = 30; VIX^2 / 12 = 33.33.
    assert out.loc[dates[50]] == pytest.approx(400 / 12 - 30)
    assert out.loc[: dates[29]].isna().all()  # window not yet full
    assert out.loc[dates[30]] == pytest.approx(400 / 12 - 30)


def test_absorption_matches_numpy_cov_on_every_window_with_gaps() -> None:
    """Every row against the window's own covariance, while series start late, have gaps and
    come back: the carried sums must hold only what is in the window."""
    rng = np.random.default_rng(1)
    x = rng.normal(0.5, 1.0, size=(400, 10)) * np.linspace(1, 3, 10)
    x[:90, 0] = np.nan  # starts late
    x[150, 1] = x[200:230, 2] = np.nan  # gaps
    x[300, 4:] = np.nan  # only 4 series left while this row is in the window
    x[100, 5] = 1e4  # a huge value must leave without a trace
    w = 0.5 ** (np.arange(39, -1, -1) / 10.0)
    got = custom._absorption_ratios(x, 40, 10.0, 0.2, 5)
    assert np.isnan(got[:39]).all()
    for i in range(39, 400):
        block = x[i - 39 : i + 1]
        block = block[:, ~np.isnan(block).any(axis=0)]
        n = block.shape[1]
        assert np.isnan(got[i]) == (n < 5)
        if n >= 5:
            eig = np.linalg.eigvalsh(np.cov(block.T, aweights=w, ddof=0))
            expected = eig[-max(1, round(0.2 * n)) :].sum() / eig.sum()
            assert got[i] == pytest.approx(expected, rel=1e-6)
    assert np.isnan(got).sum() == 39 + 40


def test_absorption_one_factor_vs_independent() -> None:
    rng = np.random.default_rng(3)
    n, k = 120, 10
    common = rng.normal(size=(n, 1))
    tight = pd.DataFrame(
        common + 0.01 * rng.normal(size=(n, k)), index=pd.bdate_range("1990", periods=n)
    )
    loose = pd.DataFrame(rng.normal(size=(n, k)), index=tight.index)
    equal = math.inf  # half-life: every day weighs the same
    assert custom._absorption_ratios(tight.to_numpy(), 60, equal, 0.2, 5)[-1] > 0.99
    assert custom._absorption_ratios(loose.to_numpy(), 60, equal, 0.2, 5)[-1] < 0.6


def test_absorption_shift_rises_when_markets_couple() -> None:
    rng = np.random.default_rng(5)
    n, k = 400, 10
    noise = rng.normal(size=(n, k))
    common = rng.normal(size=(n, 1))
    loading = np.where(np.arange(n)[:, None] >= 330, 3.0, 0.0)  # coupling starts at row 330
    panel = pd.DataFrame(noise + loading * common, index=pd.bdate_range("1990", periods=n))
    out = custom.absorption_shift(panel, 60, 30.0, 0.2, 5, 15, 100)
    assert out.iloc[: 60 + 100 - 2].isna().all()
    before = out.iloc[200:330].abs().max()
    after = out.iloc[330:360].max()
    # The shift spikes soon after the coupling, above anything seen in the noise before it,
    # then fades as the one-year baseline catches up (a change measure, not a level).
    assert after > 2.0
    assert after > 1.2 * before
    assert out.iloc[-1] < after
    # A series with a gap in the window is left out; too few series gives NaN.
    gappy = panel.copy()
    gappy.iloc[200, :7] = np.nan
    ratio_rows = custom.absorption_shift(gappy, 60, 30.0, 0.2, 5, 1, 2)
    assert np.isnan(ratio_rows.iloc[230])  # only 3 complete series around row 200


def test_absorption_shift_hand_value() -> None:
    # With short = 1 and long = 3 the shift is (ar_t - mean(ar_t-2..t)) / sd(ar_t-2..t).
    rng = np.random.default_rng(9)
    panel = pd.DataFrame(rng.normal(size=(30, 5)), index=pd.bdate_range("1990", periods=30))
    out = custom.absorption_shift(panel, 10, 5.0, 0.2, 5, 1, 3)
    w = 0.5 ** (np.arange(9, -1, -1) / 5.0)
    ar = []
    for i in (27, 28, 29):
        eig = np.linalg.eigvalsh(np.cov(panel.to_numpy()[i - 9 : i + 1].T, aweights=w, ddof=0))
        ar.append(eig[-1] / eig.sum())  # 1/5 of 5 series = 1 eigenvector
    assert out.iloc[-1] == pytest.approx((ar[-1] - np.mean(ar)) / np.std(ar, ddof=1))


def many(columns: Sequence[str] | pd.DataFrame) -> pd.DataFrame:
    """Monthly firm counts of 50 for each industry: always above the ten-firm rule."""
    names = list(columns.columns) if isinstance(columns, pd.DataFrame) else list(columns)
    months = pd.date_range("1950-01-01", "2030-01-01", freq="MS")
    return pd.DataFrame(50.0, index=months, columns=names)


def growth(total: float, days: int) -> np.ndarray:
    """Daily percent returns that compound to `total` (a fraction) over `days` days."""
    return np.full(days, 100.0 * ((1.0 + total) ** (1.0 / days) - 1.0))


def test_industry_runup_raw_net_and_long_filter() -> None:
    years5 = 5 * 365 + 2
    dates = pd.date_range("1960-01-01", periods=years5 + 1, freq="D")
    n = len(dates)
    two = 731  # 2 calendar years from 1963-01-01 hold 731 daily returns
    flat = np.zeros(n)
    # A: flat, then doubles in the last two years. B: same path, the market rises 50%.
    a = np.concatenate([np.zeros(n - two), growth(1.0, two)])
    # C: falls 60%, then doubles: a recovery, its 5-year return is -20%, so it does not count.
    c = np.concatenate([growth(-0.6, n - two), growth(1.0, two)])
    panel = pd.DataFrame({"A": a, "C": c}, index=dates)
    zero = pd.Series(flat, index=dates)
    out = custom.industry_runup(panel, zero, zero, many(panel), 2, 5, 0.5, 10)
    assert out.iloc[-1] == pytest.approx(1.0, rel=1e-6)
    # Market up 50% over the same two years: net = 1.0 - 0.5, so the run-up is 0.5.
    mkt = pd.Series(np.concatenate([np.zeros(n - two), growth(0.5, two)]), index=dates)
    out_net = custom.industry_runup(panel, mkt, zero, many(panel), 2, 5, 0.5, 10)
    assert out_net.iloc[-1] == pytest.approx(0.5, rel=1e-6)
    # Only C: it doubled too but is a recovery, so no qualifying run-up: floored at 0.
    only_c = custom.industry_runup(panel[["C"]], zero, zero, many(panel), 2, 5, 0.5, 10)
    assert only_c.iloc[-1] == 0.0
    # Before five years of data: NaN.
    assert out.iloc[: n - 3].isna().all()
    # RF counts toward the market: Mkt-RF = 0 with RF of 50% over two years is a 50% market.
    rf = mkt
    assert custom.industry_runup(panel, zero, rf, many(panel), 2, 5, 0.5, 10).iloc[
        -1
    ] == pytest.approx(0.5, rel=1e-6)


def test_industry_runup_skips_series_with_gaps() -> None:
    dates = pd.date_range("1960-01-01", periods=5 * 365 + 3, freq="D")
    n = len(dates)
    a = np.concatenate([np.zeros(n - 731), growth(1.0, 731)])
    gappy = a.copy()
    gappy[-10] = np.nan
    zero = pd.Series(np.zeros(n), index=dates)
    only_gappy = custom.industry_runup(
        pd.DataFrame({"G": gappy}, index=dates), zero, zero, many(["G"]), 2, 5, 0.5, 10
    )
    assert np.isnan(only_gappy.iloc[-1])
    late = np.full(n, np.nan)
    late[-800:] = 0.5  # starts trading less than 5 years before the end
    both = pd.DataFrame({"A": a, "L": late}, index=dates)
    assert custom.industry_runup(both, zero, zero, many(both), 2, 5, 0.5, 10).iloc[
        -1
    ] == pytest.approx(1.0, rel=1e-6)


def test_industry_runup_needs_ten_firms() -> None:
    # GSY count an industry only while it holds at least ten firms; counts are monthly.
    dates = pd.date_range("1960-01-01", periods=5 * 365 + 45, freq="D")  # ends mid-February
    n = len(dates)
    a = np.concatenate([np.zeros(n - 731), growth(1.0, 731)])
    panel = pd.DataFrame({"A": a}, index=dates)
    zero = pd.Series(np.zeros(n), index=dates)
    months = pd.date_range("1959-01-01", dates[-1], freq="MS")
    firms = pd.DataFrame({"A": np.where(months >= dates[-1].replace(day=1), 9.0, 10.0)}, months)
    out = custom.industry_runup(panel, zero, zero, firms, 2, 5, 0.5, 10)
    assert out.iloc[-1] == 0.0  # nine firms in the last month: no qualifying run-up
    month_before = dates[-1].replace(day=1) - pd.Timedelta(days=1)
    assert out.loc[month_before] > 0.9  # ten firms the month before
    with pytest.raises(DataError, match="firm counts"):
        custom.industry_runup(panel, zero, zero, firms.rename(columns={"A": "B"}), 2, 5, 0.5, 10)


def test_industry_runup_accel_hand_values_and_gate() -> None:
    # GSY (2019) acceleration = R(t-24, t) - R(t-24, t-12), among industries in a run-up.
    dates = pd.date_range("1960-01-01", periods=5 * 365 + 3, freq="D")  # ends 1965-01-01
    n = len(dates)
    zero = pd.Series(np.zeros(n), index=dates)
    # The last two years hold 731 daily returns: 365 in 1963-01-02..1964-01-01, 366 after.
    steady = np.concatenate([np.zeros(n - 731), growth(1.2, 731)])  # +120%, evenly
    late = np.concatenate([np.zeros(n - 366), growth(1.2, 366)])  # flat, then +120%
    small = np.concatenate([np.zeros(n - 366), growth(0.9, 366)])  # +90%: below the gate
    panel = pd.DataFrame({"S": steady, "L": late, "M": small}, index=dates)

    def accel(cols: list[str], runup_min: float = 1.0) -> float:
        p = panel[cols]
        out = custom.industry_runup_accel(p, zero, zero, many(p), 2, 5, 0.5, 10, runup_min)
        return float(out.iloc[-1])

    # Same 120% run-up; the steady one gained 2.2^(365/731) - 1 in its first year.
    steady_accel = 2.2 - 2.2 ** (365 / 731)
    assert accel(["S"]) == pytest.approx(steady_accel, rel=1e-6)
    assert accel(["L"]) == pytest.approx(1.2, rel=1e-6)
    assert accel(["S", "L"]) == pytest.approx(1.2, rel=1e-6)  # the largest
    # A 90% run-up is not a run-up at the paper's 100%, however abrupt: no run-up, value 0.
    assert accel(["M"]) == 0.0
    assert accel(["S", "M"]) == pytest.approx(steady_accel, rel=1e-6)
    assert accel(["M"], runup_min=0.8) == pytest.approx(0.9, rel=1e-6)
    # Net of the market: a 50% market rise cuts L's run-up to 0.7, so it no longer counts.
    mkt = pd.Series(np.concatenate([np.zeros(n - 731), growth(0.5, 731)]), index=dates)
    p = panel[["L"]]
    out = custom.industry_runup_accel(p, mkt, zero, many(p), 2, 5, 0.5, 10, 1.0)
    assert out.iloc[-1] == 0.0
    # A 10% market rise leaves the net run-up at 1.1; the acceleration stays on raw returns.
    mkt10 = pd.Series(np.concatenate([np.zeros(n - 731), growth(0.1, 731)]), index=dates)
    out10 = custom.industry_runup_accel(p, mkt10, zero, many(p), 2, 5, 0.5, 10, 1.0)
    assert out10.iloc[-1] == pytest.approx(1.2, rel=1e-6)
    # The same counting rules as industry_runup: nine firms, or a recovery, do not count.
    nine = many(p) * 0.0 + 9.0
    assert custom.industry_runup_accel(p, zero, zero, nine, 2, 5, 0.5, 10, 1.0).iloc[-1] == 0.0
    recovery = np.concatenate([growth(-0.6, n - 366), growth(1.2, 366)])  # 5y: -12%
    r = pd.DataFrame({"R": recovery}, index=dates)
    assert custom.industry_runup_accel(r, zero, zero, many(r), 2, 5, 0.5, 10, 1.0).iloc[-1] == 0.0
    # Before five years of data: NaN; a gap inside the window: that industry drops out.
    assert out.iloc[: n - 3].isna().all()
    gappy = late.copy()
    gappy[-10] = np.nan
    g = pd.DataFrame({"G": gappy}, index=dates)
    gapped = custom.industry_runup_accel(g, zero, zero, many(g), 2, 5, 0.5, 10, 1.0)
    assert np.isnan(gapped.iloc[-1])


def test_touch_probability_closed_forms_and_monte_carlo() -> None:
    def phi(z: float) -> float:
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))

    b = math.log(0.9)
    # Zero drift: reflection principle, P = 2 * P(end below the level).
    p0 = custom.touch_probability(np.array([0.0]), np.array([0.2]), 0.10, 1.0)[0]
    assert p0 == pytest.approx(2 * phi(b / 0.2))
    # With drift, checked against a seeded simulation of the path's minimum.
    rng = np.random.default_rng(11)
    mu, sig, steps, paths = 0.06, 0.2, 2000, 20000
    dt = 1.0 / steps
    incs = mu * dt + sig * math.sqrt(dt) * rng.standard_normal((paths, steps))
    sim = (np.cumsum(incs, axis=1).min(axis=1) <= b).mean()
    p = custom.touch_probability(np.array([mu]), np.array([sig]), 0.10, 1.0)[0]
    # Discrete monitoring misses some touches: the simulation sits a little below the formula.
    assert sim <= p + 0.01
    assert p - sim < 0.03
    # Touching is at least as likely as ending below the level.
    assert p >= phi((b - mu) / sig)
    with pytest.raises(DataError):
        custom.touch_probability(np.array([0.0]), np.array([0.2]), 1.0, 1.0)


@settings(max_examples=100, deadline=None)
@given(
    mu=st.floats(-0.3, 0.3),
    sig=st.floats(0.05, 0.8),
    depth=st.floats(0.02, 0.6),
    horizon=st.floats(0.05, 3.0),
)
def test_touch_probability_monotone(mu: float, sig: float, depth: float, horizon: float) -> None:
    def p(m: float = mu, s: float = sig, d: float = depth, h: float = horizon) -> float:
        return float(custom.touch_probability(np.array([m]), np.array([s]), d, h)[0])

    base = p()
    assert 0.0 <= base <= 1.0
    assert p(d=min(depth * 1.2, 0.95)) <= base + 1e-12  # a deeper level is harder to touch
    assert p(h=horizon * 1.2) >= base - 1e-12  # more time, more chance
    assert p(m=mu + 0.05) <= base + 1e-12  # higher drift, less chance


def test_vol_touch_prob_uses_vix_when_fresh_else_ewma() -> None:
    dates = pd.bdate_range("1985-01-01", periods=400)
    rng = np.random.default_rng(2)
    prices = pd.Series(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(400))), index=dates)
    vix = pd.Series(30.0, index=dates[300:350])
    out = custom.vol_touch_prob(prices, vix, 0.10, 1.0, 0.94, 252, 5)
    assert out.iloc[:252].isna().all()
    years = (dates - dates[0]).days.to_numpy() / 365.25
    drift = math.log(prices.iloc[320] / prices.iloc[0]) / years[320]
    expected = custom.touch_probability(np.array([drift]), np.array([0.30]), 0.10, 1.0)[0]
    assert out.iloc[320] == pytest.approx(expected)
    # Ten business days after the last VIX value it is stale: EWMA volatility takes over.
    r = np.diff(np.log(prices.to_numpy()))
    level = r[0] ** 2
    for x in r[1:360]:
        level = 0.94 * level + 0.06 * x**2
    drift_360 = math.log(prices.iloc[360] / prices.iloc[0]) / years[360]
    ewma = custom.touch_probability(
        np.array([drift_360]), np.array([math.sqrt(level * 252)]), 0.10, 1.0
    )[0]
    assert out.iloc[360] == pytest.approx(ewma)
    # Before VIX starts: EWMA too.
    assert out.iloc[260] != pytest.approx(
        custom.touch_probability(np.array([0.0]), np.array([0.30]), 0.10, 1.0)[0]
    )


SERIES_CASES: dict[str, Callable[[pd.Series], pd.Series]] = {
    "vol_paradox": lambda x: custom.vol_paradox(x, 100.0, 2, 3),
    "vrp": lambda x: custom.variance_risk_premium(x.iloc[::3] / 5.0, x, 30),
    "vol_touch_prob": lambda x: custom.vol_touch_prob(x, x.iloc[::4] / 5.0, 0.1, 1.0, 0.94, 3, 5),
}


@settings(max_examples=40, deadline=None)
@given(
    values=st.lists(st.floats(1.0, 100.0), min_size=5, max_size=80),
    gaps=st.lists(st.integers(1, 120), min_size=80, max_size=80),
    cut=st.integers(1, 79),
    name=st.sampled_from(sorted(SERIES_CASES)),
)
def test_no_paper_custom_looks_ahead(
    values: list[float], gaps: list[int], cut: int, name: str
) -> None:
    dates = pd.Timestamp("1950-01-01") + pd.to_timedelta(np.cumsum(gaps[: len(values)]), "D")
    x = pd.Series(values, index=pd.DatetimeIndex(dates), dtype=float)
    cut = min(cut, len(x) - 1)
    # Compared by date: vrp reports on VIX's dates, not the prices'.
    short = SERIES_CASES[name](x.iloc[: cut + 1])
    full = SERIES_CASES[name](x).loc[: x.index[cut]]
    pd.testing.assert_index_equal(short.index, full.index)
    np.testing.assert_allclose(short.to_numpy(dtype=float), full.to_numpy(dtype=float), rtol=1e-9)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), cut=st.integers(5, 199), holes=st.integers(0, 30))
def test_no_panel_custom_looks_ahead(seed: int, cut: int, holes: int) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("1950-01-01") + pd.to_timedelta(np.cumsum(rng.integers(1, 40, 200)), "D")
    panel = pd.DataFrame(rng.normal(0.5, 3.0, size=(200, 6)), index=pd.DatetimeIndex(dates))
    for _ in range(holes):
        panel.iloc[int(rng.integers(0, 200)), int(rng.integers(0, 6))] = np.nan
    mkt = panel.mean(axis=1)
    rf = mkt * 0.0 + 0.01
    months = pd.date_range("1949-12-01", dates[-1], freq="MS")
    firms = pd.DataFrame(rng.integers(5, 15, size=(len(months), 6)).astype(float), months)

    def cases(p: pd.DataFrame) -> list[pd.Series]:
        m, r = mkt.loc[: p.index[-1]], rf.loc[: p.index[-1]]
        return [
            custom.absorption_shift(p, 20, 10.0, 0.2, 3, 3, 10),
            custom.industry_runup(p, m, r, firms, 2, 5, 0.5, 10),
            custom.industry_runup_accel(p, m, r, firms, 2, 5, 0.5, 10, 0.2),
        ]

    for short, full in zip(cases(panel.iloc[: cut + 1]), cases(panel), strict=True):
        np.testing.assert_allclose(
            short.to_numpy(dtype=float), full.iloc[: cut + 1].to_numpy(dtype=float), rtol=1e-9
        )
