"""Named custom transforms (CLAUDE.md §6 `custom`). Each registers itself in `transforms.CUSTOM`.

Like every transform, each uses only observations dated on or before t (tested).
"""

import math
from functools import lru_cache

import numpy as np
import pandas as pd

from second_derivative.conventions.calendar import count_to
from second_derivative.errors import DataError
from second_derivative.indicators.transforms import (
    CUSTOM,
    Window,
    above_ma,
    align,
    change,
    lagged,
    pct_change,
    yoy,
)

DAYS_PER_YEAR = 365.25
TRADING_DAYS_PER_YEAR = 252


def uninversion(x: pd.Series, y: pd.Series, min_inverted_days: int, within_days: int) -> pd.Series:
    """Return 1.0 when the spread x - y is at or above zero after an inversion, else 0.0.

    "After an inversion": within the last `within_days` calendar days the spread was below zero
    on observations spanning at least `min_inverted_days` days in total (spec/08 §8.1
    `curve_10y3m`: un-inversion after at least 3 months inverted). Units: x and y in percent.
    """
    spread = (x - align(y, pd.DatetimeIndex(x.index))).dropna()
    dates = pd.DatetimeIndex(spread.index)
    inverted = spread.to_numpy() < 0
    # Days each observation stands for: the gap to the next one. It is counted only from that next
    # observation on (the shift below), so the last one's step is never used and is 0.
    gaps = (dates[1:] - dates[:-1]).total_seconds().to_numpy() / 86_400.0
    step = np.append(gaps, 0.0) if len(dates) else np.array([])
    inverted_days = pd.Series(np.where(inverted, step, 0.0), index=dates)
    # Days inverted among observations before t, within the look-back (t's own does not count).
    recent = inverted_days.shift(1).fillna(0.0).rolling(f"{within_days}D").sum()
    out = ((spread >= 0) & (recent >= min_inverted_days)).astype("float64")
    return out.reindex(x.index)


def annualised_3m_minus_yoy(x: pd.Series) -> pd.Series:
    """Return the 3-month change annualised minus the year-on-year change, both fractions.

    Positive when inflation is re-accelerating (spec/08 `cpi_reaccel`).
    """
    three = pct_change(x, Window(days=91))
    return (1.0 + three) ** 4 - 1.0 - yoy(x)


def annualised_3m_from_growth_minus_yoy(mom: pd.Series, yoy_pct: pd.Series) -> pd.Series:
    """Return the 3-month change annualised minus the year-on-year change, both fractions, from
    monthly growth rates in percent (OECD `CPALTT01..M657N` and `..M659N`).

    The international `cpi_reaccel` (`config/international.yaml`): the 3-month change compounds
    the last three monthly growth rates, which must be three consecutive months; otherwise NaN.
    """
    dates = pd.DatetimeIndex(mom.index)
    growth = 1.0 + mom.to_numpy(dtype="float64") / 100.0
    months = dates.year * 12 + dates.month
    out = np.full(len(growth), np.nan)
    for i in range(2, len(growth)):
        if months[i] - months[i - 2] == 2:
            out[i] = (growth[i] * growth[i - 1] * growth[i - 2]) ** 4 - 1.0
    year = align(yoy_pct, dates).to_numpy() / 100.0
    return pd.Series(out - year, index=dates)


def excess_cape_yield(cape: pd.Series, gs10: pd.Series, cpi: pd.Series) -> pd.Series:
    """Return Shiller's excess CAPE yield in percent: 100 / CAPE minus the real 10-year rate.

    Real rate = the 10-year yield (percent) minus annualised CPI inflation over the past 10 years,
    as in Shiller's data (spec/08 `excess_cape_yield`). Inputs are aligned to CAPE's dates.
    """
    dates = pd.DatetimeIndex(cape.index)
    inflation = (cpi / lagged(cpi, Window(days=3652))) ** 0.1 - 1.0
    real = align(gs10, dates) - 100.0 * align(inflation.dropna(), dates)
    return 100.0 / cape - real


def _positions_back(dates: pd.DatetimeIndex, months: int) -> np.ndarray:
    """Return, for each date, the position of the last date on or before it minus `months`
    calendar months (-1 when that is before the first date)."""
    return count_to(dates, -months) - 1


def _take(values: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Return values at positions, NaN where the position is -1."""
    out = np.full(len(pos), np.nan)
    ok = pos >= 0
    out[ok] = values[pos[ok]]
    return out


@lru_cache(maxsize=1024)
def _hp_last_weights(n: int, lam: float) -> np.ndarray:
    """Return the weights that turn n points into the last point of their Hodrick-Prescott
    trend: the last row of (I + lam D'D)^-1, which is symmetric."""
    d = np.zeros((n - 2, n))
    for i in range(n - 2):
        d[i, i : i + 3] = (1.0, -2.0, 1.0)
    last = np.zeros(n)
    last[-1] = 1.0
    return np.asarray(np.linalg.solve(np.eye(n) + lam * d.T @ d, last))


def vol_paradox(x: pd.Series, lam: float, years: int, min_years: int) -> pd.Series:
    """Return Danielsson, Valenzuela & Zer's (2018) "low volatility": how far annual volatility
    sat below its trend, averaged over the last `years` annual points (annualised fraction).

    At each date t: sigma(t) = standard deviation of the 12 monthly log returns ending at t,
    times sqrt(12) (prices taken at t, t - 1 month, ... t - 12 months). The annual series
    sigma(t), sigma(t - 12m), ... is detrended with a one-sided Hodrick-Prescott filter (the
    filter run on data up to each point, keeping its last value; lambda = `lam`, 5000 in the
    paper); low(t) = max(trend - sigma, 0). The value is the mean of low over t, t - 12m, ...
    (`years` points). NaN until `min_years` annual points exist for every one of them.
    Departures from the paper: a monthly-updated rolling year instead of July-June calendar
    years, nominal price returns, no winsorising.
    """
    dates = pd.DatetimeIndex(x.index)
    logp = np.log(x.to_numpy(dtype="float64"))
    grid = np.column_stack([_take(logp, _positions_back(dates, k)) for k in range(13)])
    rets = grid[:, :-1] - grid[:, 1:]
    full = ~np.isnan(rets).any(axis=1)
    sigma = np.full(len(dates), np.nan)
    sigma[full] = rets[full].std(axis=1, ddof=1) * math.sqrt(12.0)
    # The annual chain behind each date: positions of t, t - 12m, t - 24m, ...
    chains = [np.arange(len(dates))]
    while True:
        back = _positions_back(dates, 12 * len(chains))
        if (back < 0).all():
            break
        chains.append(back)
    chain = np.column_stack(chains)  # column j = position of t - 12j months, or -1
    past = np.where(chain >= 0, sigma[np.clip(chain, 0, None)], np.nan)  # newest first
    have = ~np.isnan(past)
    points = np.where(have.any(axis=1), have.shape[1] - np.argmax(have[:, ::-1], axis=1), 0)
    usable = (points >= min_years) & (have.sum(axis=1) == points)  # no gap since the oldest
    trend = np.full(len(dates), np.nan)
    for n in np.unique(points[usable]):
        rows = usable & (points == n)
        trend[rows] = past[rows, :n][:, ::-1] @ _hp_last_weights(int(n), lam)
    low = np.maximum(trend - sigma, 0.0)
    low[np.isnan(trend) | np.isnan(sigma)] = np.nan
    last = chain[:, :years] if chain.shape[1] >= years else None
    out = np.full(len(dates), np.nan)
    if last is not None:
        lows = np.where(last >= 0, low[np.clip(last, 0, None)], np.nan)
        ok = ~np.isnan(lows).any(axis=1)
        out[ok] = lows[ok].mean(axis=1)
    return pd.Series(out, index=x.index)


def variance_risk_premium(vix: pd.Series, prices: pd.Series, window_days: int) -> pd.Series:
    """Return Bollerslev, Tauchen & Zhou's (2009) variance risk premium in percent squared:
    VIX^2 / 12 (implied variance for the next month) minus realised variance, the sum of squared
    daily log returns (in percent) over the last `window_days` calendar days.

    On VIX's dates; realised variance from prices dated on or before each. NaN until prices
    cover a full window. The paper uses 5-minute returns; daily returns are the free stand-in.
    """
    dates = pd.DatetimeIndex(prices.index)
    values = prices.to_numpy(dtype="float64")
    r = pd.Series(100.0 * np.diff(np.log(values), prepend=np.nan), index=prices.index)
    rv = (r * r).rolling(f"{window_days}D").sum()
    if len(dates):
        rv = rv.where(dates - pd.Timedelta(days=window_days) >= dates[0])
    return vix * vix / 12.0 - align(rv.dropna(), pd.DatetimeIndex(vix.index))


EIG_BATCH = 256  # rows whose covariance matrices are held at once


def _absorption_ratios(
    values: np.ndarray, window: int, half_life: float, fraction: float, min_assets: int
) -> np.ndarray:
    """Return, per row, the share of the exponentially weighted return variance of the last
    `window` rows taken up by the top `fraction` of eigenvectors (at least one). Only columns
    with no missing value in the window take part; NaN where fewer than `min_assets` do.

    The weighted sums of x and xx' are carried from row to row (decay, add the new row, drop
    the one that leaves), so no window is summed twice; rounding errors decay with them."""
    k = values.shape[1]
    x = np.nan_to_num(values, nan=0.0)
    missing = np.cumsum(np.isnan(values), axis=0)
    decay = 0.5 ** (1.0 / half_life)
    leaving = decay**window
    total = float((decay ** np.arange(window)).sum())
    cross, first = np.zeros((k, k)), np.zeros(k)
    out = np.full(len(x), np.nan)
    for a in range(0, len(x), EIG_BATCH):
        rows = np.arange(a, min(a + EIG_BATCH, len(x)))
        crosses, firsts = np.empty((len(rows), k, k)), np.empty((len(rows), k))
        for j, i in enumerate(rows.tolist()):
            cross *= decay
            cross += x[i, :, None] * x[i]
            first = decay * first + x[i]
            if i >= window:
                old = x[i - window]
                cross -= leaving * (old[:, None] * old)
                first -= leaving * old
            crosses[j], firsts[j] = cross, first
        before = np.where((rows >= window)[:, None], missing[np.maximum(rows - window, 0)], 0)
        ok = missing[rows] == before
        ok[rows < window - 1] = False
        # Rows whose windows hold the same columns share one stacked eigenvalue call.
        for on in np.unique(ok, axis=0):
            n = int(on.sum())
            if n < max(min_assets, 1):
                continue
            m = (ok == on).all(axis=1)
            mean = firsts[m][:, on] / total
            cov = crosses[m][:, on][:, :, on] / total - mean[:, :, None] * mean[:, None, :]
            eig = np.linalg.eigvalsh(cov)
            variance = eig.sum(axis=1)
            top = eig[:, -max(1, round(fraction * n)) :].sum(axis=1)
            good = variance > 0.0
            out[rows[m][good]] = top[good] / variance[good]
    return out


def absorption_shift(
    panel: pd.DataFrame,
    window: int,
    half_life: float,
    fraction: float,
    min_assets: int,
    short: int,
    long: int,
) -> pd.Series:
    """Return Kritzman, Li, Page & Rigobon's (2011) standardised shift in the absorption ratio.

    Absorption ratio at t: share of the variance of the panel's returns explained by the top
    `fraction` of eigenvectors (1/5 in the paper), from an exponentially weighted covariance of
    the last `window` observations (half-life `half_life` observations); only the series with
    no missing value in that window take part, and at least `min_assets` must. The shift is
    (mean of the last `short` ratios - mean of the last `long`) / standard deviation of the last
    `long` (a z-score; 15 and 252 days in the paper). Unitless.
    """
    values = panel.to_numpy(dtype="float64")
    ratio = _absorption_ratios(values, window, half_life, fraction, min_assets)
    ar = pd.Series(ratio, index=panel.index)
    recent = ar.rolling(short, min_periods=short).mean()
    base = ar.rolling(long, min_periods=long)
    sd = base.std(ddof=1)
    return ((recent - base.mean()) / sd).where(sd > 0)


def _window_returns(log_wealth: np.ndarray, nans: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Return compounded returns from the close at each row's `pos` to the row's close.

    NaN where `pos` is -1 or where any return after the start, up to the row, is missing."""
    rows = np.arange(log_wealth.shape[0])
    start = np.clip(pos, 0, None)
    out = np.expm1(log_wealth[rows] - log_wealth[start])
    bad = (pos < 0)[:, None] | (nans[rows] - nans[start] > 0)
    return np.where(bad, np.nan, out)


def _industry_runups(
    panel: pd.DataFrame,
    mkt_rf: pd.Series,
    rf: pd.Series,
    firms: pd.DataFrame,
    short_years: int,
    long_years: int,
    long_min: float,
    min_firms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return, per date and industry: the run-up (smaller of the raw and net-of-market
    `short_years`-year returns), the acceleration (that return minus the return over its first
    year), whether the industry counts, and per date whether any industry has a full long window.
    """
    missing = sorted(set(panel.columns) - set(firms.columns))
    if missing:
        raise DataError(f"industry_runup: no firm counts for {missing}")
    dates = pd.DatetimeIndex(panel.index)
    market = mkt_rf + align(rf, pd.DatetimeIndex(mkt_rf.index))
    returns = panel.copy()
    returns["__market__"] = align(market, dates)
    rets = np.log1p(returns.to_numpy(dtype="float64") / 100.0)
    nans = np.cumsum(np.isnan(rets), axis=0)
    log_wealth = np.cumsum(np.nan_to_num(rets, nan=0.0), axis=0)
    start = _positions_back(dates, 12 * short_years)
    short_ret = _window_returns(log_wealth, nans, start)
    long_ret = _window_returns(log_wealth, nans, _positions_back(dates, 12 * long_years))
    raw = short_ret[:, :-1]
    net = raw - short_ret[:, -1:]
    runup = np.minimum(raw, net)
    # Growth over the window's first year; `raw` is NaN wherever the window has a gap or starts
    # before the data, so the acceleration is NaN there too.
    first_end = np.clip(_positions_back(dates, 12 * (short_years - 1)), 0, None)
    first_gross = np.exp(log_wealth[first_end] - log_wealth[np.clip(start, 0, None)])[:, :-1]
    accel = raw + 1.0 - first_gross
    count = np.column_stack([align(firms[c].dropna(), dates).to_numpy() for c in panel.columns])
    with np.errstate(invalid="ignore"):
        counts = (long_ret[:, :-1] >= long_min) & (count >= min_firms) & ~np.isnan(runup)
    has_data = ~np.isnan(long_ret[:, :-1]).all(axis=1)
    return runup, accel, counts, has_data


def industry_runup(
    panel: pd.DataFrame,
    mkt_rf: pd.Series,
    rf: pd.Series,
    firms: pd.DataFrame,
    short_years: int,
    long_years: int,
    long_min: float,
    min_firms: int,
) -> pd.Series:
    """Return Greenwood, Shleifer & You's (2019) largest industry price run-up, a fraction.

    For each industry (daily returns in percent, as the Ken French files give them): its
    `short_years`-year compounded return, raw and net of the market's (Mkt-RF + RF), both
    required to be high, so the industry's run-up is the smaller of the two. An industry counts
    only if its `long_years`-year raw return is at least `long_min` (the paper's filter against
    recoveries: 2 years, 5 years, 50%) and it holds at least `min_firms` firms (10 in the paper;
    `firms` has one column per industry, its latest count on or before each date). The value
    is the largest run-up among counting industries, floored at 0 (no qualifying run-up); the
    paper's run-up threshold is 1.0 (100%). NaN where no industry has a full long window. The
    paper's other characteristics (volatility, turnover, age, issuance) need stock-level data
    and are not included.
    """
    runup, _, counts, has_data = _industry_runups(
        panel, mkt_rf, rf, firms, short_years, long_years, long_min, min_firms
    )
    best = np.where(counts, runup, -np.inf).max(axis=1)
    out = np.where(has_data, np.maximum(best, 0.0), np.nan)
    return pd.Series(out, index=panel.index)


def industry_runup_accel(
    panel: pd.DataFrame,
    mkt_rf: pd.Series,
    rf: pd.Series,
    firms: pd.DataFrame,
    short_years: int,
    long_years: int,
    long_min: float,
    min_firms: int,
    runup_min: float,
) -> pd.Series:
    """Return Greenwood, Shleifer & You's (2019) acceleration of the industry run-ups under way,
    a fraction of starting wealth.

    Acceleration is the `short_years`-year raw return minus the raw return over that window's
    first year (the paper's R(t-24, t) - R(t-24, t-12)): how much of the rise came most recently.
    Only industries that count for `industry_runup` (same inputs and rules) and whose run-up is
    at least `runup_min` (the paper's 100%) are considered; the value is the largest of their
    accelerations, floored at 0, and 0 when no industry is in a run-up. NaN where no industry
    has a full long window. The paper measures it in the month a run-up is first identified;
    here it is read at every date while the run-up lasts.
    """
    runup, accel, counts, has_data = _industry_runups(
        panel, mkt_rf, rf, firms, short_years, long_years, long_min, min_firms
    )
    with np.errstate(invalid="ignore"):
        in_runup = counts & (runup >= runup_min)
    best = np.where(in_runup, accel, -np.inf).max(axis=1)
    out = np.where(has_data, np.maximum(best, 0.0), np.nan)
    return pd.Series(out, index=panel.index)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return np.asarray(0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0))), dtype="float64")


def touch_probability(
    drift: np.ndarray, vol: np.ndarray, depth: float, horizon_years: float
) -> np.ndarray:
    """Return the chance that a log price with annual drift `drift` and volatility `vol`
    (Brownian motion) falls `depth` (a fraction, e.g. 0.10) below its start at any time within
    `horizon_years` (reflection principle)."""
    if not 0.0 < depth < 1.0:
        raise DataError(f"depth must be between 0 and 1, got {depth}")
    b = math.log(1.0 - depth)
    s = vol * math.sqrt(horizon_years)
    m = drift * horizon_years
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        p = _norm_cdf((b - m) / s) + np.exp(2.0 * drift * b / vol**2) * _norm_cdf((b + m) / s)
    return np.asarray(np.clip(p, 0.0, 1.0), dtype="float64")


def vol_touch_prob(
    prices: pd.Series,
    vix: pd.Series,
    depth: float,
    horizon_years: float,
    ewma_lambda: float,
    min_periods: int,
    vix_max_age_days: int,
) -> pd.Series:
    """Return the volatility-only chance (0-1) that the index falls `depth` below today's close
    within `horizon_years`, if log prices were Brownian motion with today's volatility and the
    historical drift (research/final_pass_additions.md `vol_touch_prob`; the §10 baseline).

    Volatility: VIX / 100 when a VIX value dated within `vix_max_age_days` calendar days on or
    before t exists, else EWMA realised volatility (RiskMetrics, decay `ewma_lambda`, 252 trading
    days a year). Drift: the annualised mean log return since the first price (calendar years).
    NaN for the first `min_periods` prices.
    """
    dates = pd.DatetimeIndex(prices.index)
    logp = np.log(prices.to_numpy(dtype="float64"))
    r = np.diff(logp, prepend=np.nan)
    var = np.full(len(r), np.nan)
    level = np.nan
    for i in range(1, len(r)):
        sq = r[i] ** 2
        level = sq if np.isnan(level) else ewma_lambda * level + (1.0 - ewma_lambda) * sq
        var[i] = level
    ewma_vol = np.sqrt(var * TRADING_DAYS_PER_YEAR)
    vol = ewma_vol
    if len(vix):
        vdates = pd.DatetimeIndex(vix.index)
        pos = np.asarray(vdates.searchsorted(dates, side="right")) - 1
        seen = _take(vix.to_numpy(dtype="float64"), pos) / 100.0
        when = _take(vdates.to_numpy(dtype="datetime64[ns]").astype("int64"), pos)
        age_days = (dates.to_numpy(dtype="datetime64[ns]").astype("int64") - when) / 86_400e9
        fresh = ~np.isnan(seen) & (age_days <= vix_max_age_days)
        vol = np.where(fresh, seen, ewma_vol)
    if len(dates) == 0:
        return pd.Series(np.array([], dtype="float64"), index=prices.index)
    years = np.asarray((dates - dates[0]).days, dtype="float64") / DAYS_PER_YEAR
    drift = np.where(years > 0, (logp - logp[0]) / np.where(years > 0, years, 1.0), np.nan)
    p = touch_probability(drift, vol, depth, horizon_years)
    p[:min_periods] = np.nan
    p[np.isnan(vol) | np.isnan(drift)] = np.nan
    return pd.Series(p, index=prices.index)


def rolling_mean(x: pd.Series, periods: int) -> pd.Series:
    """Return the mean of the last `periods` observations (NaN until there are that many)."""
    return x.rolling(periods, min_periods=periods).mean()


def _par_bond_price(coupon: np.ndarray, yld: np.ndarray, maturity_years: float) -> np.ndarray:
    """Return the price (par = 1) of a semiannual bond paying `coupon` a year, at yield `yld`
    (both fractions), with `maturity_years` left."""
    n = 2.0 * maturity_years
    with np.errstate(divide="ignore", invalid="ignore"):
        disc = (1.0 + yld / 2.0) ** (-n)
        annuity = np.where(np.abs(yld) > 1e-12, (1.0 - disc) / (yld / 2.0), n)
    return np.asarray(coupon / 2.0 * annuity + disc, dtype="float64")


def stock_bond_gap(
    prices: pd.Series, yield_pct: pd.Series, periods: int, maturity_years: float
) -> pd.Series:
    """Return the stock index's return over the last `periods` observations minus a constant-
    maturity Treasury's (both fractions): the "safe-haven demand" part of `market_mood`.

    The Treasury return is that of a par bond bought `periods` observations ago at the yield
    then (`yield_pct`, percent, aligned to the prices' dates), repriced at today's yield with
    the same maturity, plus its coupon for the calendar days held. NaN where either input is
    missing.
    """
    dates = pd.DatetimeIndex(prices.index)
    y = align(yield_pct, dates).to_numpy(dtype="float64") / 100.0
    stock = pct_change(prices, Window(periods=periods)).to_numpy(dtype="float64")
    y0 = np.full(len(y), np.nan)
    held_days = np.full(len(y), np.nan)
    if len(y) > periods:
        y0[periods:] = y[:-periods]
        held_days[periods:] = np.asarray((dates[periods:] - dates[:-periods]).days, dtype=float)
    bond = _par_bond_price(y0, y, maturity_years) - 1.0 + y0 * held_days / DAYS_PER_YEAR
    return pd.Series(stock - bond, index=prices.index)


def _fresh_on(y: pd.Series, dates: pd.DatetimeIndex, max_age_days: int) -> np.ndarray:
    """Return y's last value dated on or before each date, NaN where that value is more than
    `max_age_days` calendar days old (a feed that stopped). NaN values of y are skipped."""
    y = y.dropna()
    if len(y) == 0:
        return np.full(len(dates), np.nan)
    ydates = pd.DatetimeIndex(y.index)
    pos = np.asarray(ydates.searchsorted(dates, side="right")) - 1
    seen = _take(y.to_numpy(dtype="float64"), pos)
    when = _take(ydates.to_numpy(dtype="datetime64[ns]").astype("int64"), pos)
    age_days = (dates.to_numpy(dtype="datetime64[ns]").astype("int64") - when) / 86_400e9
    return np.where(age_days <= max_age_days, seen, np.nan)


def trailing_midrank(x: np.ndarray, periods: int, min_periods: int) -> np.ndarray:
    """Return each value's mid-rank percentile (0-100) among the last `periods` values including
    itself: 100 x (number below + half the number equal) / number present. A flat series scores
    50. NaN where the value is missing or fewer than `min_periods` values are present."""
    if len(x) == 0:
        return np.array([], dtype="float64")
    padded = np.concatenate([np.full(periods - 1, np.nan), x])
    w = np.lib.stride_tricks.sliding_window_view(padded, periods)
    last = x[:, None]
    present = (~np.isnan(w)).sum(axis=1)
    below = (w < last).sum(axis=1)
    equal = (w == last).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = 100.0 * (below + 0.5 * equal) / present
    return np.asarray(np.where(~np.isnan(x) & (present >= min_periods), pct, np.nan))


def market_mood(
    prices: pd.Series,
    vix: pd.Series,
    yield10_pct: pd.Series,
    credit_spread_pct: pd.Series,
    put_call: pd.Series,
    momentum_periods: int,
    vix_ma_periods: int,
    credit_periods: int,
    haven_periods: int,
    put_call_periods: int,
    maturity_years: float,
    rank_periods: int,
    min_rank_periods: int,
    max_age_days: int,
    min_components: int,
) -> pd.Series:
    """Return Market mood (0 = extreme fear, 100 = extreme greed) on the prices' dates: the equal-
    weight mean of up to five parts, each a trailing mid-rank percentile over `rank_periods`
    price dates, oriented so 100 = greed (spec/decisions.md 2026-11-21):

    momentum (index vs its `momentum_periods` average, +), VIX vs its `vix_ma_periods` average
    (-), the credit spread's change over `credit_periods` observations (-), stocks minus
    Treasuries over `haven_periods` (+), the put/call ratio's `put_call_periods` mean (-).
    Each part is the same calculation as its own `mood_*` indicator.

    A part whose input is more than `max_age_days` calendar days old is left out that day; NaN
    where fewer than `min_components` parts are present.
    """
    dates = pd.DatetimeIndex(prices.index)
    haven = stock_bond_gap(prices, yield10_pct, haven_periods, maturity_years).to_numpy("float64")
    haven = np.where(np.isnan(_fresh_on(yield10_pct, dates, max_age_days)), np.nan, haven)
    parts = [
        above_ma(prices, momentum_periods).to_numpy(dtype="float64"),
        -_fresh_on(above_ma(vix, vix_ma_periods), dates, max_age_days),
        -_fresh_on(change(credit_spread_pct, Window(periods=credit_periods)), dates, max_age_days),
        haven,
        -_fresh_on(rolling_mean(put_call, put_call_periods), dates, max_age_days),
    ]
    ranks = np.vstack([trailing_midrank(p, rank_periods, min_rank_periods) for p in parts])
    count = (~np.isnan(ranks)).sum(axis=0)
    total = np.nansum(ranks, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total / count
    return pd.Series(np.where(count >= min_components, mean, np.nan), index=prices.index)


def january_return(prices: pd.Series) -> pd.Series:
    """Return, at each date, the most recent completed January's price return (a fraction):
    the last January close over the last close of the December before it, minus 1. Inside a
    January it is the previous year's; NaN until a whole January is known."""
    check = prices.dropna()
    idx = pd.DatetimeIndex(check.index)
    year_end = check.groupby(idx.year).last()
    jan = check[idx.month == 1]
    jan_end = jan.groupby(pd.DatetimeIndex(jan.index).year).last()
    ends = dict(
        zip(year_end.index.to_numpy(dtype="int64").tolist(), year_end.to_numpy(), strict=True)
    )
    jans = dict(
        zip(jan_end.index.to_numpy(dtype="int64").tolist(), jan_end.to_numpy(), strict=True)
    )
    ret = {y: float(v) / float(ends[y - 1]) - 1.0 for y, v in jans.items() if y - 1 in ends}
    out_idx = pd.DatetimeIndex(prices.index)
    # The January of year y is complete from February 1 of y.
    known_year = np.where(out_idx.month >= 2, out_idx.year, out_idx.year - 1)
    values = [ret.get(int(y), np.nan) for y in known_year]
    return pd.Series(values, index=prices.index, dtype="float64")


def month_window(x: pd.Series, first_month: int, last_month: int) -> pd.Series:
    """Return 1.0 on dates whose calendar month lies in [first_month, last_month] (inclusive,
    may wrap the year end), else 0.0; dated on x's dates. Uses only the date."""
    if not (1 <= first_month <= 12 and 1 <= last_month <= 12):
        raise DataError("months must lie in 1-12")
    m = pd.DatetimeIndex(x.index).month
    inside = (
        (m >= first_month) & (m <= last_month)
        if first_month <= last_month
        else ((m >= first_month) | (m <= last_month))
    )
    return pd.Series(inside.astype("float64"), index=x.index)


def quadratic_gap(x: pd.Series, min_periods: int) -> pd.Series:
    """Return log(x) minus its quadratic time trend fitted by OLS on the observations up to and
    including t (Cooper & Priestley's real-time output gap), in log points; NaN until
    `min_periods` observations and where x is not positive."""
    if min_periods < 3:
        raise DataError("min_periods must be at least 3")
    y = np.log(x.where(x > 0).to_numpy(dtype="float64"))
    days = (pd.DatetimeIndex(x.index) - pd.DatetimeIndex(x.index)[0]).days.to_numpy()
    t = days / DAYS_PER_YEAR
    ok = ~np.isnan(y)
    out = np.full(len(y), np.nan)
    # Expanding normal equations: sums of t^k (k = 0..4) and t^k * y (k = 0..2).
    p = [np.cumsum(np.where(ok, t**k, 0.0)) for k in range(5)]
    q = [np.cumsum(np.where(ok, t**k * np.nan_to_num(y), 0.0)) for k in range(3)]
    for i in range(len(y)):
        if not ok[i] or p[0][i] < min_periods:
            continue
        a = np.array([[p[j + k][i] for k in range(3)] for j in range(3)])
        b = np.array([q[j][i] for j in range(3)])
        try:
            beta = np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            continue
        out[i] = y[i] - (beta[0] + beta[1] * t[i] + beta[2] * t[i] ** 2)
    return pd.Series(out, index=x.index)


def _panel_log_wealth(panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return each column's cumulative log wealth (daily returns in percent, NaN counted as 0)
    and the running count of its missing returns."""
    rets = np.log1p(panel.to_numpy(dtype="float64") / 100.0)
    return np.cumsum(np.nan_to_num(rets, nan=0.0), axis=0), np.cumsum(np.isnan(rets), axis=0)


def return_dispersion(panel: pd.DataFrame, months: int, min_assets: int) -> pd.Series:
    """Return the cross-sectional standard deviation (ddof 1, a fraction) of the panel's
    compounded returns over the last `months` calendar months (Maio 2016, on industries).

    Daily returns in percent, as the Ken French files give them. A column takes part on a
    date only if none of its returns in the window is missing; NaN where fewer than
    `min_assets` do or the window starts before the data.
    """
    dates = pd.DatetimeIndex(panel.index)
    log_wealth, nans = _panel_log_wealth(panel)
    rets = _window_returns(log_wealth, nans, _positions_back(dates, months))
    count = (~np.isnan(rets)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.nanstd(np.where(count[:, None] >= 2, rets, 0.0), axis=1, ddof=1)
    return pd.Series(np.where(count >= max(min_assets, 2), sd, np.nan), index=panel.index)


def avg_correlation(panel: pd.DataFrame, window: int, min_assets: int) -> pd.Series:
    """Return the mean pairwise correlation (-1 to 1) of the panel's daily returns over the
    last `window` rows (Pollet & Wilson 2010, on industries, equal weight).

    A column takes part only if it has no missing return in the window and some variation;
    NaN where fewer than `min_assets` do. Uses sum(corr) = |Z 1|^2 / (w - 1) for the
    standardised returns Z, so the mean off the diagonal is (that - n) / (n (n - 1)).
    """
    values = panel.to_numpy(dtype="float64")
    out = np.full(len(values), np.nan)
    if len(values) < window:
        return pd.Series(out, index=panel.index)
    windows = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)
    for a in range(0, len(windows), 512):  # in blocks, to bound memory
        block = windows[a : a + 512]  # dates x columns x window
        dev = block - block.mean(axis=2, keepdims=True)
        sd = np.sqrt((dev**2).sum(axis=2) / (window - 1))
        ok = sd > 0  # False where a return is missing
        n = ok.sum(axis=1)
        z = np.where(ok[:, :, None], dev / np.where(ok, sd, 1.0)[:, :, None], 0.0)
        total = (z.sum(axis=1) ** 2).sum(axis=1) / (window - 1)
        enough = np.flatnonzero(n >= max(min_assets, 2))
        out[window - 1 + a + enough] = ((total - n) / np.maximum(n * (n - 1), 1))[enough]
    return pd.Series(out, index=panel.index)


def industry_drawdown_breadth(
    panel: pd.DataFrame, depth: float, months: int, min_assets: int
) -> pd.Series:
    """Return the share (0-1) of the panel's columns at least `depth` below their highest
    total-return wealth of the last `months` calendar months (the window includes t).

    Daily returns in percent. A column takes part only if it has no missing return in the
    window and the window starts on or after the data's first date; NaN where fewer than
    `min_assets` do.
    """
    dates = pd.DatetimeIndex(panel.index)
    log_wealth, nans = _panel_log_wealth(panel)
    start = _positions_back(dates, months)
    out = np.full(len(dates), np.nan)
    rows = np.flatnonzero(start >= 0)
    ok = nans[rows] == nans[start[rows]]
    count = ok.sum(axis=1)
    enough = (count >= min_assets) & (count > 0)
    rows, ok, count = rows[enough], ok[enough], count[enough]
    gap = log_wealth[rows] - _range_max(log_wealth, start[rows], rows + 1)
    deep = ok & (gap <= math.log1p(-depth) + 1e-12)
    out[rows] = deep.sum(axis=1) / count
    return pd.Series(out, index=panel.index)


def _range_max(values: np.ndarray, start: np.ndarray, stop: np.ndarray) -> np.ndarray:
    """Return values[start:stop].max(axis=0) for each pair (stop > start): two overlapping runs
    of 1, 2, 4, ... rows cover any range."""
    out = np.empty((len(start), values.shape[1]))
    level = np.floor(np.log2(stop - start)).astype("int64")
    best = values  # row i = the maximum of the 2^k rows from i
    for k in range(int(level.max()) + 1 if len(level) else 0):
        if k:
            half = 2 ** (k - 1)
            best = np.maximum(best[:-half], best[half:])
        m = level == k
        out[m] = np.maximum(best[start[m]], best[stop[m] - 2**k])
    return out


def _episodes(
    prices: pd.Series, depth: float, quiet_months: int
) -> tuple[pd.Series, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the closes without missing values and, per close: the running (all-time) high,
    its position, the lowest close since it, the position of the first close at least `depth`
    below it, and whether that decline is under way. A close at or above the running high ends
    a decline (a new high); so does a close more than `quiet_months` calendar months after the
    decline's lowest close so far, as in the event labels (`backtest/labels.py`)."""
    p = prices.dropna()
    closes = p.to_numpy(dtype="float64")
    n = len(closes)
    high, low = np.empty(n), np.empty(n)
    high_pos, low_pos, hit = np.empty(n, int), np.empty(n, int), np.full(n, -1)
    h, hp, lo, lp, ht = -np.inf, -1, np.inf, -1, -1
    for i, c in enumerate(closes):
        if c >= h:
            h, hp, lo, lp, ht = c, i, c, i, -1
        else:
            if c < lo:
                lo, lp = c, i
            if ht < 0 and c <= h * (1.0 - depth) + 1e-9:
                ht = i
        high[i], high_pos[i], low[i], low_pos[i], hit[i] = h, hp, lo, lp, ht
    dates = pd.DatetimeIndex(p.index)
    recent = dates <= dates[low_pos] + pd.DateOffset(months=quiet_months)
    return p, high, high_pos, low, hit, (hit >= 0) & np.asarray(recent)


def retrace_half(prices: pd.Series, depth: float, quiet_months: int) -> pd.Series:
    """Return the share (0-1) of the current decline's peak-to-low loss recovered: (close -
    lowest close since the running high) / (high - that low), while a decline of at least
    `depth` from the running (all-time) high is under way (`_episodes`); 1.0 when none is.
    Missing closes are skipped and stay NaN."""
    p, high, _, low, _, active = _episodes(prices, depth, quiet_months)
    c = p.to_numpy(dtype="float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = (c - low) / (high - low)
    return pd.Series(np.where(active, frac, 1.0), index=p.index).reindex(prices.index)


def drawdown_speed(prices: pd.Series, depth: float, quiet_months: int) -> pd.Series:
    """Return the trading days from the running (all-time) high to the first close at least
    `depth` below it, while that decline is under way (`_episodes`); 0 when none is. Missing
    closes are skipped and stay NaN."""
    p, _, high_pos, _, hit, active = _episodes(prices, depth, quiet_months)
    out = np.where(active, hit - high_pos, 0).astype("float64")
    return pd.Series(out, index=p.index).reindex(prices.index)


def coppock(prices: pd.Series, long_months: int, short_months: int, wma_months: int) -> pd.Series:
    """Return 1.0 where the Coppock curve is below zero and above its value a month earlier
    (turning up from below zero), else 0.0; NaN until it can be computed.

    Curve at t: the `wma_months`-point weighted average (weights wma_months..1, newest
    heaviest) over t, t - 1m, ... of the `long_months` plus `short_months` rates of change,
    each read at t - k months against t - (k + n) months (Coppock 1962: 14, 11, 10). Updated
    daily on a rolling month rather than on month-end closes only.
    """
    p = prices.dropna()
    dates = pd.DatetimeIndex(p.index)
    v = p.to_numpy(dtype="float64")
    span = wma_months + 1
    at = [_take(v, _positions_back(dates, k)) for k in range(span + long_months)]

    def curve(lag: int) -> np.ndarray:
        parts = [
            w * (at[k + lag] / at[k + lag + long_months] + at[k + lag] / at[k + lag + short_months]
                 - 2.0)
            for w, k in zip(range(wma_months, 0, -1), range(wma_months), strict=True)
        ]  # fmt: skip
        return np.sum(parts, axis=0) / (wma_months * (wma_months + 1) / 2)

    now, before = curve(0), curve(1)
    flag = ((now < 0) & (now > before)).astype("float64")
    out = pd.Series(np.where(np.isnan(now) | np.isnan(before), np.nan, flag), index=p.index)
    return out.reindex(prices.index)


def spliced_spread(bill: pd.Series, old: pd.Series, new: pd.Series) -> pd.Series:
    """Return a rate spliced from `old` (before `new`'s first date) and `new` (from it on),
    minus `bill`, on `bill`'s dates, in the inputs' units (percentage points). Each rate is
    taken on the same date only (monthly averages share first-of-month dates); NaN where the
    spliced rate has no value on that date."""
    dates = pd.DatetimeIndex(bill.index)
    fresh = new.dropna()
    rate = old.dropna()
    if len(fresh):
        rate = pd.concat([rate[pd.DatetimeIndex(rate.index) < fresh.index[0]], fresh])
    return rate.reindex(dates) - bill


def sos_indicator(x: pd.Series, ma_periods: int, low_periods: int) -> pd.Series:
    """Return the Richmond Fed SOS indicator in x's units: the `ma_periods`-observation moving
    average of x minus that average's lowest value over the last `low_periods` observations
    (including t). NaN until both windows are full."""
    ma = x.rolling(ma_periods, min_periods=ma_periods).mean()
    return ma - ma.rolling(low_periods, min_periods=low_periods).min()


def ratio_change(x: pd.Series, y: pd.Series, months: int) -> pd.Series:
    """Return the change over the last `months` calendar months of x / y (y aligned to x's
    dates: its last value on or before each), a fraction of y; NaN where either end is
    missing."""
    dates = pd.DatetimeIndex(x.index)
    other = align(y, dates).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(other != 0, x.to_numpy(dtype="float64") / other, np.nan)
    return pd.Series(r - _take(r, _positions_back(dates, months)), index=x.index)


def log_leverage_change(assets: pd.Series, liabilities: pd.Series, periods: int) -> pd.Series:
    """Return the change over `periods` observations in log leverage, leverage = assets /
    (assets - liabilities) (liabilities aligned to the assets' dates); NaN where equity is not
    positive."""
    equity = assets - align(liabilities, pd.DatetimeIndex(assets.index))
    lev = pd.Series(np.log((assets / equity).where(equity > 0)), index=assets.index)
    return lev - lev.shift(periods)


def sum_of_parts(
    price: pd.Series, dividend: pd.Series, earnings: pd.Series, cpi: pd.Series, years: int
) -> pd.Series:
    """Return Ferreira & Santa-Clara's (2011) sum-of-the-parts expected return, a fraction a
    year: the dividend yield (dividend / price) plus the average annual growth of real
    earnings over the last `years` years ((ln E/CPI now - ln E/CPI `years` ago) / `years`),
    with no change in multiples. Inputs aligned to the price's dates; NaN where earnings are
    not positive or the window starts before the data."""
    dates = pd.DatetimeIndex(price.index)
    real = (align(earnings, dates) / align(cpi, dates)).to_numpy()
    log_real = np.log(np.where(real > 0, real, np.nan))
    growth = (log_real - _take(log_real, _positions_back(dates, 12 * years))) / years
    dy = (align(dividend, dates) / price).to_numpy()
    return pd.Series(dy + growth, index=price.index)


def return_drawdown(x: pd.Series, months: int) -> pd.Series:
    """Return how far a total-return index built from x (daily returns in percent) is below
    its highest level of the last `months` calendar months (window includes both ends), a
    fraction (0 at the high, -0.3 = 30% below). NaN until the window is full or where a
    return in it is missing."""
    dates = pd.DatetimeIndex(x.index)
    rets = np.log1p(x.to_numpy(dtype="float64") / 100.0)
    nans = np.cumsum(np.isnan(rets))
    lw = np.cumsum(np.nan_to_num(rets, nan=0.0))
    start = _positions_back(dates, months)
    out = np.full(len(lw), np.nan)
    for i, s in enumerate(start):
        if s < 0 or nans[i] - nans[s] > 0:
            continue
        out[i] = math.expm1(lw[i] - lw[s : i + 1].max())
    return pd.Series(out, index=x.index)


TECH_SHORT = (1, 2, 3)
TECH_LONG = (9, 12)
TECH_MOMENTUM = (9, 12)


def technical_signals(close: pd.Series, volume: pd.Series) -> pd.DataFrame:
    """Return Neely, Rapach, Tu & Zhou's (2014) 14 technical signals (1.0 on, 0.0 off) on the
    closes' dates, on a rolling month: MA(s, l) = 1 when the mean of the closes at t, t - 1m,
    ... over s months is at least that over l months (s 1-3, l 9 and 12); MOM(m) = 1 when the
    close is at least its level m months ago (9, 12); VOL(s, l) the same moving-average rule
    on on-balance volume, built from each month's volume signed by that month's price change.
    NaN where a needed close or a day's volume is missing."""
    p = close.dropna()
    dates = pd.DatetimeIndex(p.index)
    v = p.to_numpy(dtype="float64")
    pos = [_positions_back(dates, k) for k in range(max(TECH_LONG) + 1)]
    at = np.column_stack([_take(v, q) for q in pos])  # column k: close k months back
    vol = align(volume, dates).to_numpy()
    cum = np.cumsum(np.nan_to_num(vol, nan=0.0))
    gaps = np.cumsum(np.isnan(vol))
    n_months = max(TECH_LONG)
    # Month k's volume: days after t - (k + 1)m up to t - km; signed by that month's change.
    flows = np.full((len(v), n_months), np.nan)
    for k in range(n_months):
        end, beg = pos[k], pos[k + 1]
        ok = (beg >= 0) & (end >= 0)
        e, b = np.clip(end, 0, None), np.clip(beg, 0, None)
        month_vol = np.where(ok & (gaps[e] - gaps[b] == 0), cum[e] - cum[b], np.nan)
        sign = np.where(at[:, k] >= at[:, k + 1], 1.0, -1.0)
        flows[:, k] = month_vol * sign
    # On-balance volume at t - jm, relative to its level at t - 12m.
    obv = np.cumsum(flows[:, ::-1], axis=1)[:, ::-1]

    def rule(series: np.ndarray, s: int, long: int) -> np.ndarray:
        short_ma, long_ma = series[:, :s].mean(axis=1), series[:, :long].mean(axis=1)
        bad = np.isnan(series[:, :long]).any(axis=1)
        return np.where(bad, np.nan, (short_ma >= long_ma).astype("float64"))

    cols: dict[str, np.ndarray] = {}
    for s in TECH_SHORT:
        for long in TECH_LONG:
            cols[f"ma_{s}_{long}"] = rule(at, s, long)
    for m in TECH_MOMENTUM:
        bad = np.isnan(at[:, 0]) | np.isnan(at[:, m])
        cols[f"mom_{m}"] = np.where(bad, np.nan, (at[:, 0] >= at[:, m]).astype("float64"))
    for s in TECH_SHORT:
        for long in TECH_LONG:
            cols[f"vol_{s}_{long}"] = rule(obv, s, long)
    return pd.DataFrame(cols, index=p.index).reindex(close.index)


def technical_pca(close: pd.Series, volume: pd.Series, min_periods: int) -> pd.Series:
    """Return the first principal component score of the 14 technical signals
    (`technical_signals`), from their covariance over every complete row up to and including
    t (expanding, so known in real time), signed so its loadings sum to more than zero: high =
    the signals are on (uptrend). NaN until `min_periods` complete rows."""
    sig = technical_signals(close, volume)
    x = sig.to_numpy(dtype="float64")
    ok = ~np.isnan(x).any(axis=1)
    xz = np.where(ok[:, None], x, 0.0)
    n = np.cumsum(ok)
    s1 = np.cumsum(xz, axis=0)
    s2 = np.cumsum(xz[:, :, None] * xz[:, None, :], axis=0)
    out = np.full(len(x), np.nan)
    rows = np.flatnonzero(ok & (n >= min_periods))
    if len(rows) == 0:
        return pd.Series(out, index=close.index)
    cnt = n[rows][:, None, None].astype("float64")
    mean = s1[rows] / cnt[:, :, 0]
    cov = s2[rows] / cnt - mean[:, :, None] * mean[:, None, :]
    _, vecs = np.linalg.eigh(cov)
    load = vecs[:, :, -1]  # largest eigenvalue last
    load = np.where(load.sum(axis=1, keepdims=True) < 0, -load, load)
    out[rows] = np.einsum("ij,ij->i", load, x[rows] - mean)
    return pd.Series(out, index=close.index)


def follow_through(
    close: pd.Series, volume: pd.Series, depth: float, quiet_months: int, min_day: int,
    gain: float,
) -> pd.Series:  # fmt: skip
    """Return 1.0 once a follow-through day (O'Neil) has come since the current decline's
    lowest close, else 0.0: while a decline of at least `depth` from the running high is under
    way (`_episodes`), a close at least `min_day` trading days after the lowest close so far,
    up at least `gain` (a fraction) on the previous close, on more volume than the previous
    day. A new low resets it; outside a decline it is 0. NaN where a day's volume is missing
    (the S&P 500's is unknown before 1950)."""
    p, *_, active = _episodes(close, depth, quiet_months)
    c = p.to_numpy(dtype="float64")
    vol = volume.reindex(p.index).to_numpy(dtype="float64")
    out = np.zeros(len(c))
    on, low_pos = False, -1
    for i in range(len(c)):
        if not active[i]:
            on, low_pos = False, -1
        elif low_pos < 0 or c[i] < c[low_pos]:  # a new lowest close (a decline starts on one)
            on, low_pos = False, i
        elif not on and i - low_pos >= min_day:
            on = bool(c[i] >= c[i - 1] * (1.0 + gain) and vol[i] > vol[i - 1])
        out[i] = float(on)
    out = np.where(np.isnan(vol), np.nan, out)
    return pd.Series(out, index=p.index).reindex(close.index)


# --- Wave 1, batch 4 ----------------------------------------------------------------------------

GSW_REQUIRED = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1")


def svensson_yield(params: pd.DataFrame, maturity_years: float) -> pd.Series:
    """Return the continuously compounded zero-coupon yield (percent) at `maturity_years` from
    Gurkaynak-Sack-Wright Svensson parameters (columns BETA0-3, TAU1-2; one row per date). On
    Nelson-Siegel days (BETA3 = 0) TAU2 is unused and may be missing. NaN where a needed
    parameter is missing."""
    missing = [c for c in (*GSW_REQUIRED, "TAU2") if c not in params.columns]
    if missing:
        raise DataError(f"svensson_yield: parameters missing: {missing}")
    m = float(maturity_years)
    if m <= 0:
        raise DataError("maturity must be positive")
    b0, b1, b2, b3 = (params[c].to_numpy(dtype="float64") for c in GSW_REQUIRED[:4])
    t1 = params["TAU1"].to_numpy(dtype="float64")
    t2 = params["TAU2"].to_numpy(dtype="float64")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        x1 = m / t1
        e1 = np.exp(-x1)
        g1 = (1.0 - e1) / x1
        x2 = m / t2
        e2 = np.exp(-x2)
        hump2 = np.where(b3 == 0.0, 0.0, b3 * ((1.0 - e2) / x2 - e2))
    y = b0 + b1 * g1 + b2 * (g1 - e1) + hump2
    return pd.Series(y, index=params.index, dtype="float64")


def near_term_forward_spread(params: pd.DataFrame) -> pd.Series:
    """Return Engstrom and Sharpe's near-term forward spread (percentage points): the
    forward rate on a 3-month bill 6 quarters ahead, (1.75 y(1.75) - 1.5 y(1.5)) / 0.25, minus
    the 3-month yield y(0.25), all from the day's GSW curve (continuously compounded)."""
    y025 = svensson_yield(params, 0.25)
    fwd = (1.75 * svensson_yield(params, 1.75) - 1.5 * svensson_yield(params, 1.5)) / 0.25
    return (fwd - y025).dropna()


def _cp_design(curves: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return log yields y(1..5), log prices p(1..5) (decimals) and the design [1, f1..f5]."""
    y = np.column_stack([svensson_yield(curves, n).to_numpy() / 100.0 for n in range(1, 6)])
    p = -y * np.arange(1, 6)
    f = np.column_stack([y[:, 0]] + [p[:, n - 2] - p[:, n - 1] for n in range(2, 6)])
    return y, p, np.column_stack([np.ones(len(curves)), f])


def cp_factor(params: pd.DataFrame, min_months: int) -> pd.Series:
    """Return the Cochrane-Piazzesi bond risk-premium factor on each curve date, in percent
    per year.

    Log yields y(1..5) from the GSW curve, forwards f1 = y(1) and f(n) = p(n-1) - p(n) with
    p(n) = -n y(n). The factor is the fitted value, at the day's forwards, of the average
    1-year excess return of the 2-5 year bonds regressed on [1, f1..f5] over month-end pairs
    (s, s+12 months). On a date in month m only pairs whose outcome month is before m are used
    (those month-ends are final), so later data never changes a value (expanding window;
    Cochrane-Piazzesi fit the full sample). Needs `min_months` pairs."""
    curve = params.dropna(subset=list(GSW_REQUIRED))
    curve = curve[(curve["BETA3"] == 0.0) | curve["TAU2"].notna()]
    idx = pd.DatetimeIndex(curve.index)
    month = (idx.year * 12 + idx.month).to_numpy()
    last = ~pd.Series(month).duplicated(keep="last").to_numpy()
    y, p, x_end = _cp_design(curve[last])
    end_month = month[last]
    pos_of = {int(m): i for i, m in enumerate(end_month)}
    _, _, x_day = _cp_design(curve)
    xtx = np.zeros((6, 6))
    xty = np.zeros(6)
    pairs = 0
    gamma_for: dict[int, np.ndarray] = {}
    for m in range(int(month[0]), int(month[-1]) + 1):
        # month m - 1 is complete on any date of month m: add its pair (outcome m - 1)
        i, s = pos_of.get(m - 1), pos_of.get(m - 13)
        if i is not None and s is not None:
            rx = p[i, :4] - p[s, 1:5] - y[s, 0]  # bonds of 2..5 years held one year
            xtx += np.outer(x_end[s], x_end[s])
            xty += x_end[s] * rx.mean()
            pairs += 1
        if pairs >= min_months:
            gamma_for[m] = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    out = np.full(len(curve), np.nan)
    for k, m in enumerate(month):
        gamma = gamma_for.get(int(m))
        if gamma is not None:
            out[k] = float(x_day[k] @ gamma) * 100.0
    return pd.Series(out, index=idx, dtype="float64").dropna()


def storm_recent(ap: pd.Series, threshold: float, days: int) -> pd.Series:
    """Return 1.0 on dates when the daily geomagnetic Ap index reached `threshold` on any
    day in the last `days` calendar days (the date included), else 0.0; NaN when no Ap is
    known in that window."""
    if days < 1:
        raise DataError("days must be at least 1")
    s = ap.astype("float64")
    peak = s.rolling(f"{days}D", min_periods=1).max()
    return (peak >= threshold).astype("float64").where(peak.notna())


SYNODIC_DAYS = 29.530588853
NEW_MOON_REF = pd.Timestamp("2000-01-06 18:14")  # UT, a known new moon (mean-phase reference)


def full_moon_window(x: pd.Series, half_width_days: float) -> pd.Series:
    """Return 1.0 on dates within `half_width_days` of a full moon, else 0.0, on x's dates
    (taken at 21:00 UT, about the New York close). Uses the mean synodic month, which can be
    off the true phase by up to about 14 hours. Uses only the date."""
    when = pd.DatetimeIndex(x.index).normalize() + pd.Timedelta(hours=21)
    elapsed = (when - NEW_MOON_REF) / pd.Timedelta(days=1)
    age = np.mod(np.asarray(elapsed, dtype="float64"), SYNODIC_DAYS)
    near = np.abs(age - SYNODIC_DAYS / 2.0) <= half_width_days
    return pd.Series(near.astype("float64"), index=x.index)


def night_hours(dates: pd.DatetimeIndex, latitude_deg: float) -> np.ndarray:
    """Return hours of night at `latitude_deg` on each date, by Kamstra, Kramer and Levi's
    formula: 24 - 7.72 arccos(-tan(latitude) tan(declination)), with the sun's declination
    0.4102 sin(2 pi (day of year - 80.25) / 365) radians."""
    lam = 0.4102 * np.sin(2.0 * np.pi / 365.0 * (dates.day_of_year.to_numpy() - 80.25))
    arg = -np.tan(np.radians(latitude_deg)) * np.tan(lam)
    return np.asarray(24.0 - 7.72 * np.arccos(np.clip(arg, -1.0, 1.0)), dtype="float64")


def sad_fall(x: pd.Series, latitude_deg: float) -> pd.Series:
    """Return hours of night minus 12 on dates from September 21 to December 20 (the autumn
    leg of Kamstra-Kramer-Levi's SAD variable, when nights lengthen), else 0.0; on x's dates.
    Uses only the date."""
    dates = pd.DatetimeIndex(x.index)
    md = dates.month * 100 + dates.day
    autumn = (md >= 921) & (md <= 1220)
    sad = np.where(autumn, night_hours(dates, latitude_deg) - 12.0, 0.0)
    return pd.Series(sad, index=x.index, dtype="float64")


# --- Wave 1, batch 5 ----------------------------------------------------------------------------


def ipo_first_day_avg(returns: pd.Series, counts: pd.Series, months: int) -> pd.Series:
    """Return the IPO-count-weighted average first-day return (percent) over the `months`
    months ending at each month (the month included): sum(return x count) / sum(count).
    Months without IPOs (or without a return) add nothing; NaN when no IPO in the window."""
    if months < 1:
        raise DataError("months must be at least 1")
    n = align(counts, pd.DatetimeIndex(returns.index)).where(returns.notna(), 0.0).fillna(0.0)
    total = (returns.fillna(0.0) * n).rolling(months, min_periods=1).sum()
    weight = n.rolling(months, min_periods=1).sum()
    out = (total / weight).where(weight > 0)
    return pd.Series(out.to_numpy(dtype="float64"), index=returns.index)


def spliced_vacancy_rate(
    dates: pd.DatetimeIndex,
    hwi: pd.Series,
    jolts: pd.Series,
    labour_force: pd.Series,
    splice: str,
) -> pd.Series:
    """Return vacancies per 100 people in the labour force on monthly `dates`: Barnichon's
    composite help-wanted rate before `splice`, then JOLTS job openings / civilian labour force
    x 100 (as Barnichon's own series does from 2001). Exact months only; NaN where missing."""
    cut = pd.Timestamp(splice)
    old = hwi.reindex(dates)
    new = 100.0 * jolts.reindex(dates) / labour_force.reindex(dates)
    return pd.Series(np.where(dates < cut, old, new), index=dates, dtype="float64")


def vu_off_peak(
    unemployment: pd.Series,
    hwi: pd.Series,
    jolts: pd.Series,
    labour_force: pd.Series,
    months: int,
    splice: str,
) -> pd.Series:
    """Return the vacancy-unemployment ratio relative to its highest value over the last
    `months` months (the month included), minus 1: 0 at a new high, -0.2 when 20% below it."""
    dates = pd.DatetimeIndex(unemployment.index)
    vu = spliced_vacancy_rate(dates, hwi, jolts, labour_force, splice) / unemployment
    peak = vu.rolling(months, min_periods=months).max()
    return (vu / peak - 1.0).dropna()


def uv_min_rule(
    unemployment: pd.Series,
    hwi: pd.Series,
    jolts: pd.Series,
    labour_force: pd.Series,
    splice: str,
) -> pd.Series:
    """Return Michaillat and Saez's recession indicator (percentage points): the smaller of
    the unemployment gap (3-month mean unemployment rate minus its lowest 3-month mean over
    the previous 12 months) and the vacancy gap (highest 3-month mean vacancy rate over the
    previous 12 months minus the current 3-month mean)."""
    dates = pd.DatetimeIndex(unemployment.index)
    v3 = spliced_vacancy_rate(dates, hwi, jolts, labour_force, splice).rolling(3).mean()
    u3 = unemployment.rolling(3).mean()
    u_gap = u3 - u3.shift(1).rolling(12, min_periods=12).min()
    v_gap = v3.shift(1).rolling(12, min_periods=12).max() - v3
    return pd.concat([u_gap, v_gap], axis=1).min(axis=1, skipna=False).dropna()


# --- Wave 1, batch 6 ----------------------------------------------------------------------------


def _share(flags: pd.DataFrame, known: pd.DataFrame, min_members: int) -> pd.Series:
    """Share of members flagged among those known on each date; NaN below `min_members`."""
    n = known.sum(axis=1)
    share = (flags & known).sum(axis=1) / n.where(n > 0)
    return share.where(n >= min_members).astype("float64")


def panel_share_falling(panel: pd.DataFrame, periods: int, min_members: int) -> pd.Series:
    """Return the share of members whose value is lower than `periods` rows earlier (e.g. the
    states whose coincident index fell over 3 months)."""
    change = panel - panel.shift(periods)
    return _share(change < 0, change.notna(), min_members).dropna()


def panel_sahm_share(panel: pd.DataFrame, trigger: float, min_members: int) -> pd.Series:
    """Return the share of members whose 3-month mean is at least `trigger` above its lowest
    3-month mean over the previous 12 rows (the Sahm rule, state by state)."""
    m3 = panel.rolling(3, min_periods=3).mean()
    gap = m3 - m3.shift(1).rolling(12, min_periods=12).min()
    return _share(gap >= trigger - 1e-12, gap.notna(), min_members).dropna()


def panel_share_above_ma(panel: pd.DataFrame, periods: int, min_members: int) -> pd.Series:
    """Return the share of members at or above their mean of the last `periods` rows (the row
    included), e.g. countries' share prices above their 10-month average."""
    ma = panel.rolling(periods, min_periods=periods).mean()
    return _share(panel >= ma, ma.notna() & panel.notna(), min_members).dropna()


def panel_share_rising_yoy(
    panel: pd.DataFrame, avg_periods: int, rise: float, min_members: int
) -> pd.Series:
    """Return the share of members whose `avg_periods`-row mean is more than `rise` (a
    fraction) above the same mean 364 days earlier (weekly data: the same week a year ago)."""
    avg = panel.rolling(avg_periods, min_periods=avg_periods).mean()
    dates = pd.DatetimeIndex(avg.index)
    before = avg.reindex(dates - pd.Timedelta(days=364))
    before.index = dates
    growth = avg / before - 1.0
    return _share(growth > rise, growth.notna(), min_members).dropna()


def relative_return(x: pd.Series, y: pd.Series, months: int) -> pd.Series:
    """Return x's return over `months` calendar months minus y's (y aligned to x's dates)."""
    dates = pd.DatetimeIndex(x.index)
    pos = _positions_back(dates, months)
    yy = align(y, dates).to_numpy()
    xx = x.to_numpy(dtype="float64")
    out = (xx / _take(xx, pos) - 1.0) - (yy / _take(yy, pos) - 1.0)
    return pd.Series(out, index=x.index).dropna()


def leadership_break(
    x: pd.Series, y: pd.Series, months: int, high_days: int, quantile: float, min_years: int
) -> pd.Series:
    """Return how far x's relative strength has fallen from its recent high after leading
    (spec/09b: "6m RS falls from top decile"), a fraction (zero or negative).

    rs = `relative_return(x, y, months)`. The sector led if, within the last `high_days`
    calendar days, rs reached its own expanding `quantile` (the top decile for 0.9) of all rs
    values to date. Then the value is rs minus its high over those days; otherwise 0. NaN
    until rs has `min_years` of history (the quantile needs it; days before that count as not
    leading).
    """
    rs = relative_return(x, y, months)
    if rs.empty:
        return rs
    dates = pd.DatetimeIndex(rs.index)
    known = dates >= dates[0] + pd.DateOffset(years=min_years)
    top_cut = rs.expanding().quantile(quantile).where(known)
    top = ((rs >= top_cut) & known).astype("float64")
    span = f"{high_days}D"
    led = top.rolling(span).max() > 0
    high = rs.rolling(span).max()
    out = np.where(led, rs - high, 0.0)
    return pd.Series(np.where(known, out, np.nan), index=rs.index)


def _runup_parts(x: pd.Series, y: pd.Series, years: int) -> tuple[np.ndarray, np.ndarray]:
    """Return x's raw return over `years` years and the market's (y aligned to x's dates)."""
    dates = pd.DatetimeIndex(x.index)
    pos = _positions_back(dates, 12 * years)
    xx = x.to_numpy(dtype="float64")
    yy = align(y, dates).to_numpy()
    return xx / _take(xx, pos) - 1.0, yy / _take(yy, pos) - 1.0


def sector_runup(x: pd.Series, y: pd.Series, years: int) -> pd.Series:
    """Return Greenwood, Shleifer & You's (2019) run-up for one sector, a fraction: the smaller
    of its `years`-year return, raw and net of the market's (both must be high, as in
    `industry_runup`). x and y are total-return indexes; NaN until x has `years` of history."""
    raw, market = _runup_parts(x, y, years)
    return pd.Series(np.minimum(raw, raw - market), index=x.index)


def sector_runup_accel(x: pd.Series, y: pd.Series, years: int, runup_min: float) -> pd.Series:
    """Return Greenwood, Shleifer & You's (2019) acceleration for one sector in a run-up, a
    fraction of starting wealth: its `years`-year raw return minus the raw return over that
    window's first year (as `industry_runup_accel`), floored at 0, while `sector_runup` is at
    least `runup_min`; 0 otherwise. NaN until x has `years` of history."""
    raw, market = _runup_parts(x, y, years)
    dates = pd.DatetimeIndex(x.index)
    xx = x.to_numpy(dtype="float64")
    start = _take(xx, _positions_back(dates, 12 * years))
    first_year = _take(xx, _positions_back(dates, 12 * (years - 1))) / start - 1.0
    runup = np.minimum(raw, raw - market)
    with np.errstate(invalid="ignore"):
        out = np.where(runup >= runup_min, np.maximum(raw - first_year, 0.0), 0.0)
    return pd.Series(np.where(np.isnan(runup), np.nan, out), index=x.index)


def bsadf_stats(z: np.ndarray, min_n: int, max_n: int) -> np.ndarray:
    """Return Phillips, Shi & Yu's (2015) backward sup ADF statistic at each point of z.

    At point t: the largest ADF t-statistic (lag 0, with an intercept: dz_j = a + b z_(j-1)
    + e_j, t-stat of b) over the windows ending at t that hold `min_n` to `max_n` changes.
    NaN until t has `max_n` changes behind it, so every value comes from the same set of
    windows (one null distribution)."""
    m = len(z)
    out = np.full(m, np.nan)
    if m <= max_n:
        return out
    lag, dz = z[:-1], np.diff(z)

    def prefix(v: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(v)])

    p_x, p_xx, p_d = prefix(lag), prefix(lag * lag), prefix(dz)
    p_xd, p_dd = prefix(lag * dz), prefix(dz * dz)
    ends = np.arange(max_n, m)[:, None]  # change j ends at point j; window = changes (t-n, t]
    n = np.arange(min_n, max_n + 1)[None, :].astype("float64")
    lo = ends - n.astype("int64")
    sx, sxx, sd = p_x[ends] - p_x[lo], p_xx[ends] - p_xx[lo], p_d[ends] - p_d[lo]
    sxd, sdd = p_xd[ends] - p_xd[lo], p_dd[ends] - p_dd[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        sxx_c = sxx - sx * sx / n
        b = (sxd - sx * sd / n) / sxx_c
        a = (sd - b * sx) / n
        rss = np.maximum(sdd - a * sd - b * sxd, 0.0)
        t_stat = b / np.sqrt(rss / (n - 2.0) / sxx_c)
    out[max_n:] = np.nanmax(np.where(np.isfinite(t_stat), t_stat, np.nan), axis=1)
    return out


def bsadf(x: pd.Series, y: pd.Series, min_months: int, max_months: int) -> pd.Series:
    """Return the explosive-price statistic (Phillips, Shi & Yu 2015, backward sup ADF) of x
    relative to y: `bsadf_stats` on the monthly log of x / y.

    The month's point is its last observation, so the current month counts from its latest
    day. Indexed by those dates. Relative to the market because a total-return index drifts
    upward, which pushes a right-tailed ADF with an intercept far above its no-drift critical
    values (spec/decisions.md 2026-12-01). NaN until `max_months` months of history.
    """
    ratio_xy = x.to_numpy(dtype="float64") / align(y, pd.DatetimeIndex(x.index)).to_numpy()
    rel = pd.Series(np.log(ratio_xy), index=x.index).dropna()
    if rel.empty:
        return rel
    months = pd.DatetimeIndex(rel.index).to_period("M")
    last = np.r_[months[1:] != months[:-1], True]
    monthly = rel[last]
    return pd.Series(
        bsadf_stats(monthly.to_numpy(dtype="float64"), min_months, max_months),
        index=monthly.index,
    )


def seasonal_gap(x: pd.Series, years: int) -> pd.Series:
    """Return x / (its average at the same time of year over the previous `years` years) - 1,
    a fraction. Each past value is x's last observation on or before t minus k years (k = 1 ..
    `years`), as the EIA compares crude stocks with their five-year average. NaN until all
    `years` past values exist."""
    dates = pd.DatetimeIndex(x.index)
    past = np.column_stack(
        [align(x, dates - pd.DateOffset(years=k)).to_numpy() for k in range(1, years + 1)]
    )
    base = past.mean(axis=1)
    out = x.to_numpy(dtype="float64") / base - 1.0
    return pd.Series(np.where(base > 0, out, np.nan), index=x.index)


def crack_321_change(
    gasoline: pd.Series, heating_oil: pd.Series, crude: pd.Series, days: int
) -> pd.Series:
    """Return the change over `days` calendar days of the 3-2-1 crack spread ($ a barrel):
    (2 x gasoline + 1 x heating oil) / 3, from $ a gallon to $ a barrel (x 42), minus crude.
    On the gasoline dates, with the other two prices taken on the same date only (spot prices
    of one trading day); NaN where one is missing."""
    dates = pd.DatetimeIndex(gasoline.index)
    ho = heating_oil.reindex(dates).to_numpy(dtype="float64")
    oil = crude.reindex(dates).to_numpy(dtype="float64")
    crack = pd.Series(
        (2.0 * gasoline.to_numpy(dtype="float64") + ho) / 3.0 * 42.0 - oil, index=dates
    ).dropna()
    return change(crack, Window(days=days))


def growth_turn(x: pd.Series, avg_months: int, change_months: int) -> pd.Series:
    """Return how much the year-on-year growth of x's `avg_months`-month moving average has
    changed over `change_months` months, in fraction points (negative = growth rolling over).
    For monthly data; the average needs `avg_months` consecutive observations."""
    avg = x.rolling(avg_months).mean()
    dates = pd.DatetimeIndex(avg.index)
    values = avg.to_numpy(dtype="float64")
    growth = values / _take(values, _positions_back(dates, 12)) - 1.0
    return pd.Series(growth - _take(growth, _positions_back(dates, change_months)), index=x.index)


def overnight_minus_intraday(
    close: pd.Series, open_: pd.Series, days: int, start: str
) -> pd.Series:
    """Return the sum over the last `days` trading days of the overnight log return
    (open over the previous close) minus the intraday one (close over open), from `start`
    (the first date whose opens are trusted)."""
    o = open_.reindex(close.index).to_numpy(dtype="float64")
    c = close.to_numpy(dtype="float64")
    prev = np.concatenate([[np.nan], c[:-1]])
    gap = pd.Series(np.log(o / prev) - np.log(c / o), index=close.index)
    gap = gap[pd.DatetimeIndex(gap.index) >= pd.Timestamp(start)]
    return gap.rolling(days, min_periods=days).sum().dropna()


def temperature_anomaly(x: pd.Series, years: int, days: int) -> pd.Series:
    """Return the daily temperature minus the mean for the same calendar month over the
    previous `years` years (earlier years only; at least half of them present), averaged
    over the last `days` days."""
    dates = pd.DatetimeIndex(x.index)
    monthly = x.groupby([dates.year, dates.month]).mean()
    table = monthly.unstack()  # rows: year, columns: month
    clim = table.shift(1).rolling(years, min_periods=max(1, years // 2)).mean()
    norm = clim.stack().reindex(list(zip(dates.year, dates.month, strict=True))).to_numpy()
    anomaly = pd.Series(x.to_numpy(dtype="float64") - norm, index=x.index)
    return anomaly.rolling(f"{days}D", min_periods=days).mean().dropna()


_RFF_CHUNK = 64  # months per batch in `rff_timing` (bounds memory: chunk x 13 x features floats)


def rff_timing(
    panel: pd.DataFrame,
    window: int,
    features: int,
    gamma: float,
    ridge: float,
    sets: int,
    seed: int,
    min_months: int,
) -> pd.Series:
    """Return the Kelly-Malamud-Zhou (2024) market-timing forecast: a ridge regression of next
    month's excess return on `features` random Fourier features of the predictors, refitted
    every month on the last `window` months, averaged over `sets` draws of feature weights
    (seeded, so reproducible). As in the paper: the excess return is divided by its standard
    deviation over the previous 12 months; each predictor by its expanding standard deviation
    (at least `min_months` months); each feature by its standard deviation in the training
    window; beta = (ridge I + S'S / T)^-1 S'R / T. `panel` holds `ret` and `rfree` (monthly,
    decimals) and the predictors; the month's own return is a predictor (the paper's lagged
    market return). The forecast for month t uses rows up to t only. Units: volatility-scaled
    return, higher = better ahead."""
    if window < 2 or features < 2 or features % 2 or gamma <= 0 or ridge <= 0 or sets < 1:
        raise DataError("rff_timing: window >= 2, even features >= 2, gamma, ridge > 0, sets >= 1")
    if not {"ret", "rfree"} <= set(panel.columns) or panel.shape[1] < 3:
        raise DataError("rff_timing: the panel needs ret, rfree and at least one predictor")
    excess = panel["ret"] - panel["rfree"]
    y = (excess / excess.shift(1).rolling(12, min_periods=12).std()).to_numpy("float64")
    preds = panel.drop(columns="rfree")
    scale = preds.expanding(min_periods=min_months).std()
    g = (preds / scale).to_numpy("float64")
    ok = ~np.isnan(g).any(axis=1)
    rows = [
        t
        for t in range(window, len(panel))
        if ok[t - window : t + 1].all() and not np.isnan(y[t - window + 1 : t + 1]).any()
    ]
    out = np.full(len(panel), np.nan)
    if not rows:
        return pd.Series(out, index=panel.index).dropna()
    rng = np.random.default_rng(seed)
    total = np.zeros(len(panel))
    gz = np.where(ok[:, None], g, 0.0)
    idx = np.asarray(rows)
    lags = np.arange(-window, 1)
    targets = y[idx[:, None] + lags[1:]]  # the return of the month after each training month
    eye = ridge * window * np.eye(window)
    for _ in range(sets):
        w = rng.standard_normal((features // 2, g.shape[1]))
        a = gamma * gz @ w.T
        feats = np.concatenate([np.sin(a), np.cos(a)], axis=1)
        c1 = np.vstack([np.zeros(features), np.cumsum(feats, axis=0)])
        c2 = np.vstack([np.zeros(features), np.cumsum(feats**2, axis=0)])
        for lo in range(0, len(idx), _RFF_CHUNK):
            t = idx[lo : lo + _RFF_CHUNK]
            s1 = c1[t] - c1[t - window]  # sums over months t-window..t-1
            var = (c2[t] - c2[t - window] - s1**2 / window) / (window - 1)
            sd = np.sqrt(np.clip(var, 0.0, None))
            inv = np.where(sd > 1e-12, 1.0 / np.where(sd > 1e-12, sd, 1.0), 0.0)
            x = feats[t[:, None] + lags] * inv[:, None, :]  # (months, window + 1, features)
            gram = x @ x.transpose(0, 2, 1)
            rhs = targets[lo : lo + len(t), :, None]
            beta = np.linalg.solve(eye + gram[:, :window, :window], rhs)
            total[t] += np.einsum("ni,ni->n", gram[:, window, :window], beta[:, :, 0])
    out[rows] = total[rows] / sets
    return pd.Series(out, index=panel.index).dropna()


CUSTOM.update(
    {
        "rff_timing": rff_timing,
        "panel_share_falling": panel_share_falling,
        "panel_sahm_share": panel_sahm_share,
        "panel_share_above_ma": panel_share_above_ma,
        "panel_share_rising_yoy": panel_share_rising_yoy,
        "relative_return": relative_return,
        "overnight_minus_intraday": overnight_minus_intraday,
        "temperature_anomaly": temperature_anomaly,
        "ipo_first_day_avg": ipo_first_day_avg,
        "vu_off_peak": vu_off_peak,
        "uv_min_rule": uv_min_rule,
        "near_term_forward_spread": near_term_forward_spread,
        "cp_factor": cp_factor,
        "storm_recent": storm_recent,
        "full_moon_window": full_moon_window,
        "sad_fall": sad_fall,
        "spliced_spread": spliced_spread,
        "sos_indicator": sos_indicator,
        "ratio_change": ratio_change,
        "log_leverage_change": log_leverage_change,
        "sum_of_parts": sum_of_parts,
        "return_drawdown": return_drawdown,
        "technical_pca": technical_pca,
        "follow_through": follow_through,
        "return_dispersion": return_dispersion,
        "avg_correlation": avg_correlation,
        "industry_drawdown_breadth": industry_drawdown_breadth,
        "retrace_half": retrace_half,
        "drawdown_speed": drawdown_speed,
        "coppock": coppock,
        "rolling_mean": rolling_mean,
        "stock_bond_gap": stock_bond_gap,
        "market_mood": market_mood,
        "uninversion": uninversion,
        "annualised_3m_minus_yoy": annualised_3m_minus_yoy,
        "annualised_3m_from_growth_minus_yoy": annualised_3m_from_growth_minus_yoy,
        "excess_cape_yield": excess_cape_yield,
        "vol_paradox": vol_paradox,
        "variance_risk_premium": variance_risk_premium,
        "absorption_shift": absorption_shift,
        "industry_runup": industry_runup,
        "industry_runup_accel": industry_runup_accel,
        "vol_touch_prob": vol_touch_prob,
        "january_return": january_return,
        "month_window": month_window,
        "quadratic_gap": quadratic_gap,
        "leadership_break": leadership_break,
        "sector_runup": sector_runup,
        "sector_runup_accel": sector_runup_accel,
        "bsadf": bsadf,
        "seasonal_gap": seasonal_gap,
        "crack_321_change": crack_321_change,
        "growth_turn": growth_turn,
    }
)
