"""Daily total-return proxies for the model portfolios' assets (spec/09c, §19.3; phase 3c-i
step 1, spec/decisions.md 2026-12-08).

Every day's return uses only data public by 18:00 New York time that day: the S&P 500's
dividend and the bill rate are the latest values first published by then (Shiller's dividend
comes about five months late, so the accrual runs on a stale but smooth rate), and the Treasury
return of a day exists only once that day's fitted curve is published. A day's return therefore
never changes when later data arrive (CLAUDE.md §2 rule 1).

Proxies: S&P 500 = Yahoo close plus Shiller's annual dividend accrued by calendar days;
Nasdaq Composite = price only (no free dividend history; understates its total return by its
dividend yield); 10-year Treasury = a par bond bought each curve date and repriced on the next
curve date's Gurkaynak-Sack-Wright zero curve (coupon income included); bill = the 3-month
Treasury bill rate (FRED TB3MS) accrued by calendar days.
"""

from datetime import date

import duckdb
import numpy as np
import pandas as pd

from second_derivative.errors import DataError
from second_derivative.indicators.custom import svensson_yield
from second_derivative.store.asof import asof

NY = "America/New_York"
DAYS_PER_YEAR = 365.25
SP500 = "yahoo:^GSPC:close"
SP500_LOW = "yahoo:^GSPC:low"
NASDAQ = "yahoo:^IXIC:close"
DIVIDEND = "shiller:dividend"
BILL = "fred:TB3MS"
GSW = "fed_gsw:feds200628"
GSW_PARAMS = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")
ASSETS = ("sp500", "nasdaq", "treasury_10y", "bill", "sp500_price")


def close_of(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return 18:00 New York time on each day (the as-of cutoff, CLAUDE.md §5)."""
    naive = pd.DatetimeIndex(days).normalize() + pd.Timedelta(hours=18)
    return naive.tz_localize(NY)


def known_on(observed: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """Return, for each day, the value of the latest period first published by 18:00 that day.

    `observed` is an `asof` frame (index `period_date`, columns `value`, `first_available_at`).
    NaN before anything was published. Values are those `asof` returned (revisions after a
    period's first publication are not tracked; the series used here are not revised).
    """
    if observed.empty:
        return pd.Series(np.nan, index=days, dtype="float64")
    frame = pd.DataFrame(
        {
            "known_from": pd.DatetimeIndex(observed["first_available_at"]).tz_convert(NY),
            "period": np.arange(len(observed)),
            "value": observed["value"].to_numpy(dtype="float64"),
        }
    ).sort_values("known_from", kind="stable")
    # A later period published before an earlier one keeps the later period's value.
    latest = frame["period"].cummax().to_numpy()
    frame["value"] = observed["value"].to_numpy(dtype="float64")[latest]
    target = pd.DataFrame({"cutoff": close_of(days)})
    merged = pd.merge_asof(target, frame[["known_from", "value"]], left_on="cutoff",
                           right_on="known_from", direction="backward")  # fmt: skip
    return pd.Series(merged["value"].to_numpy(), index=pd.DatetimeIndex(days), dtype="float64")


def _calendar_years(index: pd.DatetimeIndex) -> np.ndarray:
    days = np.diff(pd.DatetimeIndex(index).to_numpy().astype("datetime64[D]")).astype("float64")
    return np.concatenate([[np.nan], days / DAYS_PER_YEAR])


def price_total_return(close: pd.Series, dividend_known: pd.Series) -> pd.Series:
    """Return the daily total return (a fraction): the close-to-close price return plus the
    annual dividend known that day (index points) over the previous close, accrued over the
    calendar days since it. NaN on the first day and where no dividend is known yet."""
    years = _calendar_years(pd.DatetimeIndex(close.index))
    prev = close.shift(1)
    out: pd.Series = close / prev - 1.0 + dividend_known.reindex(close.index) / prev * years
    return out.rename("total_return")


def price_return(close: pd.Series) -> pd.Series:
    """Return the daily close-to-close price return (a fraction); NaN on the first day."""
    return (close / close.shift(1) - 1.0).rename("price_return")


def accrual_return(rate_pct_known: pd.Series) -> pd.Series:
    """Return the daily return (a fraction) of money earning the annual rate (percent) known at
    the previous day's close, compounded over the calendar days since it."""
    years = _calendar_years(pd.DatetimeIndex(rate_pct_known.index))
    rate = rate_pct_known.shift(1).to_numpy(dtype="float64") / 100.0
    with np.errstate(invalid="ignore"):
        out = np.power(1.0 + rate, years) - 1.0
    return pd.Series(out, index=rate_pct_known.index, dtype="float64", name="accrual_return")


def _discount(params: pd.DataFrame, maturity_years: float) -> np.ndarray:
    zero_pct = svensson_yield(params, maturity_years).to_numpy(dtype="float64")
    return np.exp(-zero_pct / 100.0 * maturity_years)


def par_coupon(params: pd.DataFrame, maturity_years: float = 10.0) -> pd.Series:
    """Return the annual coupon rate (a fraction, paid twice a year) of a par bond of
    `maturity_years` on each curve date: 2 (1 - P(T)) / sum of P at each half year."""
    n = round(maturity_years * 2)
    if n < 1 or abs(n / 2 - maturity_years) > 1e-9:
        raise DataError("maturity must be a positive multiple of half a year")
    annuity = sum(_discount(params, k / 2) for k in range(1, n + 1))
    c = 2.0 * (1.0 - _discount(params, maturity_years)) / annuity
    return pd.Series(c, index=params.index, dtype="float64", name="par_coupon")


def par_bond_returns(params: pd.DataFrame, maturity_years: float = 10.0) -> pd.Series:
    """Return the return (a fraction) on each curve date of a par bond bought at the previous
    curve date: its cash flows (coupon c/2 every half year, principal at `maturity_years`), now
    `dt` years nearer, priced on this date's zero curve, minus the price of 1 paid. NaN on the
    first date. Gaps between curve dates of half a year or more raise `DataError` (a coupon
    would fall inside the gap)."""
    params = params.sort_index()
    coupon = par_coupon(params, maturity_years).shift(1).to_numpy()
    gap_days = np.diff(pd.DatetimeIndex(params.index).to_numpy().astype("datetime64[D]"))
    gap_days = np.concatenate([[0], gap_days.astype("int64")])
    if (gap_days[1:] <= 0).any():
        raise DataError("curve dates must be strictly increasing")
    if (gap_days / DAYS_PER_YEAR >= 0.5).any():
        raise DataError("a gap of half a year or more between curve dates")
    out = np.full(len(params), np.nan)
    n = round(maturity_years * 2)
    for gap in np.unique(gap_days[1:]):
        rows = np.flatnonzero(gap_days == gap)
        today = params.iloc[rows]
        dt = gap / DAYS_PER_YEAR
        price = _discount(today, maturity_years - dt)
        for k in range(1, n + 1):
            price = price + coupon[rows] / 2.0 * _discount(today, k / 2 - dt)
        out[rows] = price - 1.0
    return pd.Series(out, index=params.index, dtype="float64", name="par_bond_return")


def returns_on_days(level_dates: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Return daily returns on `days` from returns dated on another calendar (the curve's): the
    compounded returns of every source date since the previous day, NaN on days after the last
    source date or before the second (nothing known)."""
    r = level_dates.dropna()
    if r.empty:
        return pd.Series(np.nan, index=days, dtype="float64")
    level = (1.0 + r).cumprod()
    start = pd.Series([1.0], index=[r.index[0] - pd.Timedelta(days=1)])
    level = pd.concat([start, level])
    on_days = level.reindex(level.index.union(days)).ffill().reindex(days)
    out: pd.Series = on_days / on_days.shift(1) - 1.0
    out[(days > r.index[-1]) | (days <= r.index[0] - pd.Timedelta(days=1))] = np.nan
    return out.astype("float64")


def bill_rate_pct(con: duckdb.DuckDBPyConnection, as_of: date) -> float:
    """Return the 3-month bill rate (percent a year) known at 18:00 on `as_of`."""
    day = pd.DatetimeIndex([pd.Timestamp(as_of)])
    rate = float(known_on(asof(con, BILL, as_of), day).iloc[0])
    if np.isnan(rate):
        raise DataError(f"no bill rate known on {as_of}")
    return rate


def asset_returns(con: duckdb.DuckDBPyConnection, as_of: date) -> pd.DataFrame:
    """Return the daily returns (fractions) of every available asset on the S&P 500's trading
    days up to `as_of`, from the data known on `as_of`. Columns `ASSETS`; NaN where an asset has
    no history yet or its day is not yet published (the Treasury curve comes about 10 days
    late)."""
    close = asof(con, SP500, as_of)["value"]
    if close.empty:
        raise DataError(f"no S&P 500 closes as of {as_of}")
    days = pd.DatetimeIndex(close.index)
    dividend = known_on(asof(con, DIVIDEND, as_of), days)
    bill = known_on(asof(con, BILL, as_of), days)
    nasdaq = asof(con, NASDAQ, as_of)["value"].reindex(days)
    params = pd.DataFrame({p: asof(con, f"{GSW}:{p}", as_of)["value"] for p in GSW_PARAMS})
    params = params.dropna(subset=["BETA0", "BETA1", "BETA2", "BETA3", "TAU1"])
    bond = returns_on_days(par_bond_returns(params), days)
    return pd.DataFrame(
        {
            "sp500": price_total_return(close, dividend),
            "nasdaq": price_return(nasdaq),
            "treasury_10y": bond,
            "bill": accrual_return(bill),
            # The market drawdown outlook (spec/07) is in index points, as the labels are (§5).
            "sp500_price": price_return(close),
        }
    )
