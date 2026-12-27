"""Sector total-return history from the Ken French 49 industries (spec/09b, phase 3b step 1).

A sector is the value-weighted mix of its industries. Weights come from the French monthly file:
number of firms x average firm size, which is each industry's market cap at the end of the
previous month, so month m's weights were known before month m began. Within a month the mix is
held (buy and hold), so a daily return is what the value-weighted sector really earned that day.
An industry joins its sector from the first month it has `min_firms` or more firms and stays in
through later dips below that count (spec/decisions.md 2026-12-01).

All returns are total returns (French industry returns include dividends); never mix them with
price-return series inside one calculation (CLAUDE.md §5).
"""

import numpy as np
import pandas as pd

from second_derivative.errors import DataError

MIN_FIRMS = 10


def _month_starts(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index.to_period("M").to_timestamp())


def entry_months(firms: pd.DataFrame, min_firms: int = MIN_FIRMS) -> pd.Series:
    """Return, per industry, the first month (its first day) with `min_firms`+ firms; NaT if
    never."""
    out = {}
    for col in firms.columns:
        enough = firms[col] >= min_firms
        out[col] = firms.index[enough.to_numpy()][0] if enough.any() else pd.NaT
    return pd.Series(out, dtype="datetime64[ns]")


def monthly_weights(
    firms: pd.DataFrame, size: pd.DataFrame, min_firms: int = MIN_FIRMS
) -> pd.DataFrame:
    """Return each industry's start-of-month weight (fractions summing to 1 per month), indexed
    by month start; 0 before the industry joins or in a month with no firms. A month where no
    industry is in has NaN weights."""
    if not firms.columns.equals(size.columns):
        raise DataError("firms and size must have the same industries")
    months = firms.index.union(size.index)
    firms, size = firms.reindex(months), size.reindex(months)
    entry = entry_months(firms, min_firms)
    joined = pd.DataFrame(
        {c: months >= entry[c] if pd.notna(entry[c]) else False for c in firms.columns},
        index=months,
    )
    cap = (firms * size).where(joined, 0.0)
    has_firms = joined & (firms.fillna(0.0) > 0)
    bad = has_firms & ~(size > 0)
    if bad.to_numpy().any():
        row, col = (int(k[0]) for k in np.nonzero(bad.to_numpy()))
        raise DataError(f"no average firm size for {bad.columns[col]} in {bad.index[row]:%Y-%m}")
    cap = cap.where(has_firms, 0.0)
    total = cap.sum(axis=1)
    return cap.div(total.where(total > 0), axis=0)


def sector_returns(daily_pct: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """Return the sector's daily total return (a fraction) on each date of `daily_pct`.

    `daily_pct` holds the industries' daily returns in percent (French's unit); `weights` comes
    from `monthly_weights`. NaN on days of months with no industry in. A missing daily return
    for an industry with weight raises `DataError` (never filled silently).
    """
    if not daily_pct.columns.equals(weights.columns):
        raise DataError("daily returns and weights must have the same industries")
    months = _month_starts(pd.DatetimeIndex(daily_pct.index))
    missing = months[~months.isin(weights.index)]
    if len(missing):
        raise DataError(f"no weights for month {missing[0]:%Y-%m}")
    w0 = weights.reindex(months).to_numpy(dtype="float64")
    ret = daily_pct.to_numpy(dtype="float64") / 100.0
    hole = (~np.isfinite(ret) & (w0 > 0)).any(axis=1)
    if hole.any():
        day = pd.Timestamp(daily_pct.index[int(np.argmax(hole))])
        raise DataError(f"missing industry return on {day:%Y-%m-%d}")
    out = np.full(len(ret), np.nan)
    month_codes = months.asi8
    starts = np.flatnonzero(np.r_[True, month_codes[1:] != month_codes[:-1]])
    days = np.diff(np.r_[starts, len(ret)])
    # Months with the same number of days and the same industries in are computed together.
    kinds, kind = np.unique(np.column_stack([days, w0[starts] > 0]), axis=0, return_inverse=True)
    for k, (n, *live) in enumerate(kinds.tolist()):
        on = np.flatnonzero(live)
        if len(on) == 0:
            continue
        first = starts[kind == k]
        at = first[:, None] + np.arange(n)
        r = ret[at][:, :, on]
        # value of each holding at the start of each day: buy and hold from the month's start
        grown = np.ones(r.shape)
        grown[:, 1:] = np.cumprod(1.0 + r, axis=1)[:, :-1]
        value = w0[first][:, None, on] * grown
        out[at] = (value * r).sum(axis=2) / value.sum(axis=2)
    return pd.Series(out, index=daily_pct.index, name="sector_return")


def total_return_index(returns: pd.Series) -> pd.Series:
    """Return a total-return index (1.0 at the close before the first return) over the dates
    from the first non-missing return on. A missing return after that raises `DataError`."""
    first = returns.first_valid_index()
    if first is None:
        raise DataError("no returns")
    r = returns.loc[first:]
    if r.isna().any():
        raise DataError(f"gap in returns at {r.index[r.isna().to_numpy()][0]:%Y-%m-%d}")
    level = (1.0 + r).cumprod()
    return level.rename("level")


def market_returns(mkt_rf_pct: pd.Series, rf_pct: pd.Series) -> pd.Series:
    """Return the French market's daily total return (a fraction): Mkt-RF plus RF."""
    both = pd.concat([mkt_rf_pct, rf_pct], axis=1, join="inner")
    if len(both) != len(mkt_rf_pct):
        raise DataError("Mkt-RF and RF dates differ")
    return ((both.iloc[:, 0] + both.iloc[:, 1]) / 100.0).rename("market_return")
