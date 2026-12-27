"""Sector and market total-return indexes as known on a date, for the sector indicators
(spec/09b, phase 3b step 2).

Built from the Ken French files exactly as `sectors.history` builds them for the labels, but
read through `asof` with the 1-day proxy lag: the stocks' prices were public at each close and
French only compiles them, so a day's return counts from 18:00 the next day (owner,
spec/decisions.md 2026-12-01). The market is the French total market (Mkt-RF + RF), the
total-return series the sector labels compare against (CLAUDE.md §5: never mix total and price
returns in one calculation).
"""

from datetime import date
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from second_derivative.errors import DataError
from second_derivative.sectors import history as hist
from second_derivative.sectors.registry import FRENCH_49, SectorConfig
from second_derivative.store.asof import asof

PROXY_LAG_DAYS = 1
DAILY = "french:49_Industry_Portfolios_daily"
FIRMS = "french:49_Industry_Portfolios"
SIZE = "french:49_Industry_Portfolios_avg_size"
FACTORS = "french:F-F_Research_Data_Factors_daily"
BE_ME = "french:49_Industry_Portfolios_be_me"
# Monthly returns are dated the month's first day, so they are read at their stamped publication
# time, never with the proxy lag (it would count a month's return from its first day).
VW_MONTHLY = "french:49_Industry_Portfolios_vw_monthly"
EX_DIV_MONTHLY = "french:49_Industry_Portfolios_Wout_Div_vw_monthly"


def observed(con: duckdb.DuckDBPyConnection, series_id: str, as_of: date) -> pd.DataFrame:
    """Return one French series as `asof` gives it on `as_of`, with the sector proxy lag."""
    return asof(con, series_id, as_of, proxy_lag_days=PROXY_LAG_DAYS)


def _series(con: duckdb.DuckDBPyConnection, series_id: str, as_of: date) -> pd.Series:
    s = observed(con, series_id, as_of)["value"]
    s.index = pd.DatetimeIndex(s.index)
    return s


def _frame(
    con: duckdb.DuckDBPyConnection, dataset: str, industries: tuple[str, ...], as_of: date
) -> pd.DataFrame:
    return pd.DataFrame({i: _series(con, f"{dataset}:{i}", as_of) for i in industries})


def sector_level(con: duckdb.DuckDBPyConnection, cfg: SectorConfig, as_of: date) -> pd.Series:
    """Return the sector's total-return index (1.0 before its first return) from the data known
    on `as_of`; `DataError` if nothing is known yet."""
    daily = _frame(con, DAILY, cfg.industries, as_of)
    if daily.empty:
        raise DataError(f"{cfg.id}: no daily industry returns as of {as_of}")
    firms, size = (_frame(con, d, cfg.industries, as_of) for d in (FIRMS, SIZE))
    return level_from(daily, firms, size).rename(cfg.id)


def level_from(daily: pd.DataFrame, firms: pd.DataFrame, size: pd.DataFrame) -> pd.Series:
    """Return the total-return index (1.0 before its first return) of the industries in the
    frames: daily returns in percent, and each month's firm counts and average sizes."""
    weights = hist.monthly_weights(firms, size)
    if weights.empty:
        raise DataError(f"no industry weights for {list(firms.columns)}")
    # French's daily file can run into a month its monthly firm and size files do not cover
    # yet (the 2026-12 release had 2026-10-01 and 02 daily, monthly to 2026-09): those days
    # are not usable until the month's weights are known. A gap before the last weighted
    # month still raises in `sector_returns`.
    next_month = weights.index.max() + pd.offsets.MonthBegin(1)
    daily = daily.loc[daily.index < next_month]
    return hist.total_return_index(hist.sector_returns(daily, weights))


def market_level(con: duckdb.DuckDBPyConnection, as_of: date) -> pd.Series:
    """Return the French total market's total-return index from the data known on `as_of`."""
    mkt_rf = _series(con, f"{FACTORS}:Mkt-RF", as_of)
    if mkt_rf.empty:
        raise DataError(f"no market returns as of {as_of}")
    returns = hist.market_returns(mkt_rf, _series(con, f"{FACTORS}:RF", as_of))
    return hist.total_return_index(returns).rename("market")


def price_to_book_vs_market(
    firms: pd.DataFrame, size: pd.DataFrame, be_me: pd.DataFrame, industries: tuple[str, ...]
) -> pd.Series:
    """Return, per year (dated January 1), the sector's price-to-book over the market's: the
    market's sum of BE / sum of ME divided by the sector's (above 1 = the sector trades at a
    premium). Each industry's ME is its number of firms x average size in January of the year
    (market equity at the end of December, the date of the year's BE/ME); BE = BE/ME x ME.
    Industries with no BE/ME or no firms that year are left out; NaN when the sector's or the
    market's book equity is not positive."""
    years = pd.DatetimeIndex(be_me.index)
    me = (firms * size).reindex(years)
    ok = be_me.notna() & (me > 0)
    be = (be_me * me).where(ok)
    me = me.where(ok)
    sector = be[list(industries)].sum(axis=1, min_count=1) / me[list(industries)].sum(
        axis=1, min_count=1
    )
    market = be.sum(axis=1, min_count=1) / me.sum(axis=1, min_count=1)
    out = (market / sector).where((sector > 0) & (market > 0))
    return out.dropna().rename("price_to_book_vs_market")


def relative_value(con: duckdb.DuckDBPyConnection, cfg: SectorConfig, as_of: date) -> pd.Series:
    """Return `price_to_book_vs_market` from the data known on `as_of`. Firm counts and sizes
    (prices) use the proxy lag; BE/ME counts only from its stamped date (July 1 of the year,
    when the accounts behind it are public), never from the proxy."""
    firms = _frame(con, FIRMS, FRENCH_49, as_of)
    size = _frame(con, SIZE, FRENCH_49, as_of)
    be_me = pd.DataFrame({i: _plain(con, f"{BE_ME}:{i}", as_of) for i in FRENCH_49})
    if be_me.dropna(how="all").empty:
        raise DataError(f"{cfg.id}: no BE/ME as of {as_of}")
    return price_to_book_vs_market(firms, size, be_me.dropna(how="all"), cfg.industries)


def _months(*frames: pd.DataFrame) -> pd.DatetimeIndex:
    """Return every month start from the first to the last row of `frames`."""
    idx = frames[0].index
    for f in frames[1:]:
        idx = idx.union(f.index)
    return _month_range(idx.min(), idx.max(), str(idx.dtype))


@lru_cache(maxsize=32)
def _month_range(first: pd.Timestamp, last: pd.Timestamp, dtype: str) -> pd.DatetimeIndex:
    """Return the month starts from `first` to `last`, remembered: every simulated market asks
    for the same ones. `dtype` (of the index they come from) keeps time units apart."""
    return pd.date_range(first, last, freq="MS")


def _caps(firms: pd.DataFrame, size: pd.DataFrame) -> pd.DataFrame:
    """Return each industry's market value (firms x average size, $ millions) on each month
    start, the value at the end of the previous month; 0 with no firms. No ten-firm rule here:
    a small industry's value is small, and the rule would make a sector's share jump when an
    industry joins."""
    months = _months(firms, size)
    firms, size = firms.reindex(months), size.reindex(months)
    has = firms.fillna(0.0) > 0
    bad = has & ~(size > 0)
    if bad.to_numpy().any():
        row, col = (int(k[0]) for k in np.nonzero(bad.to_numpy()))
        raise DataError(f"no average firm size for {bad.columns[col]} in {bad.index[row]:%Y-%m}")
    return (firms * size).where(has, 0.0)


def _vw(returns_pct: pd.DataFrame, caps: pd.DataFrame) -> pd.Series:
    """Return the value-weighted monthly return (a fraction) of `returns_pct`'s industries with
    each month's start-of-month values; NaN in a month where an industry with value has no
    return or no industry has value."""
    months = returns_pct.index
    w = caps.reindex(columns=returns_pct.columns).reindex(months).fillna(0.0)
    r = returns_pct / 100.0
    gap = (w > 0) & r.isna()
    total = w.sum(axis=1)
    out = (w * r.fillna(0.0)).sum(axis=1) / total.where(total > 0)
    return out.where(~gap.any(axis=1))


def dividend_yield_vs_market(
    with_div: pd.DataFrame,
    without_div: pd.DataFrame,
    firms: pd.DataFrame,
    size: pd.DataFrame,
    industries: tuple[str, ...],
) -> pd.Series:
    """Return, per month (its first day; the month of the last return used), the sector's
    trailing 12-month dividend yield minus the market's, in fractions: the 12-month sum of the
    value-weighted gap between returns with and without dividends (each month's dividends over
    the previous month-end price). The market is all industries in the frames."""
    months = _months(with_div, without_div)
    w_, x_ = with_div.reindex(months), without_div.reindex(months)
    caps = _caps(firms, size)
    gap = w_ - x_
    cols = list(industries)
    sector = _vw(gap[cols], caps[cols]).rolling(12, min_periods=12).sum()
    market = _vw(gap, caps).rolling(12, min_periods=12).sum()
    return (sector - market).dropna().rename("dividend_yield")


def net_issuance_vs_market(
    without_div: pd.DataFrame,
    firms: pd.DataFrame,
    size: pd.DataFrame,
    industries: tuple[str, ...],
) -> pd.Series:
    """Return, per month K (its first day), the sector's 12-month net issuance minus the
    market's: the log growth of its market value from the end of K-12 to the end of K, less
    the log of its value-weighted price return (without dividends) over months K-11..K. New
    listings, issues and industry reclassifications add value; buybacks and delistings remove
    it. The value at the end of month K is French's start-of-month K+1 row."""
    months = _months(without_div)
    caps = _caps(firms, size)
    end_caps = caps.shift(-1, freq="MS").reindex(months)  # value at the end of each month
    price = without_div.reindex(months)
    cols = list(industries)

    def one(c: list[str]) -> pd.Series:
        r = _vw(price[c], caps[c].reindex(months))
        log_price = np.log1p(r).rolling(12, min_periods=12).sum()
        value = end_caps[c].sum(axis=1, min_count=1)
        value = value.where(value > 0)
        growth = pd.Series(np.log(value / value.shift(12)), index=months)
        out: pd.Series = growth - log_price
        return out

    return (one(cols) - one(list(price.columns))).dropna().rename("net_issuance")


def firm_share(firms: pd.DataFrame, industries: tuple[str, ...]) -> pd.Series:
    """Return, per month start, the sector's share of all firms in the frame (a fraction)."""
    total = firms.sum(axis=1, min_count=1)
    out = firms[list(industries)].sum(axis=1, min_count=1) / total.where(total > 0)
    return out.dropna().rename("firm_share")


def market_value_share(
    firms: pd.DataFrame, size: pd.DataFrame, industries: tuple[str, ...]
) -> pd.Series:
    """Return, per month start, the sector's share of the market's value (a fraction; the
    values at the end of the previous month)."""
    caps = _caps(firms, size)
    total = caps.sum(axis=1)
    out = caps[list(industries)].sum(axis=1) / total.where(total > 0)
    return out.dropna().rename("market_value_share")


def crowding_series(
    con: duckdb.DuckDBPyConnection, series: str, cfg: SectorConfig, as_of: date
) -> pd.Series:
    """Return one of the batch-4b series (`dividend_yield`, `net_issuance`, `firm_share`,
    `market_value_share`) from the data known on `as_of`: firm counts and sizes with the proxy
    lag, monthly returns at their stamped time."""
    firms = _frame(con, FIRMS, FRENCH_49, as_of)
    if firms.dropna(how="all").empty:
        raise DataError(f"{cfg.id}: no firm counts as of {as_of}")
    if series == "firm_share":
        return firm_share(firms, cfg.industries)
    size = _frame(con, SIZE, FRENCH_49, as_of)
    if series == "market_value_share":
        return market_value_share(firms, size, cfg.industries)
    ex_div = pd.DataFrame({i: _plain(con, f"{EX_DIV_MONTHLY}:{i}", as_of) for i in FRENCH_49})
    if ex_div.dropna(how="all").empty:
        raise DataError(f"{cfg.id}: no monthly returns as of {as_of}")
    if series == "net_issuance":
        return net_issuance_vs_market(ex_div, firms, size, cfg.industries)
    if series == "dividend_yield":
        vw = pd.DataFrame({i: _plain(con, f"{VW_MONTHLY}:{i}", as_of) for i in FRENCH_49})
        return dividend_yield_vs_market(vw, ex_div, firms, size, cfg.industries)
    raise DataError(f"{series}: not a crowding series")


CROWDING = ("dividend_yield", "net_issuance", "firm_share", "market_value_share")


def crowding_frames(con: duckdb.DuckDBPyConnection, series: str, as_of: date) -> list[pd.DataFrame]:
    """Return the stored frames a crowding series is built from, as `crowding_series` reads
    them (for when each period was public)."""
    frames = [observed(con, f"{d}:{i}", as_of) for d in (FIRMS,) for i in FRENCH_49]
    if series != "firm_share":
        frames += [observed(con, f"{SIZE}:{i}", as_of) for i in FRENCH_49]
    if series in ("net_issuance", "dividend_yield"):
        frames += [asof(con, f"{EX_DIV_MONTHLY}:{i}", as_of) for i in FRENCH_49]
    if series == "dividend_yield":
        frames += [asof(con, f"{VW_MONTHLY}:{i}", as_of) for i in FRENCH_49]
    return [f for f in frames if len(f)]


def _plain(con: duckdb.DuckDBPyConnection, series_id: str, as_of: date) -> pd.Series:
    s = asof(con, series_id, as_of)["value"]
    s.index = pd.DatetimeIndex(s.index)
    return s


def freshness_frame(con: duckdb.DuckDBPyConnection, cfg: SectorConfig, as_of: date) -> pd.DataFrame:
    """Return the `asof` frame that dates the sector's newest return (its first industry's
    daily series; all industries come from the same file), for the §5 staleness check."""
    return observed(con, f"{DAILY}:{cfg.industries[0]}", as_of)
