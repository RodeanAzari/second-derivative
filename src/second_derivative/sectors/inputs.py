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

import duckdb
import pandas as pd

from second_derivative.errors import DataError
from second_derivative.sectors import history as hist
from second_derivative.sectors.registry import SectorConfig
from second_derivative.store.asof import asof

PROXY_LAG_DAYS = 1
DAILY = "french:49_Industry_Portfolios_daily"
FIRMS = "french:49_Industry_Portfolios"
SIZE = "french:49_Industry_Portfolios_avg_size"
FACTORS = "french:F-F_Research_Data_Factors_daily"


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
    weights = hist.monthly_weights(
        _frame(con, FIRMS, cfg.industries, as_of), _frame(con, SIZE, cfg.industries, as_of)
    )
    return hist.total_return_index(hist.sector_returns(daily, weights)).rename(cfg.id)


def market_level(con: duckdb.DuckDBPyConnection, as_of: date) -> pd.Series:
    """Return the French total market's total-return index from the data known on `as_of`."""
    mkt_rf = _series(con, f"{FACTORS}:Mkt-RF", as_of)
    if mkt_rf.empty:
        raise DataError(f"no market returns as of {as_of}")
    returns = hist.market_returns(mkt_rf, _series(con, f"{FACTORS}:RF", as_of))
    return hist.total_return_index(returns).rename("market")


def freshness_frame(con: duckdb.DuckDBPyConnection, cfg: SectorConfig, as_of: date) -> pd.DataFrame:
    """Return the `asof` frame that dates the sector's newest return (its first industry's
    daily series; all industries come from the same file), for the §5 staleness check."""
    return observed(con, f"{DAILY}:{cfg.industries[0]}", as_of)
