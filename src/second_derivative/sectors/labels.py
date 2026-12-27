"""Sector thresholds and labels (spec/09b "Sector scores", phase 3b step 1).

Labels look into the future by design (as `backtest/labels.py`); features never may. Every label
is 1.0, 0.0 or NaN (window not fully passed). Inputs are daily total-return index levels.
"""

import math

import numpy as np
import pandas as pd

from second_derivative.backtest.labels import (
    _THRESHOLD_TOL,
    forward_min_return,
    market_threshold,
    recession_starts,
)
from second_derivative.conventions.calendar import count_to
from second_derivative.errors import DataError

THRESHOLD_CAP = 0.30
RELATIVE_GAP = 0.10  # Relative Risk: trails the market by 10+ percentage points
TRADING_DAYS = 252


def annual_vol(levels: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Return the annualised volatility of daily log changes of `levels` (a fraction, e.g. 0.15)
    over the changes dated in [start, end]."""
    logs = np.log(levels.to_numpy(dtype="float64"))
    change = pd.Series(np.diff(logs), index=levels.index[1:])
    window = change.loc[start:end]
    if len(window) < TRADING_DAYS:
        raise DataError(f"fewer than {TRADING_DAYS} daily changes between {start} and {end}")
    return float(window.std(ddof=1) * math.sqrt(TRADING_DAYS))


def sector_threshold(vol_sector: float, vol_spx: float) -> float:
    """Return T_s (spec/09b): 10% x vol_sector / vol_S&P 500, rounded to the nearest 5% (halves
    up), at least 10%, at most 30%."""
    return min(THRESHOLD_CAP, market_threshold(vol_sector, vol_spx))


def drop_label(levels: pd.Series, threshold: float, horizon_months: int) -> pd.Series:
    """Return 1.0 where the sector closes at least `threshold` below t's close within the next
    `horizon_months` calendar months (sector Correction Risk), 0.0 if not, NaN while open."""
    if not 0.0 < threshold < 1.0:
        raise DataError("threshold must be a fraction between 0 and 1")
    fwd = forward_min_return(levels, horizon_months)
    hit = (fwd <= -threshold + _THRESHOLD_TOL).astype("float64").where(fwd.notna())
    return hit.rename(f"sector_drop_{threshold:.2f}_{horizon_months}m")


def forward_return(levels: pd.Series, horizon_months: int) -> pd.Series:
    """Return the total return from t's close to the last close on or before t + horizon
    (a fraction); NaN where t + horizon is after the last date."""
    dates = pd.DatetimeIndex(levels.index)
    values = levels.to_numpy(dtype="float64")
    at = count_to(dates, horizon_months) - 1
    out = values[at] / values - 1.0
    out[count_to(dates, horizon_months, "left") == len(dates)] = np.nan  # after the last date
    return pd.Series(out, index=dates, name=f"fwd_return_{horizon_months}m")


def relative_label(sector: pd.Series, market: pd.Series, horizon_months: int = 12) -> pd.Series:
    """Return the Relative Risk label on the sector's dates: 1.0 if the sector's total return
    over the next `horizon_months` trails the market's by `RELATIVE_GAP` or more (percentage
    points of return), 0.0 if not, NaN while open or where the market has no close on t."""
    s = forward_return(sector, horizon_months)
    m = forward_return(market, horizon_months).reindex(s.index)
    gap = s - m
    hit = (gap <= -RELATIVE_GAP + _THRESHOLD_TOL).astype("float64").where(gap.notna())
    return hit.rename(f"relative_risk_{horizon_months}m")


OPPORTUNITY_GAP = {12: 0.10, 36: 0.20}  # owner 2026-12-02: 10 points in 12 months, 20 in 36


def opportunity_label(sector: pd.Series, market: pd.Series, horizon_months: int) -> pd.Series:
    """Return the Relative Opportunity label on the sector's dates: 1.0 if the sector's total
    return over the next `horizon_months` beats the market's by `OPPORTUNITY_GAP[horizon]` or
    more (percentage points of return), 0.0 if not, NaN while open or where the market has no
    close on t (the mirror of `relative_label`)."""
    if horizon_months not in OPPORTUNITY_GAP:
        raise DataError(f"no Relative Opportunity gap for {horizon_months} months")
    s = forward_return(sector, horizon_months)
    m = forward_return(market, horizon_months).reindex(s.index)
    gap = s - m
    hit = (gap >= OPPORTUNITY_GAP[horizon_months] - _THRESHOLD_TOL).astype("float64")
    return hit.where(gap.notna()).rename(f"relative_opportunity_{horizon_months}m")


def recession_drawdowns(levels: pd.Series, usrec: pd.Series) -> pd.Series:
    """Return, per NBER recession that the levels fully cover, the deepest fall (a negative
    fraction) from a running high inside the recession, from its first month's first day to its
    last month's last day. Indexed by the recession's first month."""
    starts = recession_starts(usrec)
    flags = usrec.to_numpy(dtype="float64")
    out: dict[pd.Timestamp, float] = {}
    for start in starts:
        i = int(usrec.index.searchsorted(start))
        j = i
        while j + 1 < len(flags) and flags[j + 1] == 1.0:
            j += 1
        if j + 1 >= len(flags):
            continue  # still in recession at the end of the data
        end = usrec.index[j] + pd.offsets.MonthEnd(0)
        if levels.index[0] > start or levels.index[-1] < end:
            continue
        span = levels.loc[start:end].to_numpy(dtype="float64")
        out[start] = float(np.min(span / np.maximum.accumulate(span) - 1.0))
    return pd.Series(out, dtype="float64", name="recession_drawdown")
