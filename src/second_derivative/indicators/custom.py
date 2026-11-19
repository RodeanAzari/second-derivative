"""Named custom transforms (CLAUDE.md §6 `custom`). Each registers itself in `transforms.CUSTOM`.

Like every transform, each uses only observations dated on or before t (tested).
"""

import numpy as np
import pandas as pd

from second_derivative.indicators.transforms import CUSTOM, Window, align, lagged, pct_change, yoy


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


def excess_cape_yield(cape: pd.Series, gs10: pd.Series, cpi: pd.Series) -> pd.Series:
    """Return Shiller's excess CAPE yield in percent: 100 / CAPE minus the real 10-year rate.

    Real rate = the 10-year yield (percent) minus annualised CPI inflation over the past 10 years,
    as in Shiller's data (spec/08 `excess_cape_yield`). Inputs are aligned to CAPE's dates.
    """
    dates = pd.DatetimeIndex(cape.index)
    inflation = (cpi / lagged(cpi, Window(days=3652))) ** 0.1 - 1.0
    real = align(gs10, dates) - 100.0 * align(inflation.dropna(), dates)
    return 100.0 / cape - real


CUSTOM.update(
    {
        "uninversion": uninversion,
        "annualised_3m_minus_yoy": annualised_3m_minus_yoy,
        "excess_cape_yield": excess_cape_yield,
    }
)
