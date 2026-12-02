"""Indicator transforms (CLAUDE.md §6): pure functions from a series to a transformed series.

Inputs are float64 series indexed by period date, ascending, as `asof` returns them. Every
transform looks only backwards: the value at t uses observations dated t or earlier, so
`transform(x.loc[:t]).iloc[-1] == transform(x).loc[t]` (tested). Windows are counted either in
observations (`periods`) or in calendar days (`days`); a window that reaches before the first
observation gives NaN, never a partial value.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from second_derivative.errors import DataError


@dataclass(frozen=True)
class Window:
    """A look-back window: `periods` observations, or `days` calendar days (exactly one)."""

    periods: int | None = None
    days: int | None = None

    def __post_init__(self) -> None:
        if (self.periods is None) == (self.days is None):
            raise ValueError("a window needs exactly one of periods or days")
        size = self.periods if self.periods is not None else self.days
        if size is None or size < 1:
            raise ValueError("a window must be at least 1")

    @property
    def span(self) -> pd.Timedelta:
        """Return a calendar-day window's length (only for `days` windows)."""
        if self.days is None:
            raise ValueError("not a calendar-day window")
        return pd.Timedelta(days=self.days)


def check_series(x: pd.Series | pd.DataFrame, name: str = "series") -> None:
    """Raise `DataError` unless `x` (a series or a panel) is date-indexed, increasing, unique."""
    if not isinstance(x.index, pd.DatetimeIndex):
        raise DataError(f"{name}: must be indexed by date")
    if not x.index.is_monotonic_increasing or x.index.has_duplicates:
        raise DataError(f"{name}: dates must be increasing and unique")


def _dates(x: pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(x.index)


def lagged(x: pd.Series, window: Window) -> pd.Series:
    """Return, at each date t, the value `window` back: t's n-th previous observation, or the
    last observation dated on or before t minus `days`. NaN when that reaches before the start."""
    if window.periods is not None:
        return x.shift(window.periods)
    dates = _dates(x)
    targets = dates - window.span
    pos = dates.searchsorted(targets, side="right") - 1
    values = x.to_numpy(dtype="float64")
    out = np.where(pos >= 0, values[np.clip(pos, 0, None)], np.nan)
    return pd.Series(out, index=x.index)


def _complete(x: pd.Series, window: Window) -> np.ndarray:
    """True where the whole window lies inside the data."""
    if window.periods is not None:
        return np.arange(len(x)) >= window.periods - 1
    dates = _dates(x)
    if len(x) == 0:
        return np.array([], dtype=bool)
    return np.asarray(dates - window.span >= dates[0])


def _rolled(x: pd.Series, window: Window, how: str) -> pd.Series:
    """Apply a rolling statistic (min, max, mean, std, sum) over the window; days windows span
    (t - days, t]. NaN where the window reaches before the first observation."""
    if window.periods is not None:
        roll = x.rolling(window.periods, min_periods=window.periods)
    else:
        roll = x.rolling(f"{window.days}D", min_periods=1)
    out: pd.Series = getattr(roll, how)()
    return out.where(_complete(x, window))


def level(x: pd.Series) -> pd.Series:
    """Return the series unchanged (in its own units)."""
    return x.astype("float64")


def change(x: pd.Series, window: Window) -> pd.Series:
    """Return x(t) - x(t - window), in the series' units (e.g. percentage points)."""
    return x - lagged(x, window)


def pct_change(x: pd.Series, window: Window) -> pd.Series:
    """Return x(t) / x(t - window) - 1, a fraction. NaN where the earlier value is not positive."""
    base = lagged(x, window)
    return (x / base - 1.0).where(base > 0)


def yoy(x: pd.Series) -> pd.Series:
    """Return the change over 365 calendar days as a fraction (works for any frequency)."""
    return pct_change(x, Window(days=365))


def distance_from_rolling_min(x: pd.Series, window: Window, ratio: bool) -> pd.Series:
    """Return how far x is above its low over the window: x - min (units), or x / min - 1."""
    low = _rolled(x, window, "min")
    return (x / low - 1.0).where(low > 0) if ratio else x - low


def distance_from_rolling_max(x: pd.Series, window: Window, ratio: bool) -> pd.Series:
    """Return how far x is below its high over the window (zero or negative): x - max, or
    x / max - 1."""
    high = _rolled(x, window, "max")
    return (x / high - 1.0).where(high > 0) if ratio else x - high


def drawdown(x: pd.Series, window: Window) -> pd.Series:
    """Return x / (its high over the window) - 1: zero at a high, negative below it."""
    return distance_from_rolling_max(x, window, ratio=True)


def zscore_rolling(x: pd.Series, window: Window) -> pd.Series:
    """Return (x - window mean) / window standard deviation (sample, ddof 1)."""
    mean = _rolled(x, window, "mean")
    std = _rolled(x, window, "std")
    return ((x - mean) / std).where(std > 0)


def above_ma(x: pd.Series, periods: int) -> pd.Series:
    """Return x / (its mean over the last `periods` observations) - 1, a fraction."""
    ma = x.rolling(periods, min_periods=periods).mean()
    return x / ma - 1.0


def ma_cross_count(x: pd.Series, periods: int, window: Window) -> pd.Series:
    """Return how many times x crossed its `periods`-observation mean within the window."""
    side = np.sign(above_ma(x, periods))
    crossed = (
        (side * side.shift(1) < 0).astype("float64").where(side.notna() & side.shift(1).notna())
    )
    return _rolled(crossed, window, "sum")


def align(y: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Return y's last value dated on or before each of `dates` (NaN before y starts)."""
    if len(y) == 0:
        return pd.Series(np.nan, index=dates, dtype="float64")
    pos = pd.DatetimeIndex(y.index).searchsorted(dates, side="right") - 1
    values = y.to_numpy(dtype="float64")
    out = np.where(pos >= 0, values[np.clip(pos, 0, None)], np.nan)
    return pd.Series(out, index=dates)


def splice(new: pd.Series, old: pd.Series, ratio: bool) -> pd.Series:
    """Return `old` before `new`'s first observation and `new` from it on. With `ratio`, `old`
    is first multiplied by new / old on that date (old's last value on or before it), so an
    index keeps one level; without, the values are joined as they are. Only `old` when `new`
    has no value yet."""
    fresh, past = new.dropna(), old.dropna()
    if fresh.empty:
        return past
    start = pd.DatetimeIndex(fresh.index)[0]
    before = past[pd.DatetimeIndex(past.index) < start]
    if ratio and len(before):
        base = float(align(past, pd.DatetimeIndex([start])).iloc[0])
        if not np.isfinite(base) or base <= 0:
            raise DataError(f"splice: no positive old value on or before {start:%Y-%m-%d}")
        before = before * (float(fresh.iloc[0]) / base)
    joined: pd.Series = pd.concat([before, fresh]).astype("float64")
    return joined


def ratio(x: pd.Series, y: pd.Series) -> pd.Series:
    """Return x / y, with y aligned to x's dates (its last value on or before each)."""
    other = align(y, _dates(x))
    return (x / other).where(other != 0)


def spread(x: pd.Series, y: pd.Series) -> pd.Series:
    """Return x - y, with y aligned to x's dates (its last value on or before each)."""
    return x - align(y, _dates(x))


def excess_over(x: pd.Series, y: pd.Series, window: Window) -> pd.Series:
    """Return x's percentage change over the window minus y's, both fractions, y aligned."""
    return pct_change(x, window) - align(pct_change(y, window), _dates(x))


def streak(x: pd.Series, negative: bool) -> pd.Series:
    """Return how many consecutive observations, up to and including t, x has been negative
    (or positive): 0 when it is not. NaN where x is NaN."""
    values = x.to_numpy(dtype="float64")
    out = np.full(len(values), np.nan)
    run = 0
    for i, v in enumerate(values):
        if np.isnan(v):
            run = 0
            continue
        run = run + 1 if (v < 0 if negative else v > 0) else 0
        out[i] = run
    return pd.Series(out, index=x.index)


def count_in_window(x: pd.Series, threshold: float, above: bool, window: Window) -> pd.Series:
    """Return how many observations in the window were at or above (or at or below) the
    threshold."""
    hit = (x >= threshold) if above else (x <= threshold)
    return _rolled(hit.astype("float64").where(x.notna()), window, "sum")


def detrend(x: pd.Series, min_periods: int) -> pd.Series:
    """Return x minus its linear time trend fitted on observations up to t (expanding OLS on the
    observation number), so no later data enters. NaN before `min_periods` observations."""
    values = x.to_numpy(dtype="float64")
    n = np.arange(1, len(values) + 1, dtype="float64")
    t = n - 1
    s_t, s_y = np.cumsum(t), np.cumsum(values)
    s_tt, s_ty = np.cumsum(t * t), np.cumsum(t * values)
    var = s_tt - s_t * s_t / n
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (s_ty - s_t * s_y / n) / var
        intercept = (s_y - slope * s_t) / n
    out = values - (intercept + slope * t)
    out[n < max(min_periods, 2)] = np.nan
    return pd.Series(out, index=x.index)


CustomFn = Callable[..., pd.Series]
# Named custom transforms (GSADF, absorption ratio, VRP, industry run-up, ...). Each is added with
# the indicator that needs it; the YAML loader rejects a name that is not here.
CUSTOM: dict[str, CustomFn] = {}
