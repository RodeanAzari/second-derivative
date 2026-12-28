"""Score labels (spec/10 "Labels"). Labels look into the future by design; features never may.

Every label is a float64 series: 1.0 (event), 0.0 (no event) or NaN (not known yet, because the
window has not fully passed or, for recessions, NBER may not have dated it yet). Base rates and
grading use only the known labels.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from second_derivative.analog.events import decline_positions
from second_derivative.conventions.calendar import count_to
from second_derivative.errors import DataError

# A drop counts when it reaches the threshold within float rounding.
_THRESHOLD_TOL = 1e-12


@dataclass(frozen=True)
class DrawdownTarget:
    """A Correction or Bear Risk target: a drop of `spx` on the S&P 500 or `ndx` on the Nasdaq.

    Thresholds are fractions (0.10 = a 10% drop from the as-of close).
    """

    name: str
    spx: float
    ndx: float


CORRECTION = DrawdownTarget("correction_risk", spx=0.10, ndx=0.15)
BEAR = DrawdownTarget("bear_risk", spx=0.20, ndx=0.30)


def _check_closes(closes: pd.Series, name: str) -> None:
    if not isinstance(closes.index, pd.DatetimeIndex):
        raise DataError(f"{name}: closes must be indexed by date")
    if not closes.index.is_monotonic_increasing or closes.index.has_duplicates:
        raise DataError(f"{name}: dates must be increasing and unique")
    values = closes.to_numpy(dtype="float64")
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise DataError(f"{name}: closes must be finite and positive")


def forward_min_return(closes: pd.Series, horizon_months: int) -> pd.Series:
    """Return, for each date t, the lowest close in (t, t + horizon] divided by t's close, minus 1.

    A fraction (-0.12 = the index closed 12% below t's close at some point in the window). The
    window is calendar months. NaN where t + horizon is after the last date in `closes`: the
    window has not fully passed, so the label is not known yet.
    """
    _check_closes(closes, "closes")
    if horizon_months < 1:
        raise ValueError("horizon_months must be at least 1")
    dates = pd.DatetimeIndex(closes.index)
    values = closes.to_numpy(dtype="float64")
    stop = count_to(dates, horizon_months)
    passed = count_to(dates, horizon_months, "left") < len(dates)  # the last date reaches the end
    out = np.full(len(values), np.nan)
    rows = np.flatnonzero(passed & (stop > np.arange(len(values)) + 1))
    out[rows] = _range_min(values, rows + 1, stop[rows]) / values[rows] - 1.0
    return pd.Series(out, index=dates, name=f"fwd_min_return_{horizon_months}m")


def _range_min(values: np.ndarray, start: np.ndarray, stop: np.ndarray) -> np.ndarray:
    """Return min(values[start:stop]) for each pair (stop > start), from a table of minima over
    runs of 1, 2, 4, ... values: two overlapping runs cover any range."""
    if len(start) == 0:
        return np.empty(0)
    table = [values]
    while 2 ** len(table) <= int((stop - start).max()):
        half = 2 ** (len(table) - 1)
        table.append(np.minimum(table[-1][:-half], table[-1][half:]))
    level = np.floor(np.log2(stop - start)).astype("int64")
    out = np.empty(len(start))
    for k in np.unique(level):
        m = level == k
        out[m] = np.minimum(table[k][start[m]], table[k][stop[m] - 2**k])
    return out


def add_months(dates: pd.DatetimeIndex, months: int) -> pd.DatetimeIndex:
    """Return each date plus `months` calendar months (month ends clip: Jan 31 + 1 = Feb 28)."""
    return pd.DatetimeIndex(dates + pd.DateOffset(months=months))


def _hit(fwd: pd.Series, threshold: float) -> pd.Series:
    hit = (fwd <= -threshold + _THRESHOLD_TOL).astype("float64")
    return hit.where(fwd.notna())


def drawdown_label(
    spx: pd.Series, ndx: pd.Series, target: DrawdownTarget, horizon_months: int
) -> pd.Series:
    """Return the Correction or Bear Risk label on each S&P 500 trading date.

    1.0 if the S&P 500 closes at least `target.spx` below t's close within the horizon, or the
    Nasdaq Composite closes at least `target.ndx` below its own close on t. On dates without a
    Nasdaq close on t (before 1971-02-05), the S&P 500 alone decides. NaN while the window is open.
    """
    _check_closes(ndx, "ndx")
    spx_hit = _hit(forward_min_return(spx, horizon_months), target.spx)
    ndx_hit = _hit(forward_min_return(ndx, horizon_months), target.ndx).reindex(spx.index)
    has_ndx = spx.index.isin(ndx.index)
    # Either drop counts; while either window is open the label is unknown.
    both = pd.concat([spx_hit, ndx_hit], axis=1).max(axis=1, skipna=False)
    label = spx_hit.where(~has_ndx, both)
    return label.rename(f"{target.name}_{horizon_months}m")


def recession_starts(usrec: pd.Series) -> pd.DatetimeIndex:
    """Return the first day of each month that starts an NBER recession in `usrec`.

    `usrec` is FRED's monthly USREC (1 in recession months, 0 otherwise, indexed by month start).
    A start is a 1 that follows a 0; a 1 in the first month of the series is not a start, because
    the recession began earlier.
    """
    _check_months(usrec)
    flags = usrec.to_numpy(dtype="float64")
    if not np.isin(flags, (0.0, 1.0)).all():
        raise DataError("USREC must be 0 or 1")
    starts = np.flatnonzero((flags[1:] == 1.0) & (flags[:-1] == 0.0)) + 1
    return pd.DatetimeIndex(usrec.index[starts], name="recession_start")


def _check_months(usrec: pd.Series) -> None:
    idx = usrec.index
    if not isinstance(idx, pd.DatetimeIndex) or len(idx) < 2:
        raise DataError("USREC must be indexed by date with at least two months")
    expected = pd.date_range(idx[0], idx[-1], freq="MS")
    if not idx.equals(expected):
        raise DataError("USREC must have one row per month, on the first day, with no gaps")


def recession_label(
    dates: pd.DatetimeIndex,
    usrec: pd.Series,
    horizon_months: int,
    dated_through: pd.Timestamp,
) -> pd.Series:
    """Return the Recession Risk label: 1.0 if an NBER recession starts in (t, t + horizon].

    A recession "starts" on the first day of its first recession month. `dated_through` is the
    last day for which NBER's dating can be taken as final (NBER announces peaks 4-21 months
    late). A window that reaches past it is NaN unless a start is already known inside it. Dates
    inside a recession are NaN too: the question "does a recession start?" is not open while one
    is under way, and calling those weeks 0 penalises every indicator that is high in one
    (spec/decisions.md 2026-12-23).
    """
    if horizon_months < 1:
        raise ValueError("horizon_months must be at least 1")
    starts = recession_starts(usrec)
    ends = add_months(dates, horizon_months)
    # Index of the first start after t, and of the first start after t + horizon.
    first_after_t = starts.searchsorted(dates, side="right")
    first_after_end = starts.searchsorted(ends, side="right")
    hit = first_after_end > first_after_t
    label = pd.Series(hit.astype("float64"), index=dates, name=f"recession_risk_{horizon_months}m")
    unknown = (ends > dated_through) & ~hit
    months = dates.to_period("M").to_timestamp()
    under_way = usrec.reindex(months).to_numpy(dtype="float64") == 1.0
    return label.mask(unknown | under_way)


DETECTION_WEEKS = 26  # from a recession's first day: gate 5's scale (§10c.7)
AFTER_WEEKS = 52  # after its last month: the detectors compare with a 52-week low


def detection_label(
    dates: pd.DatetimeIndex, usrec: pd.Series, dated_through: pd.Timestamp
) -> pd.Series:
    """Return what a coincident indicator is graded on (spec/decisions.md 2026-12-27): 1.0 in
    the first `DETECTION_WEEKS` weeks from a recession's first day, even if it has ended by then;
    NaN in the rest of it and in the `AFTER_WEEKS` weeks after its last month, and past
    `dated_through` (see `recession_label`) unless a start is known; 0.0 otherwise. For a flag
    without false alarms that comes on d weeks late, 2 x AUC - 1 = 1 - d / 26."""
    starts = recession_starts(usrec)
    months = pd.DatetimeIndex(usrec.index[usrec.to_numpy(dtype="float64") == 1.0])
    first = np.zeros(len(dates), dtype=bool)
    for s in starts:
        first |= np.asarray((dates >= s) & (dates < s + pd.Timedelta(weeks=DETECTION_WEEKS)))
    raised = np.zeros(len(dates), dtype=bool)
    for m in months:
        over = m + pd.DateOffset(months=1) + pd.Timedelta(weeks=AFTER_WEEKS)
        raised |= np.asarray((dates >= m) & (dates < over))
    label = pd.Series(first.astype("float64"), index=dates, name="detection")
    return label.mask(~first & (raised | np.asarray(dates > dated_through)))


def market_threshold(vol_market: float, vol_us: float) -> float:
    """Return a market's Correction Risk drop threshold T_m (spec/10 §10c.3, the §9b rule):
    10% x vol_market / vol_us rounded to the nearest 5% (halves round up), at least 10%.
    Both volatilities are measured the same way (annualised, same data type and period)."""
    if not (vol_market > 0 and vol_us > 0):
        raise DataError("volatilities must be positive")
    steps = math.floor(0.10 * vol_market / vol_us / 0.05 + 0.5 + _THRESHOLD_TOL)
    return max(0.10, round(steps * 0.05, 10))


def market_label(levels: pd.Series, threshold: float, horizon_months: int = 12) -> pd.Series:
    """Return the international Correction Risk label on a monthly index (spec/10 §10c.3): 1.0
    if a level in the next `horizon_months` months is at least `threshold` below this month's.
    OECD share prices are monthly averages, which understate drops; documented, not corrected.
    NaN while the window is open."""
    if not 0.0 < threshold < 1.0:
        raise DataError("threshold must be a fraction between 0 and 1")
    return _hit(forward_min_return(levels, horizon_months), threshold).rename(
        f"market_drop_{horizon_months}m"
    )


# --- Bottoming and Rebound (graded only inside drawdown episodes) -----------------------------

EPISODE_DEPTH = 0.10
BOTTOM_AHEAD_DAYS = 63  # the low arrives within the next 63 trading days ...
BOTTOM_BEHIND_DAYS = 10  # ... or came within the past 10


@dataclass(frozen=True)
class Episode:
    """A drawdown episode (spec/10 "Labels"), as positions in the closes: from the first close
    10%+ below the running high (`start`) to the earlier of the close back at that high and 12
    months after the lowest close (`end`, inclusive). `trough` is the lowest close."""

    start: int
    trough: int
    end: int


def drawdown_episodes(closes: pd.Series, depth: float = EPISODE_DEPTH) -> list[Episode]:
    """Return every drawdown episode whose low is settled: the index closed back at its high
    afterwards. Episodes still open at the last close (their low could still change) are left
    out, so their days carry no label. `depth` is the drop that opens an episode (10% for the
    market; a sector's T_s, spec/09b)."""
    _check_closes(closes, "closes")
    dates = pd.DatetimeIndex(closes.index)
    values = closes.to_numpy(dtype="float64")
    out: list[Episode] = []
    year_after = count_to(dates, 12) - 1
    for peak, trough, rec in decline_positions(values, depth):
        if rec == len(values):
            continue
        below = np.flatnonzero(values[peak : trough + 1] <= values[peak] * (1.0 - depth)
                               + _THRESHOLD_TOL)  # fmt: skip
        out.append(Episode(peak + int(below[0]), trough, min(rec, int(year_after[trough]))))
    return out


def bottoming_label(closes: pd.Series, depth: float = EPISODE_DEPTH) -> pd.Series:
    """Return the Bottoming label on each trading date: inside an episode, 1.0 if the episode's
    lowest close is within the next 63 trading days or was within the past 10, else 0.0; NaN
    outside episodes (Bottoming is graded only inside them)."""
    out = np.full(len(closes), np.nan)
    for e in drawdown_episodes(closes, depth):
        t = np.arange(e.start, e.end + 1)
        out[t] = (
            (t >= e.trough - BOTTOM_AHEAD_DAYS) & (t <= e.trough + BOTTOM_BEHIND_DAYS)
        ).astype("float64")
    return pd.Series(out, index=closes.index, name="bottoming")


def rebound_label(closes: pd.Series, depth: float = EPISODE_DEPTH) -> pd.Series:
    """Return the Rebound label on each trading date: inside an episode, 1.0 if the low is
    already behind (no close in the next 12 months below the lowest close so far) and the index
    is higher 6 and 12 months later; else 0.0. NaN outside episodes and where 12 months have
    not passed."""
    dates = pd.DatetimeIndex(closes.index)
    values = closes.to_numpy(dtype="float64")
    fwd_min = forward_min_return(closes, 12).to_numpy()
    out = np.full(len(values), np.nan)
    six, twelve = count_to(dates, 6) - 1, count_to(dates, 12) - 1
    for e in drawdown_episodes(closes, depth):
        t = np.arange(e.start, e.end + 1)
        low_so_far = np.minimum.accumulate(values[t])
        known = ~np.isnan(fwd_min[t])
        t, low_so_far = t[known], low_so_far[known]
        behind = values[t] * (1.0 + fwd_min[t]) >= low_so_far - _THRESHOLD_TOL
        higher = (values[six[t]] > values[t]) & (values[twelve[t]] > values[t])
        out[t] = behind & higher
    return pd.Series(out, index=closes.index, name="rebound")
