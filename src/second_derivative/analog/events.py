"""Event library v0: drawdown episodes detected from closing prices (spec/09 "Event library").

Never hand-picked: every decline that meets the rule is listed, and nothing else.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from second_derivative.errors import DataError

# Tier lower bounds as fractions of the peak close (spec/09): pullback 5-10%, correction 10-20%,
# bear 20%+. A decline of exactly 10% is a correction.
TIERS: tuple[tuple[str, float], ...] = (("bear", 0.20), ("correction", 0.10), ("pullback", 0.05))
_TOL = 1e-12
# Internal swings turn on a 10% move (owner decision 2026-11-18; spec/09).
SWING_REVERSAL = 0.10


def tier(depth: float) -> str | None:
    """Return the tier of a decline of `depth` (a fraction, 0.12 = 12%), or None below 5%."""
    for name, floor in TIERS:
        if depth >= floor - _TOL:
            return name
    return None


@dataclass(frozen=True)
class Decline:
    """One peak-to-trough decline in closing prices.

    `depth` is a positive fraction of the peak close. `recovery` is the first close at or above
    the peak after the trough, or None if the index has not recovered by the last date.
    """

    peak: pd.Timestamp
    trough: pd.Timestamp
    recovery: pd.Timestamp | None
    peak_close: float
    trough_close: float

    @property
    def depth(self) -> float:
        """Return the decline from peak close to trough close, as a positive fraction."""
        return 1.0 - self.trough_close / self.peak_close

    @property
    def tier(self) -> str | None:
        """Return the decline's tier (pullback, correction, bear), or None below 5%."""
        return tier(self.depth)


def _check(closes: pd.Series) -> tuple[pd.DatetimeIndex, np.ndarray]:
    if not isinstance(closes.index, pd.DatetimeIndex):
        raise DataError("closes must be indexed by date")
    if not closes.index.is_monotonic_increasing or closes.index.has_duplicates:
        raise DataError("dates must be increasing and unique")
    values = closes.to_numpy(dtype="float64")
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise DataError("closes must be finite and positive")
    return pd.DatetimeIndex(closes.index), values


def declines_from_highs(closes: pd.Series, min_depth: float = 0.05) -> list[Decline]:
    """Return every decline of at least `min_depth` measured from a running all-time high.

    The primary definition (spec/09): an episode starts at a close that is a new high for the
    series, and runs to the lowest close before the index closes at or above that high again.
    Declines inside a long bear market (for example 2010 and 2011 inside 2007-2013) are not
    separate episodes here; `swing_declines` lists them.
    """
    dates, values = _check(closes)
    return [
        _decline(dates, values, a, t, b if b < len(values) else None)
        for a, t, b in decline_positions(values, min_depth)
    ]


def decline_positions(values: np.ndarray, min_depth: float) -> list[tuple[int, int, int]]:
    """Return the positions (peak, trough, recovery) of each decline of `declines_from_highs`;
    recovery = len(values) if there is none yet."""
    if len(values) == 0:
        return []
    peaks = np.flatnonzero(values == np.maximum.accumulate(values))
    stops = np.r_[peaks[1:], len(values)]  # the next close at or above the high
    lows = np.minimum.reduceat(values, peaks)
    deep = (lows < values[peaks]) & (1.0 - lows / values[peaks] >= min_depth - _TOL)
    pairs = zip(peaks[deep].tolist(), stops[deep].tolist(), strict=True)
    return [(a, a + int(np.argmin(values[a:b])), b) for a, b in pairs]


def swing_declines(closes: pd.Series, reversal: float = SWING_REVERSAL) -> list[Decline]:
    """Return the down legs of a zigzag that turns on `reversal` (a fraction) moves.

    A swing high is confirmed once the index closes `reversal` below it, and a swing low once it
    closes `reversal` above it. Each high-to-low leg is a decline of at least `reversal`. Its
    `recovery` is the first close at or above the swing high, which may come after later swings.
    """
    dates, values = _check(closes)
    legs: list[tuple[int, int]] = []
    hi_i = lo_i = 0
    falling = False
    for i in range(1, len(values)):
        if falling:
            if values[i] < values[lo_i]:
                lo_i = i
            elif values[i] >= values[lo_i] * (1.0 + reversal) - _TOL:
                legs.append((hi_i, lo_i))
                falling = False
                hi_i = i
        else:
            if values[i] > values[hi_i]:
                hi_i = i
            elif values[i] <= values[hi_i] * (1.0 - reversal) + _TOL:
                falling = True
                lo_i = i
    if falling:
        legs.append((hi_i, lo_i))
    return [_decline(dates, values, h, lo, _recovery(values, h, lo)) for h, lo in legs]


def _recovery(values: np.ndarray, peak_i: int, trough_i: int) -> int | None:
    after = np.flatnonzero(values[trough_i + 1 :] >= values[peak_i])
    return int(trough_i + 1 + after[0]) if len(after) else None


def _decline(
    dates: pd.DatetimeIndex, values: np.ndarray, peak_i: int, trough_i: int, rec_i: int | None
) -> Decline:
    return Decline(
        peak=dates[peak_i],
        trough=dates[trough_i],
        recovery=None if rec_i is None else dates[rec_i],
        peak_close=float(values[peak_i]),
        trough_close=float(values[trough_i]),
    )
