"""Normalisation (CLAUDE.md §6): an expanding percentile of a transformed value against the
indicator's own history up to the as-of date, oriented by the indicator's fixed sign.
"""

import bisect

import numpy as np
import pandas as pd


def expanding_percentile(x: pd.Series, min_periods: int = 1) -> pd.Series:
    """Return, at each date, where x sits among all its values up to and including that date.

    A score 0-100: (number below + half the number equal) / number so far x 100, so the
    newest value counts itself as half a tie. NaN values are skipped and stay NaN; NaN until
    `min_periods` values exist. Uses only data dated on or before each date.
    """
    if min_periods < 1:
        raise ValueError("min_periods must be at least 1")
    values = x.to_numpy(dtype="float64")
    out = np.full(len(values), np.nan)
    seen: list[float] = []
    for i, v in enumerate(values):
        if np.isnan(v):
            continue
        bisect.insort(seen, v)
        if len(seen) < min_periods:
            continue
        below = bisect.bisect_left(seen, v)
        equal = bisect.bisect_right(seen, v) - below
        out[i] = 100.0 * (below + 0.5 * equal) / len(seen)
    return pd.Series(out, index=x.index)


def oriented_score(x: pd.Series, sign: int, min_periods: int = 1) -> pd.Series:
    """Return the expanding percentile oriented so 100 = more of what the score measures.

    `sign` is the indicator's fixed sign for that score (+1 or -1, CLAUDE.md §2 rule 4).
    """
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    pct = expanding_percentile(x, min_periods)
    return pct if sign == 1 else 100.0 - pct


def threshold_flag(x: pd.Series, value: float, above: bool) -> pd.Series:
    """Return 1.0 where x is at or above (or at or below) `value`, 0.0 elsewhere, NaN where x
    is NaN."""
    hit = (x >= value) if above else (x <= value)
    return hit.astype("float64").where(x.notna())
