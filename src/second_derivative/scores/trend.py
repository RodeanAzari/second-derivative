"""Trend metrics of a weekly score (spec/07 §7 "Trend metrics"; CLAUDE.md §1 "the trend is the
product"): smoothed level, 4- and 13-week change, 13-week slope, acceleration, streak and two
percentiles.

Every input is a published weekly score on the weekly grid (one row per week, 0-100, NaN where
not published), and every metric on a week uses only that week and earlier ones, so a metric
as of week t never changes when later weeks are added. A metric whose window holds an
unpublished week is NaN: nothing is filled. Changes, slope and acceleration are taken on the
published score itself, not the smoothed level, so they match the unsmoothed weekly series the
charts draw (spec/12 "What makes it technical", rule 2).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from second_derivative.indicators.normalize import expanding_percentile

SMOOTH_WEEKS = 4
SLOPE_WEEKS = 13
PRE_TOP_WEEKS = 52
_TOL = 1e-9


def smoothed(score: pd.Series) -> pd.Series:
    """Return the 4-week mean of the score (points), NaN unless all 4 weeks are published."""
    return score.rolling(SMOOTH_WEEKS, min_periods=SMOOTH_WEEKS).mean()


def change(score: pd.Series, weeks: int) -> pd.Series:
    """Return score[t] - score[t - weeks] (points), NaN if either week is unpublished."""
    if weeks < 1:
        raise ValueError("weeks must be at least 1")
    return score - score.shift(weeks)


def slope(score: pd.Series, weeks: int = SLOPE_WEEKS) -> pd.Series:
    """Return the OLS slope of the score over the last `weeks` weeks (points a week), NaN
    unless every week in the window is published."""
    if weeks < 2:
        raise ValueError("a slope needs at least 2 weeks")
    t = np.arange(weeks, dtype="float64")
    w = (t - t.mean()) / float(np.sum((t - t.mean()) ** 2))
    v = score.to_numpy(dtype="float64")
    out = np.full(len(v), np.nan)
    if len(v) >= weeks:
        win = np.lib.stride_tricks.sliding_window_view(v, weeks)
        out[weeks - 1 :] = win @ w  # NaN anywhere in a window gives NaN
    return pd.Series(out, index=score.index)


def acceleration(score: pd.Series, weeks: int = SLOPE_WEEKS) -> pd.Series:
    """Return the 13-week slope now minus the 13-week slope 13 weeks earlier (points a week
    per 13 weeks)."""
    s = slope(score, weeks)
    return s - s.shift(weeks)


def streak(score: pd.Series) -> pd.Series:
    """Return consecutive weeks moving the same way: +k after k weekly rises in a row, -k after
    k falls, 0 on a week with no change; NaN where the weekly change is unknown (an unpublished
    week also ends the run)."""
    d = change(score, 1).to_numpy(dtype="float64")
    out = np.full(len(d), np.nan)
    run = 0.0
    for i, x in enumerate(d):
        if np.isnan(x):
            run = 0.0
            continue
        step = 1.0 if x > _TOL else -1.0 if x < -_TOL else 0.0
        run = run + step if step != 0.0 and np.sign(run) == step else step
        out[i] = run
    return pd.Series(out, index=score.index)


def percentile_all(score: pd.Series) -> pd.Series:
    """Return where each week's score sits (0-100) among all its published values so far."""
    return expanding_percentile(score)


@dataclass(frozen=True)
class Top:
    """A market top: the peak of a decline of 10% or more, and the first date the decline
    reached 10% (before that date nobody knew it was a top)."""

    peak: pd.Timestamp
    known: pd.Timestamp


def percentile_pre_top(score: pd.Series, tops: Sequence[Top]) -> pd.Series:
    """Return where each week's score sits (0-100) among the scores of the 52 weeks up to each
    past top known that week (all such weeks pooled; newest value counts as half a tie, as in
    `expanding_percentile`). NaN before the first top is known or where the score is NaN."""
    idx = pd.DatetimeIndex(score.index)
    v = score.to_numpy(dtype="float64")
    out = np.full(len(v), np.nan)
    known = sorted(tops, key=lambda tp: tp.known)
    pool: list[float] = []
    k = 0
    for i, t in enumerate(idx):
        while k < len(known) and known[k].known <= t:
            peak = known[k].peak
            win = (idx <= peak) & (idx > peak - pd.Timedelta(weeks=PRE_TOP_WEEKS))
            pool.extend(x for x in v[win] if not np.isnan(x))
            k += 1
        if np.isnan(v[i]) or not pool:
            continue
        a = np.asarray(pool)
        below = int(np.sum(a < v[i] - _TOL))
        equal = int(np.sum(np.abs(a - v[i]) <= _TOL))
        out[i] = 100.0 * (below + 0.5 * equal) / len(a)
    return pd.Series(out, index=score.index)


def trend_table(score: pd.Series, tops: Sequence[Top]) -> pd.DataFrame:
    """Return every trend metric of a weekly score, one column each."""
    return pd.DataFrame(
        {
            "level": score,
            "level_smoothed": smoothed(score),
            "change_1w": change(score, 1),
            "change_4w": change(score, 4),
            "change_13w": change(score, 13),
            "slope_13w": slope(score),
            "acceleration": acceleration(score),
            "streak": streak(score),
            "percentile_all": percentile_all(score),
            "percentile_pre_top": percentile_pre_top(score, tops),
        },
        index=score.index,
    )
