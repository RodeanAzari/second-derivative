"""Validation schemes on the as-of grid (spec/10 §10c.3): purged walk-forward, combinatorial
purged cross-validation (CPCV) and leave-one-episode-out (LOEO).

The label at as-of date t describes (t, t + h months] (§10). A training row is purged when its
label window reaches into a test block, or starts inside the test block's label windows, plus an
embargo on both sides (López de Prado 2018, ch. 7): with test rows spanning [ts, te], training
row t is dropped when

    t < ts and t + h + embargo >= ts      (its label overlaps the test period), or
    t > te and t <= te + h + embargo      (it starts while test labels are still running).

Splits are row positions into the `dates` passed in, which must be increasing and unique.
"""

import functools
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from second_derivative.analog.events import Decline
from second_derivative.backtest.labels import add_months
from second_derivative.errors import DataError

Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]


@dataclass(frozen=True)
class Split:
    """One train/test split: row positions, both in time order. `name` says which split."""

    name: str
    train: Ints
    test: Ints


def _check_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    d = pd.DatetimeIndex(dates)
    if len(d) == 0:
        raise DataError("no dates")
    if not d.is_monotonic_increasing or d.has_duplicates:
        raise DataError("dates must be increasing and unique")
    return d


def _check_horizon(horizon_months: int, embargo_weeks: int) -> None:
    if horizon_months < 1:
        raise DataError("horizon_months must be at least 1")
    if embargo_weeks < 0:
        raise DataError("embargo_weeks must be zero or more")


def purge_mask(
    dates: pd.DatetimeIndex, test: Bools, horizon_months: int, embargo_weeks: int
) -> Bools:
    """Return True on rows that may train a model tested on the `test` rows: not test rows,
    and not purged or embargoed next to any contiguous run of test rows (module docstring)."""
    d = _check_dates(dates)
    _check_horizon(horizon_months, embargo_weeks)
    t = np.asarray(test, dtype=bool)
    if len(t) != len(d):
        raise DataError("test mask and dates differ in length")
    embargo = pd.Timedelta(weeks=embargo_weeks)
    label_end = add_months(d, horizon_months)
    keep = ~t
    cuts = np.flatnonzero(np.diff(t.astype("int8"))) + 1
    for run in np.split(np.arange(len(d)), cuts):
        if not t[run[0]]:
            continue
        ts, te = d[run[0]], d[run[-1]]
        before = (d < ts) & (label_end + embargo >= ts)
        after = (d > te) & (d <= add_months(pd.DatetimeIndex([te]), horizon_months)[0] + embargo)
        keep &= ~(before | after)
    return np.asarray(keep, dtype=bool)


def purged_walk_forward(
    dates: pd.DatetimeIndex, first_test_year: int, horizon_months: int, embargo_weeks: int = 4
) -> list[Split]:
    """Return one split per calendar year from `first_test_year`: test = that year's rows,
    train = every earlier row whose label ends more than `embargo_weeks` before the year starts
    (refit each January on all earlier data, predict the next 12 months, §10c.3). Years with
    no test rows or no training rows are skipped."""
    d = _check_dates(dates)
    _check_horizon(horizon_months, embargo_weeks)
    out: list[Split] = []
    for year in range(first_test_year, d[-1].year + 1):
        test = np.asarray(d.year == year)
        if not test.any():
            continue
        train = purge_mask(d, test, horizon_months, embargo_weeks) & np.asarray(
            d < pd.Timestamp(year, 1, 1)
        )
        if train.any():
            out.append(Split(str(year), np.flatnonzero(train), np.flatnonzero(test)))
    return out


def cpcv(
    dates: pd.DatetimeIndex,
    horizon_months: int,
    n_blocks: int = 10,
    test_blocks: int = 2,
    embargo_weeks: int = 4,
) -> list[Split]:
    """Return combinatorial purged cross-validation splits (§10c.3): the rows cut into
    `n_blocks` contiguous blocks of near-equal size; every choice of `test_blocks` of them is a
    test set (45 splits for 10 and 2), trained on the other blocks after purging and embargo.
    Each row is tested in C(n_blocks - 1, test_blocks - 1) splits. Split names list the test
    blocks, e.g. "3+7"."""
    d = _check_dates(dates)
    return list(
        _cpcv(d.as_unit("ns").asi8.tobytes(), horizon_months, n_blocks, test_blocks, embargo_weeks)
    )


# A noise line scores hundreds of draws on the same few sets of weeks.
@functools.lru_cache(maxsize=64)
def _cpcv(
    days: bytes, horizon_months: int, n_blocks: int, test_blocks: int, embargo_weeks: int
) -> tuple[Split, ...]:
    d = pd.DatetimeIndex(np.frombuffer(days, dtype="datetime64[ns]"))
    _check_horizon(horizon_months, embargo_weeks)
    if not 1 <= test_blocks < n_blocks:
        raise DataError("need 1 <= test_blocks < n_blocks")
    if len(d) < n_blocks:
        raise DataError("fewer rows than blocks")
    blocks = np.array_split(np.arange(len(d)), n_blocks)
    out: list[Split] = []
    for chosen in combinations(range(n_blocks), test_blocks):
        test = np.zeros(len(d), dtype=bool)
        for b in chosen:
            test[blocks[b]] = True
        train = purge_mask(d, test, horizon_months, embargo_weeks)
        name = "+".join(str(b) for b in chosen)
        split = Split(name, np.flatnonzero(train), np.flatnonzero(test))
        split.train.setflags(write=False)  # shared by every caller
        split.test.setflags(write=False)
        out.append(split)
    return tuple(out)


def episode_window(dates: pd.DatetimeIndex, decline: Decline, before_weeks: int = 104) -> Bools:
    """Return True on rows inside a decline's window: from `before_weeks` before its peak to
    its recovery (to the last row if it has not recovered), §10c.3."""
    d = _check_dates(dates)
    if before_weeks < 0:
        raise DataError("before_weeks must be zero or more")
    start = decline.peak - pd.Timedelta(weeks=before_weeks)
    inside = d >= start
    if decline.recovery is not None:
        inside &= d <= decline.recovery
    return np.asarray(inside, dtype=bool)


def leave_one_episode_out(
    dates: pd.DatetimeIndex, declines: list[Decline], before_weeks: int = 104
) -> list[tuple[Decline, Bools]]:
    """Return, for each decline, the rows kept when its window is dropped (True = kept). The
    caller recomputes AUC and the Monte Carlo p-value on each; if any single drop pushes
    p >= 0.10 the result "rests on one episode" (§10c.7 gate 4)."""
    return [(dec, ~episode_window(dates, dec, before_weeks)) for dec in declines]
