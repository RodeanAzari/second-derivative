"""Evaluation windows (phase 4 step 2; spec/decisions.md 2026-12-20).

A window fixes which weeks a market-score study builds, scores and labels: the training
walk-forward of phases 1-3, the phase-4 dry run on training data, or the holdout itself.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from second_derivative.validation.cv import Split, purge_mask, purged_walk_forward


@dataclass(frozen=True)
class Window:
    """Which weeks a study uses.

    `fit_start` to `grid_end` is the weekly grid (fits and scored weeks); weeks from 1 January
    of `first_test_year` are scored; labels are read from data as known on `label_as_of` (they
    may look past `grid_end` only in training); cards are computed on each of `samples` (name ->
    first and last ISO date). `frozen_fit`: one fit before `first_test_year`, applied to every
    later week; otherwise refitted each January (purged walk-forward).
    """

    name: str
    fit_start: date
    first_test_year: int
    grid_end: date
    label_as_of: date
    samples: Mapping[str, tuple[str, str]]
    frozen_fit: bool = False


TRAINING = Window(
    name="training",
    fit_start=date(1950, 1, 1),
    first_test_year=1970,
    grid_end=date(1999, 12, 31),
    # Prices and NBER dates as known on this date settle every 12-month window that starts by
    # 1999-12-31 (NBER dated the 2001 peak in November 2001).
    label_as_of=date(2003, 1, 31),
    samples={
        "training 1970-1999": ("1970-01-01", "1999-12-31"),
        "discovery 1970-1989": ("1970-01-01", "1989-12-31"),
        "replication 1990-1999": ("1990-01-01", "1999-12-31"),
    },
)
DRY_RUN = Window(
    name="dry run",
    fit_start=date(1950, 1, 1),
    first_test_year=1975,
    grid_end=date(1999, 12, 31),
    label_as_of=date(1999, 12, 31),  # no 2000 price is read: 1999's weeks stay open
    samples={"dry run 1975-1999": ("1975-01-01", "1999-12-31")},
    frozen_fit=True,
)


def holdout(as_of: date) -> Window:
    """Return the holdout window opened on `as_of`: frozen fit before 2000, weeks 2000 to
    `as_of` scored, labels as known on `as_of`."""
    if as_of < date(2001, 1, 1):
        raise ValueError(f"a holdout as of {as_of} would hold no settled week")
    return Window(
        name="holdout",
        fit_start=date(1950, 1, 1),
        first_test_year=2000,
        grid_end=as_of,
        label_as_of=as_of,
        samples={f"holdout 2000-{as_of.year}": ("2000-01-01", as_of.isoformat())},
        frozen_fit=True,
    )


def frozen_split(
    dates: pd.DatetimeIndex, first_test_year: int, horizon_months: int, embargo_weeks: int = 4
) -> list[Split]:
    """Return one split: test = every row from 1 January of `first_test_year`, train = every
    earlier row whose label ends more than `embargo_weeks` before that day ([] when either side
    is empty). The frozen fit of the holdout (spec/10 item 4)."""
    test = np.asarray(dates >= pd.Timestamp(first_test_year, 1, 1))
    if not test.any():
        return []
    train = purge_mask(dates, test, horizon_months, embargo_weeks) & ~test
    if not train.any():
        return []
    return [Split(f"frozen {first_test_year}", np.flatnonzero(train), np.flatnonzero(test))]


def splits(dates: pd.DatetimeIndex, window: Window, horizon_months: int) -> list[Split]:
    """Return the fit/score splits of `window` over `dates`: one frozen split, or one per
    calendar year from `first_test_year` (purged walk-forward, §10c.3)."""
    if window.frozen_fit:
        return frozen_split(dates, window.first_test_year, horizon_months)
    return purged_walk_forward(dates, window.first_test_year, horizon_months)
