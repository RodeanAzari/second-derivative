"""Staleness and coverage rules (CLAUDE.md §5 "Missing and stale data").

- An indicator's latest value is carried forward for up to `max_staleness_days`; beyond that it
  is dropped for that date. Age is counted from the first publication of the newest period, so a
  revision of an old period does not make a discontinued series look fresh.
- `coverage` is the share of prior weight that is present and fresh. Below 70% a score shows
  "reduced inputs"; below 50% it is not published for that date.
"""

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

import pandas as pd

from second_derivative.conventions.calendar import NEW_YORK, asof_cutoff
from second_derivative.errors import ConfigError, DataError

REDUCED_INPUTS_BELOW = 0.70
NOT_PUBLISHED_BELOW = 0.50
_TOLERANCE = 1e-12

CoverageStatus = Literal["full", "reduced_inputs", "not_published"]


@dataclass(frozen=True)
class LatestValue:
    """The value an indicator carries on an as-of date."""

    period_date: date
    value: float
    first_available_at: datetime
    age_days: int


def latest_value(
    observed: pd.DataFrame, as_of: date, max_staleness_days: int
) -> LatestValue | None:
    """Return the newest period's value as of `as_of`, or None if there is none or it is stale.

    `observed` is the frame returned by `store.asof.asof` for the same `as_of`. Age in calendar
    days = `as_of` minus the New York date on which the newest period was first published.
    """
    if max_staleness_days < 0:
        raise ConfigError(f"max_staleness_days must be >= 0, got {max_staleness_days}")
    if observed.empty:
        return None
    if observed["available_at"].max() > asof_cutoff(as_of):
        raise DataError(f"observations published after the {as_of} cutoff were passed in")
    newest = observed.sort_index().iloc[-1]
    first_available_at: datetime = newest["first_available_at"].to_pydatetime()
    age_days = (as_of - first_available_at.astimezone(NEW_YORK).date()).days
    if age_days > max_staleness_days:
        return None
    return LatestValue(
        period_date=observed.index[-1].date(),
        value=float(newest["value"]),
        first_available_at=first_available_at,
        age_days=age_days,
    )


def _check_weights(prior_weights: Mapping[str, float], present: Collection[str]) -> float:
    unknown = set(present) - set(prior_weights)
    if unknown:
        raise ConfigError(f"inputs without a prior weight: {sorted(unknown)}")
    for name, weight in prior_weights.items():
        if not math.isfinite(weight) or weight < 0:
            raise ConfigError(f"weight for {name!r} must be finite and >= 0, got {weight}")
    total = math.fsum(prior_weights.values())
    if total <= 0:
        raise ConfigError("prior weights sum to zero")
    return total


def coverage(prior_weights: Mapping[str, float], present: Collection[str]) -> float:
    """Return the share (0-1) of prior weight carried by the inputs in `present`."""
    total = _check_weights(prior_weights, present)
    return math.fsum(prior_weights[name] for name in set(present)) / total


def renormalise(prior_weights: Mapping[str, float], present: Collection[str]) -> dict[str, float]:
    """Return weights over `present` only, rescaled to sum to 1; empty if nothing carries weight."""
    _check_weights(prior_weights, present)
    kept = {name: prior_weights[name] for name in present}
    total = math.fsum(kept.values())
    if total <= 0:
        return {}
    return {name: weight / total for name, weight in kept.items()}


def coverage_status(share: float) -> CoverageStatus:
    """Return how a score with this coverage (0-1) is shown."""
    if not 0 <= share <= 1 + _TOLERANCE:
        raise ValueError(f"coverage must lie in [0, 1], got {share}")
    if share < NOT_PUBLISHED_BELOW - _TOLERANCE:
        return "not_published"
    if share < REDUCED_INPUTS_BELOW - _TOLERANCE:
        return "reduced_inputs"
    return "full"
