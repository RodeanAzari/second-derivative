"""The past weeks most like one week, and what followed them (spec/09): the steps `sd analog` and
the web app share. Shown as history, not as a forecast (spec/decisions.md 2026-12-01)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from second_derivative.analog import forecast as fc
from second_derivative.analog.gate import base_quantiles, episode_base_outcomes
from second_derivative.analog.library import Episode, EpisodeTags, tag_names
from second_derivative.analog.snapshot import known_episodes


@dataclass(frozen=True)
class Matches:
    """The matches as of one week. `forecast` is None when there is no close match; `differences`
    has one list per match (`forecast.differences`); `benchmark` holds the `forecast.QUANTILES`
    of the further decline (a fraction) over every week of the same episodes, equally weighted,
    or None when there is no candidate episode; `episodes` are those known as of the week."""

    forecast: fc.Forecast | None
    n_candidates: int
    differences: list[list[tuple[str, float]]]
    benchmark: np.ndarray | None
    episodes: Mapping[str, Episode]


def match_week(
    panel: pd.DataFrame,
    as_of: pd.Timestamp,
    spx: pd.Series,
    usrec: pd.Series,
    grid: pd.DatetimeIndex,
    tags: Mapping[str, EpisodeTags],
    near_miss_weeks: pd.DatetimeIndex,
    blend: float = fc.DEFAULT_BLEND,
    min_similarity: float = fc.DEFAULT_MIN_SIMILARITY,
) -> Matches:
    """Return the past S&P 500 weeks most like the grid week `as_of`. `panel` holds the weekly
    scores as known each week (`library.read_score_cache`), `spx` the daily closes; nothing after
    `as_of` is read from either. `usrec` and `tags` label episodes and may be of a later date."""
    spx, grid = spx.loc[:as_of], grid[grid <= as_of]
    episodes: Sequence[Episode] = known_episodes("spx", spx, usrec, as_of, grid)
    cands = fc.candidate_matches(panel, as_of, episodes, grid)
    forecast = fc.build_forecast(
        cands, episodes, {"spx": spx}, grid, blend, min_similarity,
        {e.id: tag_names(e, tags) for e in episodes}, near_miss_weeks,
    )  # fmt: skip
    diffs = fc.differences(panel, as_of, list(forecast.matches["week"])) if forecast else []
    in_cands = set(cands["episode"])
    pool = [e for e in episodes if e.id in in_cands]  # library order
    benchmark = base_quantiles(
        [e.id for e in pool], {e.id: episode_base_outcomes(e, spx, grid) for e in pool}
    )
    return Matches(
        forecast, len(cands), diffs, benchmark if np.isfinite(benchmark).all() else None,
        {e.id: e for e in episodes},
    )  # fmt: skip
