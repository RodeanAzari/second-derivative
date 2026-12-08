"""Sector analogs, shown as history (spec/09b "Sector analogs", CLAUDE.md §13 phase 3b step 7).

The market's snapshot and trendline matching (`snapshot.py`, `trendline.py`, `forecast.py`) run
on one sector's cached weekly scores against that sector's own past declines. Not tested for
skill: the market version failed its gate (`reports/phase3_gate.md`) and sector Correction Risk
failed the phase-3b gate (`reports/phase3b_gate.md`), so the matches are shown as history beside
the equal-weight benchmark and never as a forecast (owner, 2026-12-01 and 2026-12-08).

Choices (spec/decisions.md 2026-12-08):
- **Trendline:** the paths of the sector's six published scores (0-100 percentiles).
- **Snapshot:** the category scores of the six sector scores (`<score>.<layer>:<category>`), as
  the market matches on its category scores. A category that is the same series as an earlier
  one, or its mirror (100 - x), by construction (the same members with the same signs, or every
  sign flipped; market categories read from the same market composite) is left out, as the
  market leaves out `rebound.credit`: a duplicate counts one input twice.
- **Episodes:** the sector's declines of T_s/2 or more from a running high in its total-return
  index (the step-1 rule, spx-reference T_s), once recovered; known and usable by the market's
  rules (`snapshot.usable_from`). No zigzag legs and no trigger tags.
- **Near misses:** runs of 13+ weeks with sector Correction Risk at or above the frozen fragile
  cut-off and no fall of T_s within 12 months (the sector Correction Risk label).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from second_derivative.analog.events import declines_from_highs
from second_derivative.analog.library import Episode, in_recession
from second_derivative.analog.snapshot import usable_from, window_weeks
from second_derivative.errors import DataError
from second_derivative.sectors.scores import MARKET_SOURCE, Design

SECTOR_SCORES: tuple[str, ...] = (
    "sector_correction_risk",
    "sector_relative_risk",
    "sector_bottoming",
    "sector_rebound",
    "sector_relative_opportunity",
    "sector_long_run_opportunity",
)
# Market category scores that are one series in the market cache (spec/decisions.md
# 2026-11-30: `rebound.credit` has the same indicators and signs as `bottoming.credit`).
SAME_MARKET_SERIES: dict[tuple[str, str], tuple[str, str]] = {
    ("rebound", "credit"): ("bottoming", "credit")
}
_TOL = 1e-9

NO_SKILL = (
    "No forecast skill claimed: sector analogs are not tested for skill. The market version did "
    "worse than weighting every past episode week equally (reports/phase3_gate.md), and sector "
    "Correction Risk failed its gate in every sector (reports/phase3b_gate.md). Shown as "
    "history, not as a prediction."
)


def read_sector_cache(folder: Path, sector: str) -> pd.DataFrame:
    """Return one sector's cached weekly outputs (`sd sector-scores`): each score's published
    value (0-100) under its id and each category score as `<score>.<layer>:<category>`, indexed
    by week. Every value is as known that week (the cache holds as-of outputs)."""
    parts = []
    for score in SECTOR_SCORES:
        path = folder / f"{sector}__{score}.parquet"
        if not path.is_file():
            raise DataError(f"{path}: not in the sector score cache")
        frame = duckdb.read_parquet(str(path)).df().set_index("week")
        frame.index = pd.DatetimeIndex(frame.index).as_unit("s")
        cats = [c for c in frame.columns if c.startswith("cat:")]
        part = frame[["score", *cats]].rename(
            columns=lambda c, s=score: s if c == "score" else f"{s}.{c.removeprefix('cat:')}"
        )
        parts.append(part)
    out: pd.DataFrame = pd.concat(parts, axis=1).astype("float64")
    out.index.name = None
    return out


def _member_key(score: str, member_id: str) -> tuple[str, str]:
    """Return what a member reads: (market source, category) for a market-layer member, else
    ("sector", indicator id)."""
    if member_id.startswith("market:"):
        key = (MARKET_SOURCE[score], member_id.removeprefix("market:"))
        return SAME_MARKET_SERIES.get(key, key)
    return ("sector", member_id)


def snapshot_features(designs: Mapping[str, Design]) -> tuple[tuple[str, ...], dict[str, str]]:
    """Return the snapshot features (`<score>.<category>`, in `SECTOR_SCORES` then category
    order) and, for each one left out, the kept feature it equals or mirrors.

    A category score is the mean of its members' oriented inputs, so two categories with the
    same members and signs are one series, and with every sign flipped one is 100 minus the
    other. Decided from the designs (config), never from data."""
    kept: dict[frozenset[tuple[tuple[str, str], int]], str] = {}
    out: list[str] = []
    dropped: dict[str, str] = {}
    for score in SECTOR_SCORES:
        d = designs[score]
        by_cat: dict[str, set[tuple[tuple[str, str], int]]] = {}
        for m in d.members:
            by_cat.setdefault(m.category, set()).add((_member_key(score, m.id), m.sign))
        for cat in sorted(by_cat):
            name = f"{score}.{cat}"
            key = frozenset(by_cat[cat])
            mirror = frozenset((k, -s) for k, s in key)
            twin = kept.get(key) or kept.get(mirror)
            if twin is not None:
                dropped[name] = twin
                continue
            kept[key] = name
            out.append(name)
    return tuple(out), dropped


def check_duplicates(panel: pd.DataFrame, dropped: Mapping[str, str]) -> None:
    """Raise `DataError` unless every dropped feature equals its twin, or 100 minus it, on every
    week both have a value (a check of `snapshot_features` against the cache)."""
    for name, twin in dropped.items():
        a = panel[name].to_numpy(dtype="float64")
        b = panel[twin].to_numpy(dtype="float64")
        both = np.isfinite(a) & np.isfinite(b)
        same = np.allclose(a[both], b[both], atol=_TOL, rtol=0.0)
        mirror = np.allclose(a[both], 100.0 - b[both], atol=_TOL, rtol=0.0)
        if not (same or mirror) or (np.isfinite(a) != np.isfinite(b)).any():
            raise DataError(f"{name} is not the same series as {twin}")


def known_sector_episodes(
    sector: str,
    levels: pd.Series,
    usrec: pd.Series,
    as_of: pd.Timestamp,
    grid: pd.DatetimeIndex,
    min_depth: float,
) -> list[Episode]:
    """Return the sector's declines of `min_depth` or more from a running high that can be
    matched as of `as_of`: built from the levels up to `as_of` only, recovered, and with
    `usable_from` on or before `as_of`; ordered by peak. A decline whose weekly window starts
    before the sector's first level is left out: what followed its early weeks cannot be read.
    `levels` is the sector's total-return index as known on `as_of`."""
    if not 0.0 < min_depth < 1.0:
        raise DataError("min_depth must be a fraction between 0 and 1")
    known = levels.loc[:as_of]
    if known.empty:
        raise DataError(f"{sector}: no levels as of {as_of:%Y-%m-%d}")
    eps = [
        Episode(sector, "episode", d, in_recession(d, usrec))
        for d in declines_from_highs(known, min_depth)
        if d.recovery is not None
    ]
    first = known.index[0]
    return [
        e
        for e in eps
        if window_weeks(e, grid).index[0] >= first
        and (u := usable_from(e, known, grid)) is not None
        and u <= as_of
    ]


def weekly_label(daily: pd.Series, weeks: pd.DatetimeIndex) -> pd.Series:
    """Return the daily label read on each week: the value on the last day on or before it."""
    # By position, not by value: a NaN (label window still open) is never filled from earlier.
    out = daily.reindex(weeks, method="ffill")
    return out.astype("float64")


def no_tags(episodes: Sequence[Episode]) -> dict[str, list[str]]:
    """Return an empty tag list per episode: sector declines carry no trigger tags."""
    return {e.id: [] for e in episodes}
