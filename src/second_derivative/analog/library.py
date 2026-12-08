"""Event library v1 (spec/09 "Event library", CLAUDE.md §13 phase 3 step 1).

Every 5%+ decline from a running high and every 10% zigzag leg, for the S&P 500 (from 1928) and
the Nasdaq Composite (from 1971), with each one's record: dates, depth, tier, durations, the
NBER recession flag, trigger tags entered with hindsight (`config/episode_tags.yaml`) and its
weekly history of the scores and category scores, read from the cached weekly outputs. Near
misses come from the Correction Risk score.

Episodes and tags are labels, so they may use data after their dates (§10 "labels may use future
data"). The weekly histories are the scores as known each week: the cache holds as-of outputs.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pandas as pd
import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from second_derivative.analog.events import (
    SWING_REVERSAL,
    Decline,
    declines_from_highs,
    swing_declines,
)
from second_derivative.errors import ConfigError, DataError

TAGS_PATH = Path("config/episode_tags.yaml")
MIN_DEPTH = 0.05
WEEKS_BEFORE_PEAK = 104
WEEKS_AFTER_TROUGH = 52
NEAR_MISS_WEEKS = 13
SCORES = ("correction_risk", "recession_risk", "bottoming", "rebound")
# Code and config the cached weekly score outputs depend on (`sd readouts` writes them to
# data/derived/scores/<commit>/): a change to any of them since that commit invalidates the cache.
SCORE_CACHE_INPUTS = (
    "src/second_derivative/scores",
    "src/second_derivative/indicators",
    "src/second_derivative/store",
    "src/second_derivative/conventions",
    "src/second_derivative/backtest/composite_report.py",
    "src/second_derivative/backtest/baselines.py",
    "config/indicators",
    "config/categories.yaml",
    "config/scores.yaml",
    "config/publication_lags.yaml",
)
# Trigger tags entered by hand (spec/09). "recession" is not entered: it is the NBER flag.
TriggerTag = Literal["rate_shock", "credit", "oil", "theme_bubble", "exogenous_shock", "policy"]
RECESSION_TAG = "recession"
Kind = Literal["episode", "leg"]
IndexId = Literal["spx", "ixic"]


@dataclass(frozen=True)
class Episode:
    """One decline in the library: a primary episode (from a running high) or a zigzag leg.

    `recession` is True when an NBER recession month falls between the peak's month and the
    trough. `id` is stable: index, kind and peak date (a leg's peak can equal its episode's).
    `index` is "spx" or "ixic" for the market library, a sector id for a sector's (phase 3b
    step 7).
    """

    index: str
    kind: Kind
    decline: Decline
    recession: bool

    @property
    def id(self) -> str:
        """Return the episode's id, e.g. `spx-1987-08-25` or `spx-leg-1987-10-21`."""
        middle = "-leg" if self.kind == "leg" else ""
        return f"{self.index}{middle}-{self.decline.peak:%Y-%m-%d}"


def in_recession(d: Decline, usrec: pd.Series) -> bool:
    """Return True if any NBER recession month (USREC = 1) lies from the peak's month to the
    trough."""
    months = usrec.loc[d.peak.to_period("M").start_time : d.trough]
    return bool((months == 1.0).any())


def build_episodes(index: IndexId, closes: pd.Series, usrec: pd.Series) -> list[Episode]:
    """Return every primary episode of `MIN_DEPTH` or more and every zigzag leg that is not
    itself a primary episode, ordered by peak date (an episode before its first leg)."""
    primary = declines_from_highs(closes, MIN_DEPTH)
    keys = {(d.peak, d.trough) for d in primary}
    legs = [x for x in swing_declines(closes, SWING_REVERSAL) if (x.peak, x.trough) not in keys]
    out = [Episode(index, "episode", d, in_recession(d, usrec)) for d in primary]
    out += [Episode(index, "leg", d, in_recession(d, usrec)) for d in legs]
    out.sort(key=lambda e: (e.decline.peak, e.kind != "episode", e.decline.trough))
    ids = [e.id for e in out]
    if len(set(ids)) != len(ids):
        raise DataError(f"{index}: two episodes share an id")
    return out


# ---- trigger tags (config/episode_tags.yaml)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TagEntry(_Strict):
    tag: TriggerTag
    source_url: HttpUrl
    source_title: str = Field(min_length=1)
    note: str = Field(min_length=1)


class EpisodeTags(_Strict):
    index: IndexId
    kind: Kind
    peak: date
    trough: date
    tags: tuple[TagEntry, ...]
    note: str = ""


class TagsFile(_Strict):
    entered_at: date
    entered_by: str = Field(min_length=1)
    hindsight: Literal[True]
    episodes: tuple[EpisodeTags, ...]


def load_tags(episodes: Sequence[Episode], path: Path = TAGS_PATH) -> dict[str, EpisodeTags]:
    """Return the tag entries keyed by episode id. Every entry must name an episode of the
    library by index, kind, peak and trough; a tag may appear once per episode."""
    try:
        cfg = TagsFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, pydantic.ValidationError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    by_key = {
        (e.index, e.kind, e.decline.peak.date(), e.decline.trough.date()): e.id for e in episodes
    }
    out: dict[str, EpisodeTags] = {}
    for entry in cfg.episodes:
        key = (entry.index, entry.kind, entry.peak, entry.trough)
        if key not in by_key:
            raise ConfigError(f"{path}: no {entry.index} {entry.kind} {entry.peak}..{entry.trough}")
        eid = by_key[key]
        if eid in out:
            raise ConfigError(f"{path}: {eid} is listed twice")
        names = [t.tag for t in entry.tags]
        if len(set(names)) != len(names):
            raise ConfigError(f"{path}: {eid} repeats a tag")
        out[eid] = entry
    return out


def tag_names(e: Episode, tags: Mapping[str, EpisodeTags]) -> list[str]:
    """Return the episode's trigger tags, most important first, then `recession` if flagged.
    Empty when the episode has no entry and no recession."""
    entry = tags.get(e.id)
    names: list[str] = [t.tag for t in entry.tags] if entry else []
    return [*names, RECESSION_TAG] if e.recession else names


# ---- weekly histories from the cached as-of outputs


def read_score_cache(cache_dir: Path, scores: Sequence[str] = SCORES) -> pd.DataFrame:
    """Return the weekly published scores and category scores of `scores` from the cache, one
    column per score (`correction_risk`) and per score's category (`correction_risk.credit`).
    Each value is the score as known that week (0-100)."""
    frames = []
    for score in scores:
        path = cache_dir / f"{score}.parquet"
        if not path.exists():
            raise DataError(f"{path} missing: run `uv run sd readouts`")
        raw = duckdb.read_parquet(str(path)).df().set_index("week")
        cats = [c for c in raw.columns if c.startswith("cat:")]
        part = raw[["score", *cats]].astype("float64")
        part.columns = [score, *(f"{score}.{c.removeprefix('cat:')}" for c in cats)]
        frames.append(part)
    out: pd.DataFrame = pd.concat(frames, axis=1)
    out.index = pd.DatetimeIndex(out.index).as_unit("s")
    out.index.name = None
    return out


def weekly_history(e: Episode, grid: pd.DatetimeIndex, values: pd.DataFrame) -> pd.DataFrame:
    """Return the episode's weekly history: the grid weeks from `WEEKS_BEFORE_PEAK` before the
    peak's week to `WEEKS_AFTER_TROUGH` after the trough's week (cut at the grid's ends), with
    `weeks_from_peak`, `weeks_from_trough` and every column of `values` (NaN where the cache has
    no value). A date's week is the first grid date on or after it."""
    ip = _week_pos(grid, e.decline.peak)
    it = _week_pos(grid, e.decline.trough)
    lo, hi = max(ip - WEEKS_BEFORE_PEAK, 0), min(it + WEEKS_AFTER_TROUGH, len(grid) - 1)
    pos = np.arange(lo, hi + 1)
    weeks = grid[pos]
    head = pd.DataFrame(
        {"weeks_from_peak": pos - ip, "weeks_from_trough": pos - it}, index=weeks, dtype="int64"
    )
    out: pd.DataFrame = pd.concat([head, values.reindex(weeks)], axis=1)
    return out


def _week_pos(grid: pd.DatetimeIndex, day: pd.Timestamp) -> int:
    i = int(grid.searchsorted(day, side="left"))
    if i >= len(grid):
        raise DataError(f"{day:%Y-%m-%d} is after the last grid week")
    return i


# ---- near misses


@dataclass(frozen=True)
class WarningRun:
    """A run of consecutive weeks with Correction Risk at or above the cut-off.

    `outcome`: "near_miss" when no week of the run was followed by a 10% decline within 12
    months (every week's Correction Risk label is 0), "followed" when at least one was, and
    "open" when some label is not known yet and none is positive.
    """

    start: pd.Timestamp
    end: pd.Timestamp
    weeks: int
    peak_score: float
    outcome: Literal["near_miss", "followed", "open"]


def warning_runs(
    score: pd.Series, label: pd.Series, cutoff: float, min_weeks: int = NEAR_MISS_WEEKS
) -> list[WarningRun]:
    """Return every run of at least `min_weeks` consecutive weeks with `score` >= `cutoff`.

    A missing score ends a run. `label` is the 12-month Correction Risk label on the same weeks
    (1, 0, or NaN while unknown)."""
    s = score.to_numpy(dtype="float64")
    hot = ~np.isnan(s) & (s >= cutoff)
    lab = label.reindex(score.index).to_numpy(dtype="float64")
    out: list[WarningRun] = []
    i = 0
    while i < len(hot):
        if not hot[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(hot) and hot[j + 1]:
            j += 1
        if j - i + 1 >= min_weeks:
            seg = lab[i : j + 1]
            outcome: Literal["near_miss", "followed", "open"]
            if (seg == 1.0).any():
                outcome = "followed"
            elif np.isnan(seg).any():
                outcome = "open"
            else:
                outcome = "near_miss"
            out.append(
                WarningRun(
                    pd.Timestamp(score.index[i]), pd.Timestamp(score.index[j]), j - i + 1,
                    float(s[i : j + 1].max()), outcome,
                )
            )  # fmt: skip
        i = j + 1
    return out
