"""Sector scores (spec/09b; phase 3b step 5): each sector's six scores as percentile composites.

A sector score is the market composite (`scores.composite.build`) run over three layers:
- **market:** the market category scores (0-100, as each week's cached market composite has
  them), each entered with the sector's fixed sign from `market_exposures` (0 = left out).
  Sector Correction, Relative Risk and both Opportunity scores read the market Correction Risk
  composite's categories; Bottoming and Rebound read the market Bottoming and Rebound
  composites'. Inside the layer the categories carry their §7 prior weights for that market
  score, rescaled to the layer's weight.
- **generic** and **specific:** the sector indicators that are members of the score
  (`config/sector_scores.yaml`) and have a sign for this sector, averaged within their category,
  the categories equally weighted within the layer.
Layer prior weights 40/30/30. A layer with no member for a sector's score (e.g. no sector-specific
indicator tests Relative Risk) keeps its weight in the denominator: it counts as missing
coverage (§5), as a category with no member does in the market composite. Nothing is fitted.

Every input is as known on each week (cached market outputs, sector features read as of each
date), so every output on a week uses only data known then.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field

from second_derivative.errors import ConfigError, DataError
from second_derivative.indicators.schema import IndicatorSpec, SectorScore
from second_derivative.scores.composite import Composite, Member, build, rank
from second_derivative.sectors.registry import SectorConfig

CONFIG_PATH = Path("config/sector_scores.yaml")
Layer = Literal["market", "generic", "specific"]
LAYERS: tuple[Layer, ...] = ("market", "generic", "specific")
# The market composite whose category scores feed each sector score's market layer.
MARKET_SOURCE: dict[str, str] = {
    "sector_correction_risk": "correction_risk",
    "sector_relative_risk": "correction_risk",
    "sector_relative_opportunity": "correction_risk",
    "sector_long_run_opportunity": "correction_risk",
    "sector_bottoming": "bottoming",
    "sector_rebound": "rebound",
}
_SCOPE_LAYER: dict[str, Layer] = {"sector_generic": "generic", "sector_specific": "specific"}
# A layer with no member for a sector's score: a weight-only placeholder (no column).
_EMPTY = "empty"


class SectorScoresConfig(BaseModel):
    """`config/sector_scores.yaml`: display rule, layer prior weights (%), members per score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    display: Literal["percentile"]
    min_rank_weeks: int = Field(ge=1)
    layer_weights: dict[Layer, float]
    members: dict[SectorScore, tuple[str, ...]]

    @pydantic.model_validator(mode="after")
    def _check(self) -> "SectorScoresConfig":
        if set(self.layer_weights) != set(LAYERS) or any(
            w <= 0 for w in self.layer_weights.values()
        ):
            raise ValueError(f"layer_weights must give each of {LAYERS} a weight above 0")
        if set(self.members) != set(MARKET_SOURCE):
            raise ValueError(f"members must list exactly {sorted(MARKET_SOURCE)}")
        for score, ids in self.members.items():
            if len(set(ids)) != len(ids):
                raise ValueError(f"members.{score}: an indicator is listed twice")
        return self


def load_config(specs: Mapping[str, IndicatorSpec], path: Path = CONFIG_PATH) -> SectorScoresConfig:
    """Return the sector scores config; every member must be a sector indicator with a sign for
    its score in some sector (`ConfigError` naming the file otherwise)."""
    try:
        cfg = SectorScoresConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read: {exc}") from exc
    except (yaml.YAMLError, pydantic.ValidationError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    for score, ids in cfg.members.items():
        for i in ids:
            spec = specs.get(i)
            if spec is None or spec.scope not in _SCOPE_LAYER:
                raise ConfigError(f"{path}: {i} is not a sector indicator")
            if not any(score in signs for signs in spec.sector_feeds.values()):
                raise ConfigError(f"{path}: {i} has no sign for {score}")
    return cfg


@dataclass(frozen=True)
class Design:
    """One sector score's members (ids as the input columns) and category prior weights (%).
    Market members are `market:<category>`; categories are `<layer>:<category>`."""

    members: tuple[Member, ...]
    weights: dict[str, float]


def design(
    sector: SectorConfig,
    score: SectorScore,
    cfg: SectorScoresConfig,
    specs: Mapping[str, IndicatorSpec],
    market_categories: Sequence[str],
    market_priors: Mapping[str, float],
    available: Sequence[str],
) -> Design:
    """Return the members and weights of `sector`'s `score`.

    `market_categories`: the categories the market composite has (columns of its cache);
    `market_priors`: their §7 weights for the market score; `available`: the sector indicators
    with a feature for this sector (one with no usable data is left out, as a stale indicator
    is: the layer's weight stays and coverage shows the gap)."""
    given = sector.market_exposures.get(score)
    if given is None:
        raise ConfigError(f"{sector.id}: no market_exposures for {score}")
    exposures: dict[str, int] = {str(c): int(v) for c, v in given.items()}
    unknown = sorted(set(market_categories) - set(exposures))
    if unknown:
        raise ConfigError(f"{sector.id}: {score}: no exposure sign for market {unknown}")
    members: list[Member] = []
    weights: dict[str, float] = {}
    # Market layer: §7 priors over the categories that enter, rescaled to the layer's weight.
    market = [c for c in sorted(market_categories) if exposures[c] != 0]
    prior = sum(market_priors[c] for c in market)
    if prior <= 0:
        raise ConfigError(f"{sector.id}: {score}: no market category with a prior weight")
    for c in market:
        if market_priors[c] > 0:
            members.append(Member(f"market:{c}", f"market:{c}", int(exposures[c])))
            weights[f"market:{c}"] = cfg.layer_weights["market"] * market_priors[c] / prior
    # Generic and specific layers: categories equally weighted inside the layer.
    for layer in ("generic", "specific"):
        planned = [
            specs[i]
            for i in cfg.members[score]
            if _SCOPE_LAYER[specs[i].scope] == layer
            and score in specs[i].sector_feeds.get(sector.id, {})
        ]
        cats = sorted({s.category for s in planned})
        if not cats:
            weights[f"{layer}:{_EMPTY}"] = cfg.layer_weights[layer]
            continue
        for c in cats:
            weights[f"{layer}:{c}"] = cfg.layer_weights[layer] / len(cats)
        for s in planned:
            if s.id in available:
                sign = s.sector_feeds[sector.id][score]
                members.append(Member(s.id, f"{layer}:{s.category}", int(sign)))
    return Design(tuple(members), weights)


@dataclass(frozen=True)
class SectorRun:
    """One sector score's weekly outputs: the published score (percentile), the composite and
    the oriented inputs' percentiles (`pct`, one column per member)."""

    sector: str
    score: str
    members: tuple[Member, ...]
    weights: dict[str, float]
    pct: pd.DataFrame
    comp: Composite
    published: pd.Series


def run(d: Design, pct: pd.DataFrame, min_rank_weeks: int, sector: str, score: str) -> SectorRun:
    """Return the sector score from each member's weekly input (0-100, 100 = high value of the
    input, NaN where unknown or stale; one column per member id)."""
    cols = [m.id for m in d.members]
    if not cols:
        raise DataError(f"{sector}: {score}: no input")
    comp = build(pct[cols], d.members, d.weights)
    return SectorRun(sector, score, d.members, d.weights, pct[cols], comp,
                     rank(comp.raw, min_rank_weeks))  # fmt: skip


def market_inputs(cache: pd.DataFrame, source: str) -> pd.DataFrame:
    """Return the market composite `source`'s weekly category scores from the read cache
    (`analog.library.read_score_cache` columns `<score>.<category>`) as `market:<category>`."""
    prefix = f"{source}."
    cols = [c for c in cache.columns if c.startswith(prefix)]
    if not cols:
        raise DataError(f"no category scores for {source} in the market cache")
    out = cache[cols].rename(columns=lambda c: f"market:{c.removeprefix(prefix)}")
    return out.astype("float64")


# ---- the cache of weekly outputs (CLAUDE.md §5, §15.6)


def save(r: SectorRun, path: Path) -> None:
    """Write a sector score's weekly outputs to one Parquet file (temporary file first)."""
    frame = pd.concat(
        [
            r.published.rename("score"),
            r.comp.raw.rename("raw"),
            r.comp.coverage.rename("coverage"),
            r.pct.add_prefix("pct:"),
            r.comp.parts.add_prefix("part:"),
            r.comp.categories.add_prefix("cat:"),
        ],
        axis=1,
    ).astype("float64")
    frame.index = pd.DatetimeIndex(frame.index)
    frame.index.name = "week"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    duckdb.from_df(frame.reset_index()).write_parquet(str(tmp))
    tmp.replace(path)


def load(path: Path, d: Design, sector: str, score: str) -> SectorRun:
    """Read a sector score's outputs back; the members must match the file's columns."""
    frame = duckdb.read_parquet(str(path)).df().set_index("week")
    frame.index = pd.DatetimeIndex(frame.index).as_unit("s")
    frame.index.name = None
    ids = [m.id for m in d.members]
    have = [c.removeprefix("pct:") for c in frame.columns if c.startswith("pct:")]
    if have != ids:
        raise DataError(f"{path}: cached members {have} differ from {ids}")

    def cols(prefix: str) -> pd.DataFrame:
        sub: pd.DataFrame = frame[[c for c in frame.columns if c.startswith(prefix)]]
        return sub.rename(columns=lambda c: str(c).removeprefix(prefix))

    comp = Composite(frame["raw"].rename(None), frame["coverage"].rename(None), cols("part:"),
                     cols("cat:"))  # fmt: skip
    return SectorRun(sector, score, d.members, d.weights, cols("pct:"), comp,
                     frame["score"].rename(None))  # fmt: skip
