"""The category table (`config/categories.yaml`, spec/07 §7) and how each score is displayed
(`config/scores.yaml`). A bad file raises `ConfigError` with the file and the reason."""

from pathlib import Path
from typing import Literal, TypeVar

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from second_derivative.errors import ConfigError
from second_derivative.indicators.schema import CATEGORIES, Category, IndicatorSpec

CATEGORIES_PATH = Path("config/categories.yaml")
SCORES_PATH = Path("config/scores.yaml")
WEIGHTED_SCORES = ("correction_risk", "recession_risk", "bottoming", "rebound")
PERCENTILE_SCORES = WEIGHTED_SCORES  # each has its own composite; Bear Risk uses Correction's
M = TypeVar("M", bound=BaseModel)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CategoryRow(_Strict):
    role: Literal["vulnerability", "trigger", "confirmation"]
    weights: dict[str, float]

    @model_validator(mode="after")
    def _known_scores(self) -> "CategoryRow":
        if set(self.weights) != set(WEIGHTED_SCORES):
            raise ValueError(f"weights must name exactly {WEIGHTED_SCORES}")
        return self


class CategoryTable(_Strict):
    """Every category's role and prior weight (%) per score; each score's weights sum to 100."""

    categories: dict[Category, CategoryRow]

    @model_validator(mode="after")
    def _complete(self) -> "CategoryTable":
        if set(self.categories) != set(CATEGORIES):
            raise ValueError(f"categories must be exactly {CATEGORIES}")
        for score in WEIGHTED_SCORES:
            ws = [row.weights[score] for row in self.categories.values()]
            if any(w < 0 for w in ws):
                raise ValueError(f"{score}: weights must be >= 0")
            if abs(sum(ws) - 100.0) > 1e-9:
                raise ValueError(f"{score}: weights must sum to 100")
        return self

    def weights(self, score: str) -> dict[str, float]:
        """Return the prior weight (%) of each category for `score` (Bear Risk: Correction's)."""
        key = "correction_risk" if score == "bear_risk" else score
        if key not in WEIGHTED_SCORES:
            raise ConfigError(f"no category weights for score {score}")
        return {c: row.weights[key] for c, row in self.categories.items()}


class PercentileDisplay(_Strict):
    display: Literal["percentile"]
    min_rank_weeks: int = Field(gt=0)
    members: tuple[str, ...] = Field(min_length=1)
    # Members graded A or B in the scorecards: the §7 grade-weighted version the walk-forward
    # tests for a probability display (owner decision 2026-11-25). Empty: no such version.
    graded: tuple[str, ...] = ()


class BaseRateDisplay(_Strict):
    display: Literal["base_rate"]
    rank_from: str


class Readouts(_Strict):
    fragile_cutoff_pct: float = Field(gt=0, lt=100)


class ScoresConfig(_Strict):
    correction_risk: PercentileDisplay
    bear_risk: BaseRateDisplay
    recession_risk: PercentileDisplay
    bottoming: PercentileDisplay
    rebound: PercentileDisplay
    readouts: Readouts

    def display(self, score: str) -> PercentileDisplay:
        """Return the percentile display of one of `PERCENTILE_SCORES`."""
        if score not in PERCENTILE_SCORES:
            raise ConfigError(f"{score} has no percentile display of its own")
        out: PercentileDisplay = getattr(self, score)
        return out


def _load(path: Path, model: type[M]) -> M:
    try:
        return model.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, pydantic.ValidationError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_categories(path: Path = CATEGORIES_PATH) -> CategoryTable:
    """Return the validated category table."""
    return _load(path, CategoryTable)


def load_scores(
    specs: dict[str, IndicatorSpec],
    table: CategoryTable,
    path: Path = SCORES_PATH,
) -> ScoresConfig:
    """Return the validated display config. Every member of a score must exist, feed that
    score, not be a control and sit in a category with a weight for it; `graded` members must
    be members."""
    cfg = _load(path, ScoresConfig)
    for score in PERCENTILE_SCORES:
        d = cfg.display(score)
        weights = table.weights(score)
        if len(set(d.members)) != len(d.members):
            raise ConfigError(f"{path}: {score}.members has duplicates")
        for m in d.members:
            spec = specs.get(m)
            if spec is None or score not in spec.feeds:
                raise ConfigError(f"{path}: {m} is not an indicator that feeds {score}")
            if spec.tier == "N":
                raise ConfigError(f"{path}: {m} is a negative control and never feeds a score")
            if weights[spec.category] <= 0:
                raise ConfigError(f"{path}: {m}: category {spec.category} has no {score} weight")
        extra = sorted(set(d.graded) - set(d.members))
        if extra:
            raise ConfigError(f"{path}: {score}.graded {extra} are not members")
    if cfg.bear_risk.rank_from != "correction_risk":
        raise ConfigError(f"{path}: bear_risk.rank_from must be correction_risk")
    return cfg
