"""The indicator YAML schema (CLAUDE.md §6), as pydantic models. A file that does not match
stops the run with the file, field and reason."""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CATEGORIES = (
    "credit",
    "liquidity",
    "monetary",
    "valuation",
    "earnings",
    "leverage",
    "breadth",
    "sentiment",
    "theme",
    "macro",
    "consumer_global",
    "insiders",
)
Category = Literal[
    "credit",
    "liquidity",
    "monetary",
    "valuation",
    "earnings",
    "leverage",
    "breadth",
    "sentiment",
    "theme",
    "macro",
    "consumer_global",
    "insiders",
]
Score = Literal["correction_risk", "bear_risk", "recession_risk", "bottoming", "rebound"]
SectorScore = Literal[
    "sector_correction_risk", "sector_relative_risk", "sector_bottoming", "sector_rebound"
]
Provider = Literal[
    "fred", "alfred", "fed_ebp", "shiller", "finra", "cftc", "aaii", "naaim", "ici", "french",
    "prices", "cboe", "sec", "manual", "iacoviello", "epu", "philly_fed", "ludvigson", "fed_gsw",
    "gfz", "goyal", "barnichon", "ritter", "frbsf", "fed_fci", "worldbank", "eia", "noaa", "dol",
    "bls", "oecd", "sports",
]  # fmt: skip
Sign = Literal[1, -1]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WindowSpec(_Strict):
    """Exactly one of `periods` (observations) or `days` (calendar days)."""

    periods: int | None = Field(default=None, ge=1)
    days: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _one(self) -> "WindowSpec":
        if (self.periods is None) == (self.days is None):
            raise ValueError("give exactly one of periods or days")
        return self


PANEL_SUFFIX = ":*"


class SeriesRef(_Strict):
    """A second input series (ratio, spread, excess_over). A series ending in ":*" is a panel:
    every series of that dataset, as one frame (custom transforms only)."""

    provider: Provider
    series: str = Field(min_length=1)

    @property
    def is_panel(self) -> bool:
        """Return True for a whole-dataset reference such as `49_Industry_Portfolios_daily:*`."""
        return self.series.endswith(PANEL_SUFFIX)


class Level(_Strict):
    type: Literal["level"]


class Change(_Strict):
    type: Literal["change", "pct_change"]
    window: WindowSpec


class Yoy(_Strict):
    type: Literal["yoy"]


class Distance(_Strict):
    type: Literal["distance_from_rolling_min", "distance_from_rolling_max"]
    window: WindowSpec
    ratio: bool = Field(description="true: x / extreme - 1; false: x - extreme (units)")


class Drawdown(_Strict):
    type: Literal["drawdown"]
    window: WindowSpec


class ZScore(_Strict):
    type: Literal["zscore_rolling"]
    window: WindowSpec


class AboveMa(_Strict):
    type: Literal["above_ma"]
    periods: int = Field(ge=2)


class MaCrossCount(_Strict):
    type: Literal["ma_cross_count"]
    periods: int = Field(ge=2)
    window: WindowSpec


class TwoSeries(_Strict):
    type: Literal["ratio", "spread"]
    other: SeriesRef


class ExcessOver(_Strict):
    type: Literal["excess_over"]
    other: SeriesRef
    window: WindowSpec


class Streak(_Strict):
    type: Literal["streak"]
    of: "Transform"
    negative: bool


class CountInWindow(_Strict):
    type: Literal["count_in_window"]
    of: "Transform"
    threshold: float
    above: bool
    window: WindowSpec


class Detrend(_Strict):
    type: Literal["detrend"]
    min_periods: int = Field(ge=2)


class Custom(_Strict):
    type: Literal["custom"]
    function: str = Field(min_length=1)
    params: dict[str, float | int | str | bool] = Field(default_factory=dict)
    others: list[SeriesRef] = Field(default_factory=list)


Transform = Annotated[
    Level | Change | Yoy | Distance | Drawdown | ZScore | AboveMa | MaCrossCount | TwoSeries
    | ExcessOver | Streak | CountInWindow | Detrend | Custom,
    Field(discriminator="type"),
]  # fmt: skip
Streak.model_rebuild()
CountInWindow.model_rebuild()


class Source(_Strict):
    provider: Provider
    series: str = Field(min_length=1)
    frequency: Literal["daily", "weekly", "monthly", "quarterly", "annual", "event"]
    vintages: bool
    publication_lag_days: int = Field(ge=0)
    history_start: date | None
    minus: SeriesRef | None = Field(
        default=None, description="input = series minus this one (aligned), before the transform"
    )


class Threshold(_Strict):
    name: str = Field(min_length=1)
    value: float
    unit: str = Field(min_length=1)
    above: bool = Field(description="true: flag when the value is at or above; false: at or below")
    note: str = ""


class PrimaryTarget(_Strict):
    score: Score
    horizon_months: int = Field(ge=1, le=24)
    statistic: Literal["auc", "brier", "ic", "detection_speed"]


class Combination(_Strict):
    form: Literal[
        "ratio", "spread", "zproduct", "and_quintile", "divergence", "conditional", "meta"
    ]
    components: list[str] = Field(min_length=2)
    rule: str = Field(min_length=1)


class IndicatorSpec(_Strict):
    """One indicator, as written in `config/indicators/<id>.yaml` before any test."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(min_length=1)
    category: Category
    source: Source
    transform: Transform
    scope: Literal["market", "sector_generic", "sector_specific"]
    sectors: list[str] = Field(default_factory=list)
    feeds: dict[Score, Sign] = Field(min_length=1)
    sector_feeds: dict[str, dict[SectorScore, Sign]] = Field(default_factory=dict)
    thresholds: list[Threshold] = Field(default_factory=list)
    phase_tags: list[Literal["top", "decline", "bottom", "recovery", "expansion"]] = Field(
        min_length=1
    )
    min_history_months: int = Field(ge=0)
    max_staleness_days: int = Field(ge=1)
    lookahead_risk: bool
    evidence: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    license_note: str = ""
    status: Literal["mvp", "phase2", "experimental", "paid", "control"]
    tier: Literal["A", "B", "C", "P", "M", "N"]  # N: negative control, never weighted
    family: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    combination: Combination | None = None
    primary_target: PrimaryTarget
    timing: Literal["leading", "coincident"]
    role: Literal["vulnerability", "trigger", "confirmation"] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "IndicatorSpec":
        if self.primary_target.score not in self.feeds:
            raise ValueError("primary_target.score must be one of the scores in feeds")
        if self.scope == "sector_specific" and not self.sectors:
            raise ValueError("a sector_specific indicator must list its sectors")
        if self.scope != "sector_specific" and self.sectors:
            raise ValueError("only sector_specific indicators list sectors")
        if (self.tier == "P") != (self.combination is not None):
            raise ValueError("tier P indicators, and only they, need a combination")
        if (self.tier == "N") != (self.status == "control"):
            raise ValueError("tier N (negative controls), and only it, has status control")
        if self.source.series.endswith(PANEL_SUFFIX) and (
            self.transform.type != "custom" or self.source.minus is not None
        ):
            raise ValueError("a panel source (series ending ':*') needs a custom transform")
        return self
