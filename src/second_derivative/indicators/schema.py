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
    "sector_correction_risk", "sector_relative_risk", "sector_bottoming", "sector_rebound",
    "sector_relative_opportunity", "sector_long_run_opportunity",
]  # fmt: skip
Provider = Literal[
    "fred", "alfred", "fed_ebp", "shiller", "finra", "cftc", "aaii", "naaim", "ici", "french",
    "prices", "cboe", "sec", "manual", "iacoviello", "epu", "philly_fed", "ludvigson", "fed_gsw",
    "gfz", "goyal", "barnichon", "ritter", "frbsf", "fed_fci", "worldbank", "eia", "noaa", "dol",
    "bls", "oecd", "sports", "wsts", "nahb", "sector",
]  # fmt: skip
# Provider `sector`: the sector's own total-return index (`total_return`) or the French market's
# (`market`), built from the Ken French files read with the 1-day proxy lag (spec/09b,
# spec/decisions.md 2026-12-01). Only sector-scope indicators read it. `relative_value`: the
# market's price-to-book over the sector's (annual). Batch 4b (2026-12-02), monthly from the same
# files: `dividend_yield` (the sector's trailing 12-month dividend yield minus the market's),
# `net_issuance` (12-month growth of the sector's market value beyond its price return, minus the
# market's), `firm_share` (the sector's share of all firms) and `market_value_share` (its share
# of the market's value).
SECTOR_SERIES = ("total_return", "market", "relative_value", "dividend_yield", "net_issuance",
                 "firm_share", "market_value_share")  # fmt: skip
Sign = Literal[1, -1]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _check_sector_series(provider: str, series: str) -> None:
    if provider == "sector" and series not in SECTOR_SERIES:
        raise ValueError(f"sector series must be one of {SECTOR_SERIES}, not {series!r}")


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

    @model_validator(mode="after")
    def _sector(self) -> "SeriesRef":
        _check_sector_series(self.provider, self.series)
        return self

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


class Splice(_Strict):
    """An older series read before the main one starts (a discontinued predecessor). `ratio`
    rescales it to the main series' level on the main series' first date (index levels);
    `level` joins the values as they are (rates, net percentages)."""

    provider: Provider
    series: str = Field(min_length=1)
    method: Literal["ratio", "level"]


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
    splice: Splice | None = Field(
        default=None, description="before the main series starts, this older one (Splice)"
    )

    @model_validator(mode="after")
    def _sector(self) -> "Source":
        _check_sector_series(self.provider, self.series)
        if self.splice is not None and (self.minus is not None or self.provider == "sector"):
            raise ValueError("splice needs a plain stored main series without minus")
        return self


class Threshold(_Strict):
    name: str = Field(min_length=1)
    value: float
    unit: str = Field(min_length=1)
    above: bool = Field(description="true: flag when the value is at or above; false: at or below")
    note: str = ""


class PrimaryTarget(_Strict):
    score: Score | SectorScore
    horizon_months: int = Field(ge=1, le=36)  # 36: Long-run Relative Opportunity (2026-12-02)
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
    feeds: dict[Score, Sign] = Field(default_factory=dict)
    sector_feeds: dict[str, dict[SectorScore, Sign]] = Field(default_factory=dict)
    thresholds: list[Threshold] = Field(default_factory=list)
    phase_tags: list[Literal["top", "decline", "bottom", "recovery", "expansion"]] = Field(
        min_length=1
    )
    min_history_months: int = Field(ge=0)
    max_staleness_days: int = Field(ge=1)
    # The value the indicator holds when it says nothing (0 for a flag that is off). Tests rank it
    # as a fixed 50 (`backtest.features.resting_rank`); needed when it fills much of the history.
    resting_value: float | None = None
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
        if self.scope == "market":
            if not self.feeds:
                raise ValueError("a market indicator needs feeds")
            if self.primary_target.score not in self.feeds:
                raise ValueError("primary_target.score must be one of the scores in feeds")
            if any(r.provider == "sector" for r in self.refs()):
                raise ValueError("only sector-scope indicators read the sector provider")
        else:
            # A sector indicator feeds sector scores only, with a sign per sector (checked
            # against config/sectors/ when loaded).
            if self.feeds:
                raise ValueError("a sector indicator feeds sector scores: use sector_feeds")
            if not self.sector_feeds:
                raise ValueError("a sector indicator needs sector_feeds")
            target = self.primary_target.score
            missing = [k for k, v in self.sector_feeds.items() if target not in v]
            if missing:
                raise ValueError(f"primary_target.score has no sign for sectors {missing}")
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

    def refs(self) -> list[SeriesRef]:
        """Return every series the indicator reads (source, minus, splice, transform inputs),
        the main source first; repeats possible."""
        refs = [SeriesRef(provider=self.source.provider, series=self.source.series)]
        if self.source.minus is not None:
            refs.append(self.source.minus)
        if self.source.splice is not None:
            refs.append(splice_ref(self.source.splice))
        return refs + transform_refs(self.transform)


def splice_ref(splice: Splice) -> SeriesRef:
    """Return the series a splice reads."""
    return SeriesRef(provider=splice.provider, series=splice.series)


def transform_refs(t: Transform) -> list[SeriesRef]:
    """Return the second inputs a transform reads (custom `others`, ratio/spread `other`)."""
    if isinstance(t, Custom):
        return list(t.others)
    if isinstance(t, Streak | CountInWindow):
        return transform_refs(t.of)
    if isinstance(t, TwoSeries | ExcessOver):
        return [t.other]
    return []
