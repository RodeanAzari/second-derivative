"""International versions of US indicators for the pooled discovery test (spec/10 §10c.3).

`config/international.yaml` pre-registers which indicators can be built the same way from the
discovery markets' monthly OECD data and from which series. Each version is the US indicator's
spec with only its inputs swapped (and a transform override where OECD publishes growth rates
instead of a level), so it keeps the pre-registered sign, threshold and minimum history.
"""

from pathlib import Path
from typing import Literal

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from second_derivative.errors import ConfigError
from second_derivative.indicators.schema import (
    Custom,
    IndicatorSpec,
    PrimaryTarget,
    SeriesRef,
    Source,
    Transform,
)
from second_derivative.validation.markets import MarketsConfig, load_markets

DEFAULT_PATH = Path("config/international.yaml")
LAG_DAYS = 50  # OECD MEI, as the share prices (`config/publication_lags.yaml`)
MAX_STALENESS_DAYS = 93  # three monthly release gaps (CLAUDE.md §5 default)
PLACEHOLDER = "{cc}"


class IntlIndicator(BaseModel):
    """One indicator's international version: markets and series templates ({cc} = code)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    markets: list[str] = Field(min_length=1)
    source: str
    minus: str | None = None
    others: list[str] = Field(default_factory=list)
    transform: Transform | None = None
    note: str = Field(min_length=1)

    @field_validator("source", "minus")
    @classmethod
    def _template(cls, v: str | None) -> str | None:
        if v is not None and PLACEHOLDER not in v:
            raise ValueError(f"series template must contain {PLACEHOLDER}")
        return v

    @field_validator("others")
    @classmethod
    def _templates(cls, v: list[str]) -> list[str]:
        if any(PLACEHOLDER not in s for s in v):
            raise ValueError(f"series templates must contain {PLACEHOLDER}")
        return v


class IntlConfig(BaseModel):
    """The whole file: the one score with an international label, and the indicators."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    score: Literal["correction_risk"]
    indicators: dict[str, IntlIndicator] = Field(min_length=1)


def load_international(
    path: Path = DEFAULT_PATH, markets: MarketsConfig | None = None
) -> IntlConfig:
    """Return the pre-registered international versions; a bad file, or one naming a market
    that is not a discovery market, raises `ConfigError`."""
    try:
        cfg = IntlConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, pydantic.ValidationError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    discovery = set((markets or load_markets()).discovery)
    for ind_id, ind in cfg.indicators.items():
        bad = sorted(set(ind.markets) - discovery)
        if bad:
            raise ConfigError(f"{path}: {ind_id}: not discovery markets: {bad}")
    return cfg


def _ref(template: str, cc: str) -> SeriesRef:
    return SeriesRef(provider="fred", series=template.replace(PLACEHOLDER, cc))


def market_version(us: IndicatorSpec, intl: IntlIndicator, cc: str) -> IndicatorSpec:
    """Return the spec of `us` built for market `cc`: OECD inputs, monthly, Correction Risk only
    with the US sign, everything else as pre-registered for the US."""
    if cc not in intl.markets:
        raise ConfigError(f"{us.id}: no international version for {cc}")
    if "correction_risk" not in us.feeds:
        raise ConfigError(f"{us.id}: does not feed correction_risk")
    transform = intl.transform or us.transform
    others = [_ref(t, cc) for t in intl.others]
    if isinstance(transform, Custom):
        transform = transform.model_copy(update={"others": others})
    elif others:
        raise ConfigError(f"{us.id}: second inputs need a custom transform")
    src = _ref(intl.source, cc)
    source = Source(
        provider="fred", series=src.series, frequency="monthly", vintages=True,
        publication_lag_days=LAG_DAYS, history_start=None,
        minus=_ref(intl.minus, cc) if intl.minus else None,
    )  # fmt: skip
    built = us.model_copy(
        update={
            "id": f"{us.id}_{cc.lower()}",
            "source": source,
            "transform": transform,
            "feeds": {"correction_risk": us.feeds["correction_risk"]},
            "primary_target": PrimaryTarget(
                score="correction_risk", horizon_months=12, statistic="auc"
            ),
            "max_staleness_days": MAX_STALENESS_DAYS,
        }
    )
    # model_copy skips validation: re-check the result against the schema.
    return IndicatorSpec.model_validate(built.model_dump())
