"""Load `config/publication_lags.yaml`: the datasets to ingest and their publication lags."""

from pathlib import Path
from typing import Literal

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field

from second_derivative.errors import ConfigError

Source = Literal[
    "fred", "yahoo", "cboe", "shiller", "fed_ebp", "french", "finra",
    "iacoviello", "epu", "philly_fed", "ludvigson", "fed_gsw", "gfz",
    "goyal", "barnichon", "ritter", "frbsf", "fed_fci", "worldbank", "eia", "noaa", "dol",
    "bls", "oecd", "sports", "wsts", "nahb",
]  # fmt: skip
Frequency = Literal["daily", "weekly", "monthly", "quarterly", "annual"]
# How often the source publishes new values; "ended" = no longer updated (kept for history).
Release = Literal["daily", "weekly", "monthly", "quarterly", "annual", "ended"]
SOURCES: tuple[Source, ...] = (
    "fred", "yahoo", "cboe", "shiller", "fed_ebp", "french", "finra",
    "iacoviello", "epu", "philly_fed", "ludvigson", "fed_gsw", "gfz",
    "goyal", "barnichon", "ritter", "frbsf", "fed_fci", "worldbank", "eia", "noaa", "dol",
    "bls", "oecd", "sports", "wsts", "nahb",
)  # fmt: skip

DEFAULT_PATH = Path("config/publication_lags.yaml")


class DatasetConfig(BaseModel):
    """One dataset: a FRED series, a ticker, a Cboe index, a Shiller column, a French file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Source
    dataset: str = Field(min_length=1)
    frequency: Frequency
    lag_days: int = Field(ge=0)
    note: str = Field(min_length=1)
    # FRED only: a panel of series stored as `fred:<dataset>:<member>` (e.g. the 50 states'
    # coincident indexes), read together by an indicator's `<dataset>:*` input.
    members: tuple[str, ...] = ()
    # Daily only: "nyse" = one value per NYSE trading day; "every_day" = one per calendar day
    # (weather, the fed funds rate, geomagnetic activity), so weekends are not extra values.
    calendar: Literal["nyse", "every_day"] = "nyse"
    # How often the source publishes, when it differs from the data's frequency (Ken French's
    # daily files come out monthly) or the series has stopped ("ended"). Sets the health check's
    # age limit and which scheduled job downloads it; ended datasets are not scheduled.
    releases: Release | None = None
    # FRED only: a model index re-estimated over its history (NFCI, CFNAI, ...). Values for
    # periods before ALFRED coverage that ALFRED first holds later are then dated by that later
    # vintage, not treated as history published at the time (spec/decisions.md 2026-12-01).
    model_history: bool = False
    # The lag also applies when reading: a stored row without a vintage (dated by a lag, not by a
    # real release) counts from no earlier than 18:00 on period date + `lag_days`. Raising the
    # lag of an append-only store this way moves rows stamped under an older, shorter lag
    # without rewriting them (`store.asof`; spec/decisions.md 2026-12-19).
    lag_floor: bool = False

    @property
    def release(self) -> Release:
        """Return how often the source publishes (the data's frequency unless stated)."""
        return self.releases or self.frequency

    @pydantic.model_validator(mode="after")
    def _members(self) -> "DatasetConfig":
        if self.calendar == "every_day" and self.frequency != "daily":
            raise ValueError("calendar every_day is for daily datasets only")
        if self.members and self.source != "fred":
            raise ValueError("members are for FRED datasets only")
        if self.model_history and self.source != "fred":
            raise ValueError("model_history is for FRED datasets only")
        if len(set(self.members)) != len(self.members):
            raise ValueError("members listed twice")
        return self


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid")

    datasets: list[DatasetConfig]


def load_datasets(path: Path = DEFAULT_PATH) -> list[DatasetConfig]:
    """Return the configured datasets; a bad file raises `ConfigError` naming file and field."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        datasets = _File.model_validate(raw).datasets
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML: {exc}") from exc
    except pydantic.ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    keys = [(d.source, d.dataset) for d in datasets]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ConfigError(f"{path}: datasets listed twice: {duplicates}")
    return datasets


def lag_floors(path: Path = DEFAULT_PATH) -> dict[str, int]:
    """Return `source:dataset` -> lag in days for every dataset with `lag_floor` set."""
    return {f"{d.source}:{d.dataset}": d.lag_days for d in load_datasets(path) if d.lag_floor}
