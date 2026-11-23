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
    "goyal", "barnichon", "ritter", "frbsf", "fed_fci",
]  # fmt: skip
Frequency = Literal["daily", "weekly", "monthly", "quarterly", "annual"]
SOURCES: tuple[Source, ...] = (
    "fred", "yahoo", "cboe", "shiller", "fed_ebp", "french", "finra",
    "iacoviello", "epu", "philly_fed", "ludvigson", "fed_gsw", "gfz",
    "goyal", "barnichon", "ritter", "frbsf", "fed_fci",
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
