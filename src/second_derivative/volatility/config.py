"""Load `config/volatility.yaml`: windows, annualisation, range inputs and the model ladder."""

from datetime import date
from pathlib import Path
from typing import Literal

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field

from second_derivative.errors import ConfigError

DEFAULT_PATH = Path("config/volatility.yaml")

Sign = Literal["nonnegative", "nonpositive"]
# Features a regression rung may use (their definitions are in the YAML file's header).
FEATURES = (
    "har_1d",
    "har_5d",
    "har_22d",
    "lev_5d",
    "lev_22d",
    "log_implied_var",
    "fear",
    "crs_above_normal",
    "crs_slope_13w",
    "regime_stressed",
    "events_in_window",
)


class Rung(BaseModel):
    """One regression rung of the ladder (spec/20.3): its features and their fixed signs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    features: dict[str, Sign] = Field(min_length=1)
    max_fitted_parameters: int | None = Field(default=None, gt=0)

    @pydantic.field_validator("features")
    @classmethod
    def _known(cls, features: dict[str, Sign]) -> dict[str, Sign]:
        unknown = set(features) - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown features: {sorted(unknown)}")
        return features

    @property
    def n_parameters(self) -> int:
        """Return the fitted parameters: one per feature plus the intercept."""
        return len(self.features) + 1


class VolatilityConfig(BaseModel):
    """The whole file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    windows_calendar_days: tuple[int, ...] = Field(min_length=1)
    trading_days_per_year: int = Field(gt=0)
    range_inputs_from: date
    range_shown_calendar_days: tuple[int, ...]
    ewma_lambda: float = Field(gt=0.0, lt=1.0)
    ewma_seed_sessions: int = Field(gt=0)
    har_floor_share: float = Field(gt=0.0, lt=1.0)
    max_fitted_parameters: int = Field(gt=0)
    rungs: tuple[Rung, ...] = Field(min_length=1)

    @pydantic.field_validator("windows_calendar_days")
    @classmethod
    def _positive_unique(cls, days: tuple[int, ...]) -> tuple[int, ...]:
        if any(d < 1 for d in days) or len(set(days)) != len(days):
            raise ValueError("windows must be distinct positive numbers of calendar days")
        return days

    @pydantic.model_validator(mode="after")
    def _limits(self) -> "VolatilityConfig":
        ids = [r.id for r in self.rungs]
        if len(set(ids)) != len(ids):
            raise ValueError("rung ids must be unique")
        if not set(self.range_shown_calendar_days) <= set(self.windows_calendar_days):
            raise ValueError("range_shown_calendar_days must be among the windows")
        for rung in self.rungs:
            limit = rung.max_fitted_parameters or self.max_fitted_parameters
            if rung.n_parameters > limit:
                raise ValueError(f"{rung.id}: {rung.n_parameters} fitted parameters, limit {limit}")
        return self

    def rung(self, rung_id: str) -> Rung:
        """Return the rung with this id; `ConfigError` if there is none."""
        for rung in self.rungs:
            if rung.id == rung_id:
                return rung
        raise ConfigError(f"no rung {rung_id!r} in the volatility config")


def load_volatility_config(path: Path = DEFAULT_PATH) -> VolatilityConfig:
    """Return the validated volatility settings; `ConfigError` naming the file and the reason."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return VolatilityConfig.model_validate(raw)
    except (OSError, yaml.YAMLError, pydantic.ValidationError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
