"""Load the fixed model portfolios in `config/model_portfolios.yaml` (spec/19 §19.3)."""

from pathlib import Path

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field

from second_derivative.errors import ConfigError

DEFAULT_PATH = Path("config/model_portfolios.yaml")
# Assets with a return history (`portfolio.returns`); the others are named for hidden portfolios.
AVAILABLE = ("sp500", "nasdaq", "treasury_10y", "sp500_price")
KNOWN = (*AVAILABLE, "world_equity", "ca_equity", "ca_bonds")


class ModelPortfolio(BaseModel):
    """One fixed portfolio: weights of equity, leverage, and whether it is shown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(min_length=1)
    weights: dict[str, float] = Field(min_length=1)
    leverage: float = Field(ge=1.0, le=3.0)
    shown: bool
    hidden_reason: str = ""

    @pydantic.model_validator(mode="after")
    def _check(self) -> "ModelPortfolio":
        unknown = [a for a in self.weights if a not in KNOWN]
        if unknown:
            raise ValueError(f"unknown assets: {unknown}")
        if any(w <= 0 for w in self.weights.values()):
            raise ValueError("weights must be positive")
        if abs(sum(self.weights.values()) - 1.0) > 1e-9:
            raise ValueError("weights must sum to 1")
        if self.shown:
            missing = [a for a in self.weights if a not in AVAILABLE]
            if missing:
                raise ValueError(f"a shown portfolio needs assets with history: {missing}")
            if self.hidden_reason:
                raise ValueError("a shown portfolio has no hidden_reason")
        elif not self.hidden_reason:
            raise ValueError("a hidden portfolio needs a hidden_reason")
        return self


class Financing(BaseModel):
    """How a margin loan is charged: the 3-month bill plus a spread."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    loan_spread_pct_points: float = Field(ge=0.0, le=10.0)


class ModelPortfolios(BaseModel):
    """The whole file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    financing: Financing
    portfolios: tuple[ModelPortfolio, ...] = Field(min_length=1)

    @pydantic.model_validator(mode="after")
    def _unique(self) -> "ModelPortfolios":
        ids = [p.id for p in self.portfolios]
        if len(set(ids)) != len(ids):
            raise ValueError("portfolio ids must be unique")
        return self

    def shown(self) -> tuple[ModelPortfolio, ...]:
        """Return the portfolios that are computed and shown, in file order."""
        return tuple(p for p in self.portfolios if p.shown)


def load_model_portfolios(path: Path = DEFAULT_PATH) -> ModelPortfolios:
    """Return the validated model portfolios; `ConfigError` naming the file and the reason."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return ModelPortfolios.model_validate(raw)
    except (OSError, yaml.YAMLError, pydantic.ValidationError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
