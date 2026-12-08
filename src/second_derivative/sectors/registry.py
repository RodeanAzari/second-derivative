"""Load the sector configs in `config/sectors/<id>.yaml` (spec/09b, phase 3b step 1)."""

from pathlib import Path
from typing import Literal, get_args

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field

from second_derivative.errors import ConfigError
from second_derivative.indicators.schema import Category, SectorScore

DEFAULT_DIR = Path("config/sectors")

# The Ken French 49-industry names, as the columns of its files (after stripping spaces).
FRENCH_49 = (
    "Agric", "Food", "Soda", "Beer", "Smoke", "Toys", "Fun", "Books", "Hshld", "Clths", "Hlth",
    "MedEq", "Drugs", "Chems", "Rubbr", "Txtls", "BldMt", "Cnstr", "Steel", "FabPr", "Mach",
    "ElcEq", "Autos", "Aero", "Ships", "Guns", "Gold", "Mines", "Coal", "Oil", "Util", "Telcm",
    "PerSv", "BusSv", "Hardw", "Softw", "Chips", "LabEq", "Paper", "Boxes", "Trans", "Whlsl",
    "Rtail", "Meals", "Banks", "Insur", "RlEst", "Fin", "Other",
)  # fmt: skip


class SectorConfig(BaseModel):
    """One sector: its French industries (the history proxy) and how it is treated."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(min_length=1)
    industries: tuple[str, ...] = Field(min_length=1)
    live: str = Field(min_length=1)
    # Loose proxies: listed in the reports, never tested (phase 3b plan).
    experimental: bool
    note: str = ""
    # Market layer (spec/09b, phase 3b step 5): fixed sign per sector score and market category
    # (0 = left out). `load_sectors` requires every score for a tested sector; experimental
    # sectors have none.
    market_exposures: dict[SectorScore, dict[Category, Literal[-1, 0, 1]]] = Field(
        default_factory=dict
    )

    @pydantic.model_validator(mode="after")
    def _exposures(self) -> "SectorConfig":
        if self.experimental:
            if self.market_exposures:
                raise ValueError("an experimental sector is not scored: no market_exposures")
            return self
        for score, signs in self.market_exposures.items():
            if not any(signs.values()):
                raise ValueError(f"market_exposures.{score}: every sign is 0")
        return self

    @pydantic.field_validator("industries")
    @classmethod
    def _known(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [i for i in value if i not in FRENCH_49]
        if unknown:
            raise ValueError(f"not French 49 industries: {unknown}")
        if len(set(value)) != len(value):
            raise ValueError("industry listed twice")
        return value


def load_sectors(directory: Path = DEFAULT_DIR) -> list[SectorConfig]:
    """Return every sector config, sorted by file name; a bad file raises `ConfigError` naming
    the file and the field."""
    paths = sorted(directory.glob("*.yaml"))
    if not paths:
        raise ConfigError(f"{directory}: no sector configs")
    out: list[SectorConfig] = []
    for path in paths:
        try:
            cfg = SectorConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except OSError as exc:
            raise ConfigError(f"{path}: cannot read: {exc}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path}: not valid YAML: {exc}") from exc
        except pydantic.ValidationError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
        if cfg.id != path.stem:
            raise ConfigError(f"{path}: id {cfg.id!r} does not match the file name")
        missing = sorted(set(get_args(SectorScore)) - set(cfg.market_exposures))
        if not cfg.experimental and missing:
            raise ConfigError(f"{path}: market_exposures missing for {missing}")
        out.append(cfg)
    return out


THRESHOLDS_PATH = Path("config/sector_labels.yaml")


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict[str, float]:
    """Return the frozen sector thresholds T_s (fractions) by sector id; raise `ConfigError` if
    the file is missing, not frozen or malformed."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("frozen") is not True:
        raise ConfigError(f"{path}: thresholds are not frozen")
    sectors = raw.get("sectors")
    if not isinstance(sectors, dict) or not sectors:
        raise ConfigError(f"{path}: no sectors")
    out: dict[str, float] = {}
    for sid, entry in sectors.items():
        t = entry.get("threshold") if isinstance(entry, dict) else None
        if not isinstance(t, float) or not 0.10 <= t <= 0.30:
            raise ConfigError(f"{path}: {sid}: threshold must be a fraction from 0.10 to 0.30")
        out[str(sid)] = t
    return out
