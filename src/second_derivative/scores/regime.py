"""Regime state machine (spec/07 §7 "Regime state machine"; thresholds in `config/regime.yaml`,
frozen 2026-11-26).

Weekly. Each week's state depends only on that week's inputs, the inputs of earlier weeks and
the previous state, so a state as of week t never changes when later weeks are added. A
condition whose input is missing is false: a missing input never moves the machine, and it
breaks any "N weeks running" count.

States and transitions (at most one a week, checked in the order listed):
- Expansion -> Decline (trend break confirmed) or Late cycle (CRS above normal and rising for
  `rising_weeks` weeks running).
- Late cycle -> Decline (trend break confirmed) or Expansion (CRS below normal - offset).
- Decline -> Capitulation (BTS above normal + offset).
- Capitulation -> Recovery (RBS above normal + offset) or Decline (BTS below normal - offset,
  a failed bottom).
- Recovery -> Decline (trend break confirmed) or Expansion (credit and breadth below the
  confirm rank for `normal_weeks` weeks running).
Trend break confirmed = the S&P 500 below its 200-day average for `below_ma_weeks` weeks
running and the credit or breadth category at or above `confirm_rank`.

The machine starts on the first week with every input: in Decline if a trend break is
confirmed, else in Late cycle if CRS is above normal and rising, else in Expansion.
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field

from second_derivative.errors import ConfigError
from second_derivative.scores.config import _load, _Strict

REGIME_PATH = Path("config/regime.yaml")
State = Literal["expansion", "late_cycle", "decline", "capitulation", "recovery"]
STATES: tuple[State, ...] = ("expansion", "late_cycle", "decline", "capitulation", "recovery")
INPUTS = ("crs", "crs_slope", "bts", "rbs", "spx_vs_ma", "credit_rank", "breadth_rank")
_Points = Field(ge=0, le=50)


class LateCycle(_Strict):
    crs_above_normal: float = _Points
    rising_weeks: int = Field(ge=1)


class Below(_Strict):
    crs_below_normal: float = _Points


class DeclineRule(_Strict):
    below_ma_weeks: int = Field(ge=1)
    confirm_rank: float = Field(gt=0, lt=100)


class Capitulation(_Strict):
    bts_above_normal: float = _Points


class FailedBottom(_Strict):
    bts_below_normal: float = _Points


class RecoveryRule(_Strict):
    rbs_above_normal: float = _Points


class FromRecovery(_Strict):
    normal_weeks: int = Field(ge=1)


class RegimeConfig(_Strict):
    normal_level: float = Field(gt=0, lt=100)
    late_cycle: LateCycle
    expansion_from_late: Below
    decline: DeclineRule
    capitulation: Capitulation
    failed_bottom: FailedBottom
    recovery: RecoveryRule
    expansion_from_recovery: FromRecovery


def load_regime(path: Path = REGIME_PATH) -> RegimeConfig:
    """Return the validated, frozen regime thresholds."""
    return _load(path, RegimeConfig)


def _run_length(flag: np.ndarray) -> np.ndarray:
    """Return, each week, how many weeks running `flag` has been true (0 where false)."""
    out = np.zeros(len(flag), dtype=np.int64)
    n = 0
    for i, f in enumerate(flag):
        n = n + 1 if f else 0
        out[i] = n
    return out


def conditions(inputs: pd.DataFrame, cfg: RegimeConfig) -> pd.DataFrame:
    """Return each week's transition conditions (bool columns) from the weekly inputs: `crs`,
    `bts`, `rbs` (published scores, 0-100), `crs_slope` (points a week), `spx_vs_ma` (S&P 500
    close over its 200-day average, minus 1), `credit_rank` and `breadth_rank` (each category
    score's percentile of its own history, 0-100). NaN inputs make a condition false."""
    missing = sorted(set(INPUTS) - set(inputs.columns))
    if missing:
        raise ConfigError(f"regime inputs missing {missing}")
    x = inputs[list(INPUTS)].astype("float64")
    n = cfg.normal_level
    conf = cfg.decline.confirm_rank
    rising = ((x["crs"] > n + cfg.late_cycle.crs_above_normal) & (x["crs_slope"] > 0)).to_numpy()
    below = (x["spx_vs_ma"] < 0).to_numpy()
    hot = ((x["credit_rank"] >= conf) | (x["breadth_rank"] >= conf)).to_numpy()
    calm = ((x["credit_rank"] < conf) & (x["breadth_rank"] < conf)).to_numpy()
    return pd.DataFrame(
        {
            "rising": rising,
            "rising_run": _run_length(rising) >= cfg.late_cycle.rising_weeks,
            "crs_low": (x["crs"] < n - cfg.expansion_from_late.crs_below_normal).to_numpy(),
            "break": (_run_length(below) >= cfg.decline.below_ma_weeks) & hot,
            "bts_high": (x["bts"] > n + cfg.capitulation.bts_above_normal).to_numpy(),
            "bts_low": (x["bts"] < n - cfg.failed_bottom.bts_below_normal).to_numpy(),
            "rbs_high": (x["rbs"] > n + cfg.recovery.rbs_above_normal).to_numpy(),
            "calm_run": _run_length(calm) >= cfg.expansion_from_recovery.normal_weeks,
            "ready": x.notna().all(axis=1).to_numpy(),
        },
        index=inputs.index,
    )


def _next(state: State, c: pd.Series) -> State:
    if state == "expansion":
        return "decline" if c["break"] else "late_cycle" if c["rising_run"] else state
    if state == "late_cycle":
        return "decline" if c["break"] else "expansion" if c["crs_low"] else state
    if state == "decline":
        return "capitulation" if c["bts_high"] else state
    if state == "capitulation":
        return "recovery" if c["rbs_high"] else "decline" if c["bts_low"] else state
    return "decline" if c["break"] else "expansion" if c["calm_run"] else state


def states(inputs: pd.DataFrame, cfg: RegimeConfig) -> pd.Series:
    """Return each week's regime state (object dtype), None before the first week with every
    input."""
    cond = conditions(inputs, cfg)
    out: list[State | None] = []
    state: State | None = None
    for _, c in cond.iterrows():
        if state is None:
            if c["ready"]:
                state = "decline" if c["break"] else "late_cycle" if c["rising"] else "expansion"
        else:
            state = _next(state, c)
        out.append(state)
    return pd.Series(out, index=inputs.index, dtype="object")
