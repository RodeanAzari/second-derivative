"""Negative and positive controls for every scorecard run (spec/10 §10c.5 M6; spec/08 §8.4
tier N; `spec/decisions.md` 2026-11-22 batch 1 (5) and 2026-11-24).

Each control is scored exactly like an indicator (`validation.scorecard.run_card`), as tier N,
in its own Benjamini-Hochberg family (negative or positive), against tier A's hurdle: the
loosest, so a negative control failing it is the strictest check.

- **Negative (must fail):** Gaussian random walks; real indicators with their weeks shuffled
  in two-year blocks (the values and their persistence kept, the timing broken); real
  indicators lagged 24 months. Beyond the hurdle, their share with discovery p < 0.05 should
  stay near 5%.
- **Positive (must pass):** a noisy copy of the outcome itself (it sees the future; AUC about
  0.76); the S&P
  500's drawdown from its 52-week high, moved 52 weeks earlier.

Controls are never inputs to a score.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from second_derivative.errors import DataError
from second_derivative.indicators.normalize import expanding_percentile
from second_derivative.validation import montecarlo as mc
from second_derivative.validation import scorecard as sc

Floats = NDArray[np.float64]
Kind = Literal["negative", "positive"]

SCORES = ("correction_risk", "bear_risk", "recession_risk")
PER_KIND = 10  # random walks, and real indicators drawn for shuffling and lagging, per score
BLOCK_WEEKS = 104  # shuffled in two-year blocks
LAG_WEEKS = 104  # 24 months (M6)
LEAD_WEEKS = 52  # 12 months (M6)
MIN_WEEKS = 261  # 60 months of weekly values before a percentile (min_history_months 60)
NOISE_SD = 1.0  # on the 0/1 outcome: AUC = Phi(1 / (sd sqrt 2)), about 0.76 at any base rate
FLAG_PCT = 80.0  # §10c.2 default flag


@dataclass(frozen=True)
class Control:
    """One control test: its name, kind, score and the sample it is scored on."""

    name: str
    kind: Kind
    score: str
    sample: sc.UsSample


def block_shuffle(x: Floats, block: int, rng: np.random.Generator) -> Floats:
    """Return x with its rows from the first known value on cut into consecutive blocks of
    `block` rows (the last may be shorter) and put back in a random order; rows before the
    first known value stay missing."""
    if block < 1:
        raise DataError("block must be at least 1 row")
    known = np.flatnonzero(~np.isnan(x))
    if len(known) == 0:
        raise DataError("block_shuffle needs at least one known value")
    start = int(known[0])
    body = x[start:]
    blocks = [body[i : i + block] for i in range(0, len(body), block)]
    out = x.copy()
    out[start:] = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
    return out


def noisy_outcome(y: Floats, noise_sd: float, rng: np.random.Generator) -> Floats:
    """Return the known 0/1 outcomes plus Gaussian noise of sd `noise_sd` (absolute, not scaled
    by the outcome's sd, so the control is equally hard at every base rate), missing where the
    outcome is."""
    if noise_sd <= 0:
        raise DataError("noise_sd must be positive")
    out = np.full(len(y), np.nan)
    known = ~np.isnan(y)
    out[known] = y[known] + rng.normal(0.0, noise_sd, int(known.sum()))
    return out


def _pct(values: Floats, dates: pd.DatetimeIndex) -> Floats:
    return expanding_percentile(pd.Series(values, index=dates), MIN_WEEKS).to_numpy()


def _sample(template: sc.UsSample, x: Floats) -> sc.UsSample:
    """Return the template's outcome and weeks with feature x (an oriented percentile) and
    the default flag (x >= 80)."""
    flag = np.where(np.isnan(x), np.nan, (x >= FLAG_PCT).astype("float64"))
    return sc.UsSample(template.dates, x, template.y, template.calm, flag,
                       template.horizon_months)  # fmt: skip


def drawdown_from_high(closes: pd.Series, grid: pd.DatetimeIndex) -> Floats:
    """Return the S&P 500's fall from its highest close of the past 365 days (0 at a high,
    positive below it), on each grid date: today's drawdown, a coincident reading."""
    c = closes.sort_index()
    c.index = pd.DatetimeIndex(c.index)
    dd = 1.0 - c / c.rolling("365D").max()
    return dd.reindex(grid, method="ffill").to_numpy(dtype="float64")


def build(
    templates: Mapping[str, sc.UsSample],
    real: Mapping[str, Mapping[str, Floats]],
    drawdown: Floats,
    rng: np.random.Generator,
) -> list[Control]:
    """Return the controls for each score in `SCORES` that has a template.

    `templates`: score -> a sample carrying that score's outcome, weeks and horizon.
    `real`: score -> {indicator id: its oriented percentile on the grid}, the tested real
    indicators the shuffled and lagged controls are drawn from. `drawdown`: the S&P 500's
    drawdown from its 52-week high on the grid (`drawdown_from_high`). Draws come from `rng`
    in a fixed order (scores, then kinds, then sorted ids), so the controls are reproducible.
    """
    out: list[Control] = []
    for score in SCORES:
        if score not in templates:
            continue
        t = templates[score]
        n = len(t.dates)
        for i in range(PER_KIND):
            x = _pct(mc.random_walk(n, rng), t.dates)
            out.append(Control(f"placebo_random_walk_{i + 1:02d}", "negative", score,
                               _sample(t, x)))  # fmt: skip
        pool = sorted(real.get(score, {}))
        chosen = sorted(rng.choice(pool, size=min(PER_KIND, len(pool)), replace=False))
        for ind in chosen:
            x = real[score][ind]
            out.append(Control(f"placebo_shuffled_dates:{ind}", "negative", score,
                               _sample(t, block_shuffle(x, BLOCK_WEEKS, rng))))  # fmt: skip
            out.append(Control(f"placebo_lagged_24m:{ind}", "negative", score,
                               _sample(t, mc.lagged(x, LAG_WEEKS))))  # fmt: skip
        x = _pct(noisy_outcome(t.y, NOISE_SD, rng), t.dates)
        out.append(Control("control_noisy_outcome", "positive", score, _sample(t, x)))
        if score in ("correction_risk", "bear_risk"):
            x = _pct(mc.led(drawdown, LEAD_WEEKS), t.dates)
            out.append(Control("control_drawdown_led_12m", "positive", score, _sample(t, x)))
    return out
