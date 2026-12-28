"""The made-up world of the power study (M7; spec/10 §10c.5, §10c.6): weekly markets (GARCH(1,1)
with Student-t shocks), indicators with the persistence of the real ones, and their labels. The
study itself is `power_study`.

Indicators: "ar1" nulls (Gaussian, unrelated to the market), "regime" nulls (a hidden two-state
Markov chain shifts the level: non-linear, which IAAFT does not reproduce exactly) and "signal"
indicators that raise next week's volatility and lower its drift when high, so they predict
drawdowns with a known strength. Synthetic markets test only the testing machinery (§10c.5).
"""

from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from second_derivative.errors import DataError
from second_derivative.validation.metrics import auc

Floats = NDArray[np.float64]
Kind = Literal["ar1", "regime", "signal"]

H = 52  # 12-month label horizon in weeks
DROP = np.log(0.90)  # Correction Risk: a 10% drop from the as-of close
NEAR_HIGH = np.log(0.95)  # early-warning weeks: within 5% of the 52-week high (§10c.2)
FLAG_PCT = 80.0  # default warning threshold: expanding percentile >= 80 (§10c.2)
BURN_IN = 520  # ten years of history before the discovery sample, for the percentile
DRIFT = 0.0014  # weekly log drift, about 7.5% a year
# Long-run annual volatility. Calibrated to the real labels, not to realised volatility: at 0.18
# a 30-year sample has a median of 23 10% swings and a 31% Correction Risk base rate, against 23
# and 33% for the S&P 500 in 1970-1999 (at 0.16: 19 and 25%). Fat tails and drift make the
# label rarer than a 16% Gaussian volatility suggests.
VOL = 0.18


# --- Synthetic world ------------------------------------------------------------------------


def ar1(n: int, phi: float, rng: np.random.Generator) -> Floats:
    """Return a stationary Gaussian AR(1) series with unit variance."""
    e = rng.normal(size=n) * np.sqrt(1.0 - phi**2)
    x = np.empty(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def regime_null(n: int, phi: float, rng: np.random.Generator) -> Floats:
    """Return a regime-switching series: a hidden two-state chain sets the level (0 or 2),
    plus AR(1) noise. The chain stays put with chance (1 + phi) / 2 each week, so its own
    lag-1 autocorrelation (2 stay - 1) is phi, like the noise's: the sum has persistence phi.
    The level jumps make it non-Gaussian and non-linear."""
    stay = rng.random(n) < (1.0 + phi) / 2.0
    state = np.empty(n, dtype=bool)
    state[0] = rng.random() < 0.5
    for t in range(1, n):
        state[t] = state[t - 1] if stay[t] else not state[t - 1]
    return 2.0 * state + ar1(n, phi, rng)


def market(x: Floats, strength: float, rng: np.random.Generator) -> Floats:
    """Return weekly log closes (len(x) + 1) from a GARCH(1,1) with Student-t(5) shocks; the
    indicator value known at the end of week t - 1 scales week t's volatility by
    exp(0.35 s x) and lowers its drift by 0.0025 s x (s = strength; 0 = unrelated).
    The GARCH variance updates on the base shock, before the indicator scales it: feeding the
    scaled shock back makes the recursion explosive when the indicator stays high."""
    n = len(x)
    var = VOL**2 / 52
    a, b = 0.10, 0.85
    omega = var * (1 - a - b)
    z = rng.standard_t(5, n) / np.sqrt(5 / 3)
    h = var
    e = np.empty(n)
    lagged = np.r_[0.0, x[:-1]]
    for t in range(n):
        if t > 0:
            h = omega + a * e[t - 1] ** 2 + b * h
        e[t] = np.sqrt(h) * z[t]
    r = DRIFT - 0.0025 * strength * lagged + np.exp(0.35 * strength * lagged) * e
    return np.asarray(np.r_[0.0, np.cumsum(r)], dtype="float64")


def drop_labels(logp: Floats, n: int, drop: float = DROP) -> Floats:
    """Return y[t] = 1 if a close in weeks t+1 .. t+52 is 10%+ below the close of week t (or
    another `drop`, in logs), for t = 0 .. n-1 (logp needs n + 52 closes)."""
    if len(logp) < n + H:
        raise DataError("too few closes for the label horizon")
    ahead = sliding_window_view(logp[1 : n + H], H).min(axis=1)
    return np.asarray(ahead - logp[:n] <= drop + 1e-12, dtype="float64")


def near_high(logp: Floats, n: int) -> NDArray[np.bool_]:
    """Return True on weeks whose close is within 5% of the highest close of the last 52
    weeks (including this one)."""
    padded = np.r_[np.full(H, -np.inf), logp[:n]]
    high = sliding_window_view(padded, H + 1).max(axis=1)
    return np.asarray(logp[:n] - high >= NEAR_HIGH, dtype=bool)


def true_auc(strength: float, phi: float, weeks: int, rng: np.random.Generator) -> float:
    """Return the AUC of a signal indicator on one long independent sample: its true skill."""
    x = ar1(weeks + BURN_IN + H, phi, rng)
    logp = market(x, strength, rng)
    y = drop_labels(logp, weeks + BURN_IN)
    return auc(y[BURN_IN:], x[BURN_IN : BURN_IN + weeks])
