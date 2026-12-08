"""Margin and forced liquidation for the leveraged model portfolio (spec/09c "Leverage and
liquidation", phase 3c-i step 3; spec/decisions.md 2026-12-08).

The account holds long stock worth L and owes a loan D; equity E = L - D. The broker requires
equity of at least m x L (maintenance; 25% is the FINRA minimum, 40% the house-stress case).
Excess liquidity X = E - m L. The broker warns when X falls to 10% of the requirement and
liquidates when X reaches 0. Brokers such as IBKR liquidate in real time, so the test is made
at each day's intraday low, not only at the close.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from second_derivative.errors import DataError

MAINTENANCE = 0.25  # FINRA Rule 4210 minimum on long stock
HOUSE_STRESS = 0.40  # brokers may raise requirements at any time (spec/09c)
WARNING_SHARE = 0.10  # warning when excess liquidity is 10% of the requirement
EXCURSION_YEARS = 10
REAL_LOWS_FROM = date(1962, 1, 2)  # before 1962 Yahoo's S&P 500 low equals its close


def fall_to(leverage: float, maintenance: float, warning_share: float = 0.0) -> float:
    """Return the fall in the stock (a fraction) that brings excess liquidity down to
    `warning_share` x the requirement (0 = liquidation), for an account at `leverage` = L / E:
    L (1 - f) (1 - m (1 + w)) = D, with D / L = (leverage - 1) / leverage. 0 if already there."""
    if leverage < 1.0:
        raise DataError("leverage must be at least 1")
    if not 0.0 < maintenance * (1.0 + warning_share) < 1.0:
        raise DataError("the requirement must be between 0 and 100% of the stock")
    debt_share = (leverage - 1.0) / leverage
    return max(0.0, 1.0 - debt_share / (1.0 - maintenance * (1.0 + warning_share)))


def excursions(close: pd.Series, low: pd.Series, as_of: date, ewma_lambda: float) -> np.ndarray:
    """Return how far each day's low fell below the lower of the previous and the day's close,
    in units of the day's EWMA volatility forecast (from close-to-close returns), over the
    `EXCURSION_YEARS` before `as_of`, from 1962 (real lows) on; negative values (a low above a
    close: bad data) count as 0."""
    frame = pd.DataFrame({"close": close, "low": low}).dropna()
    frame = frame.loc[pd.Timestamp(REAL_LOWS_FROM) : pd.Timestamp(as_of)]
    r = frame["close"].pct_change()
    var = r.pow(2).ewm(alpha=1.0 - ewma_lambda, adjust=False).mean().shift(1)
    prev = frame["close"].shift(1)
    u = (np.minimum(prev, frame["close"]) - frame["low"]) / prev / np.sqrt(var)
    start = pd.Timestamp(as_of) - pd.DateOffset(years=EXCURSION_YEARS)
    u = u.loc[start:].dropna()
    if len(u) < 250:
        raise DataError(f"only {len(u)} days of real intraday lows before {as_of}")
    out: np.ndarray = np.clip(u.to_numpy(dtype="float64"), 0.0, None)
    return out


@dataclass(frozen=True)
class MarginOutlook:
    """Falls to the warning and liquidation levels, and the chance of liquidation by horizon,
    under the normal and the house-stress requirement."""

    leverage: float
    fall_to_warning: dict[float, float]  # requirement -> fall in the stock (fraction)
    fall_to_liquidation: dict[float, float]
    prob_liquidation: dict[float, dict[str, float]]  # requirement -> horizon -> probability
    prob_warning: dict[float, dict[str, float]]


def first_breach(
    long_low: np.ndarray, loan: np.ndarray, maintenance: float, warning_share: float = 0.0
) -> np.ndarray:
    """Return, per path, the first day (0-based) on which excess liquidity at the intraday low
    falls to `warning_share` x the requirement, or -1 if it never does. `long_low` and `loan`
    have shape (paths, days)."""
    breach = long_low * (1.0 - maintenance * (1.0 + warning_share)) <= loan
    hit = breach.any(axis=1)
    return np.where(hit, np.argmax(breach, axis=1), -1)


def margin_outlook(
    long_close: np.ndarray,
    loan: np.ndarray,
    day_vol: np.ndarray,
    excursion_draws: np.ndarray,
    leverage: float,
    horizons: dict[str, int],
) -> MarginOutlook:
    """Return the margin outlook from simulated paths: `long_close` = the stock's value at each
    day's close (paths, days), `loan` the loan after each day, `day_vol` the day's volatility
    forecast (a fraction), `excursion_draws` each day's excursion below the lower close in
    volatilities. The stock at the low = the lower of the previous and the day's close x
    (1 - excursion x volatility)."""
    start = np.full((long_close.shape[0], 1), leverage)
    prev = np.concatenate([start, long_close[:, :-1]], axis=1)
    low = np.minimum(prev, long_close) * np.clip(1.0 - excursion_draws * day_vol, 0.0, None)
    liq: dict[float, dict[str, float]] = {}
    warn: dict[float, dict[str, float]] = {}
    for m in (MAINTENANCE, HOUSE_STRESS):
        first_liq = first_breach(low, loan, m)
        first_warn = first_breach(low, loan, m, WARNING_SHARE)
        liq[m] = {
            n: float(np.mean((first_liq >= 0) & (first_liq < h))) for n, h in horizons.items()
        }
        warn[m] = {n: float(np.mean((first_warn >= 0) & (first_warn < h)))
                   for n, h in horizons.items()}  # fmt: skip
    return MarginOutlook(
        leverage=leverage,
        fall_to_warning={
            m: fall_to(leverage, m, WARNING_SHARE) for m in (MAINTENANCE, HOUSE_STRESS)
        },
        fall_to_liquidation={m: fall_to(leverage, m) for m in (MAINTENANCE, HOUSE_STRESS)},
        prob_liquidation=liq,
        prob_warning=warn,
    )
