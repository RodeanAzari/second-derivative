"""Historical stress replay (spec/09c "Leverage and liquidation", phase 3c-i step 4;
spec/decisions.md 2026-12-08).

Each past S&P 500 decline of 10% or more from a running high, once recovered (so its trough is
final), is replayed on a model portfolio: the portfolio is set up at the decline's peak close
and run through the assets' actual daily returns to the trough, with its monthly rebalancing
and margin loan. For the leveraged portfolio the account is checked at each day's real
intraday low (from 1962; at the close before that).
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from second_derivative.analog.events import declines_from_highs
from second_derivative.errors import DataError
from second_derivative.portfolio import engine as en
from second_derivative.portfolio import margin as mg
from second_derivative.portfolio.config import ModelPortfolio
from second_derivative.portfolio.model import month_ends

MIN_DEPTH = 0.10


@dataclass(frozen=True)
class Replay:
    """One past decline replayed on a portfolio (fractions; drawdowns positive)."""

    peak: pd.Timestamp
    trough: pd.Timestamp
    index_depth: float  # the S&P 500's fall, price, peak close to trough close
    worst_drawdown: float
    end_return: float
    intraday_lows: bool  # False before 1962: checked at the close only
    first_breach_day: dict[float, int | None]  # requirement -> trading day of liquidation
    lowest_cushion: dict[float, float]  # requirement -> lowest excess liquidity / equity


def replay_one(
    assets: pd.DataFrame,
    portfolio: ModelPortfolio,
    loan_spread_pct_points: float,
    low_to_close: pd.Series,
    peak: pd.Timestamp,
    trough: pd.Timestamp,
) -> tuple[float, float, dict[float, int | None], dict[float, float]]:
    """Return (worst drawdown, end return, first liquidation day, lowest cushion) of the
    portfolio set up at `peak`'s close and run to `trough`'s. `low_to_close` is each day's
    S&P 500 low over its close (1 where unknown); a leveraged portfolio's stock is valued at
    that ratio intraday. Margin figures are empty for a portfolio without a loan."""
    names = list(portfolio.weights)
    window = assets.loc[peak:trough]
    need = [*names, "bill"] if portfolio.leverage > 1.0 else names
    if window.empty or window.index[0] != peak or window[need].iloc[1:].isna().any().any():
        raise DataError(f"{portfolio.id}: returns missing between {peak:%Y-%m-%d} and "
                        f"{trough:%Y-%m-%d}")  # fmt: skip
    days = window.iloc[1:]
    r = days[names].to_numpy(dtype="float64")[None, :, :]
    if portfolio.leverage > 1.0:
        spread = (1.0 + loan_spread_pct_points / 100.0) ** (
            np.diff(window.index.to_numpy().astype("datetime64[D]")).astype("float64") / 365.25
        ) - 1.0  # fmt: skip
        growth = (1.0 + days["bill"].to_numpy()) * (1.0 + spread) - 1.0
    else:
        growth = np.zeros(len(days))
    # Rebalanced at the peak close (set-up) and at each month's last close inside the window.
    resets = month_ends(pd.DatetimeIndex(window.index))[1:]
    resets[-1] = False
    weights = np.array([portfolio.weights[n] for n in names])
    port, long_close, loan = en.simulate_account(r, weights, portfolio.leverage, growth, resets)
    fall, value = en.drawdowns(port)
    breach: dict[float, int | None] = {}
    cushion: dict[float, float] = {}
    if portfolio.leverage > 1.0:
        ratio = low_to_close.reindex(days.index).fillna(1.0).to_numpy()
        long_low = long_close[0] * ratio
        equity_low = long_low - loan[0]
        for m in (mg.MAINTENANCE, mg.HOUSE_STRESS):
            first = int(mg.first_breach(long_low[None, :], loan, m)[0])
            breach[m] = None if first < 0 else first + 1
            with np.errstate(divide="ignore", invalid="ignore"):
                c = (equity_low - m * long_low) / np.where(equity_low > 0, equity_low, np.nan)
            cushion[m] = float(np.nanmin(c)) if np.isfinite(c).any() else -np.inf
    return float(fall[0, -1]), float(value[0, -1] - 1.0), breach, cushion


def replay_all(
    assets: pd.DataFrame,
    portfolio: ModelPortfolio,
    loan_spread_pct_points: float,
    sp500_close: pd.Series,
    sp500_low: pd.Series,
    as_of: date,
) -> list[Replay]:
    """Return every recovered S&P 500 decline of 10%+ up to `as_of` that the portfolio's
    assets cover, replayed (oldest first). Closes and lows are those known on `as_of`."""
    closes = sp500_close.loc[: pd.Timestamp(as_of)].dropna()
    ratio = (sp500_low / sp500_close).loc[pd.Timestamp(mg.REAL_LOWS_FROM) :].clip(upper=1.0)
    names = list(portfolio.weights)
    need = [*names, "bill"] if portfolio.leverage > 1.0 else names
    covered = assets[need].notna().all(axis=1)
    out = []
    for d in declines_from_highs(closes, MIN_DEPTH):
        if d.recovery is None or d.recovery > pd.Timestamp(as_of):
            continue
        window = covered.loc[d.peak : d.trough]
        if window.iloc[1:].empty or not window.iloc[1:].all() or d.peak not in assets.index:
            continue
        dd, end, breach, cushion = replay_one(assets, portfolio, loan_spread_pct_points, ratio,
                                              d.peak, d.trough)  # fmt: skip
        out.append(Replay(d.peak, d.trough, d.depth, dd, end,
                          d.peak >= pd.Timestamp(mg.REAL_LOWS_FROM), breach, cushion))  # fmt: skip
    return out
