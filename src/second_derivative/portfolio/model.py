"""Model portfolio returns with monthly rebalancing and a margin loan (spec/19 §19.3, phase
3c-i step 1), and the drawdown statistics shown for them."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from second_derivative.errors import DataError
from second_derivative.portfolio.config import ModelPortfolio


def month_ends(index: pd.DatetimeIndex) -> np.ndarray:
    """Return a boolean per day: True on the last day of each calendar month in `index`."""
    period = index.to_period("M")
    last = np.ones(len(index), dtype=bool)
    last[:-1] = period[1:] != period[:-1]
    return last


def complete_stretch(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Return the longest run of rows with no missing value that ends at the last complete
    row; `DataError` naming `label` if no row is complete."""
    complete = frame.notna().all(axis=1).to_numpy()
    if not complete.any():
        raise DataError(f"{label}: no day on which every asset has a return")
    end = int(np.flatnonzero(complete)[-1])
    gaps = np.flatnonzero(~complete[: end + 1])
    start = int(gaps[-1]) + 1 if len(gaps) else 0
    return frame.iloc[start : end + 1]


def portfolio_returns(
    assets: pd.DataFrame, portfolio: ModelPortfolio, loan_spread_pct_points: float
) -> pd.Series:
    """Return the portfolio's daily return on its equity (a fraction).

    At the close of each month's last day the holdings are reset to `weights` x leverage x
    equity, and leverage - 1 times equity is borrowed; the loan grows at the bill rate plus the
    spread, accrued as in `returns.accrual_return` (columns of `assets`: asset returns and
    `bill`). The series runs over the longest stretch ending at the last day on which every
    needed asset has a return; it starts on the first such day. A missing return inside it, or
    equity reaching zero, raises `DataError`.
    """
    names = list(portfolio.weights)
    need = [*names, "bill"] if portfolio.leverage > 1.0 else names
    missing = [c for c in need if c not in assets.columns]
    if missing:
        raise DataError(f"{portfolio.id}: no returns for {missing}")
    frame = complete_stretch(assets[need], portfolio.id)
    r = frame[names].to_numpy(dtype="float64")
    target = np.array([portfolio.weights[n] for n in names]) * portfolio.leverage
    if portfolio.leverage > 1.0:
        loan_rate = frame["bill"].to_numpy(dtype="float64")
        years = np.diff(frame.index.to_numpy().astype("datetime64[D]")).astype("float64")
        spread = np.concatenate([[0.0], (1.0 + loan_spread_pct_points / 100.0) ** (
            years / 365.25) - 1.0])  # fmt: skip
        loan_growth = (1.0 + loan_rate) * (1.0 + spread) - 1.0
    else:
        loan_growth = np.zeros(len(frame))
    resets = month_ends(pd.DatetimeIndex(frame.index))
    out = np.empty(len(frame))
    holdings = target.copy()
    loan = portfolio.leverage - 1.0
    equity = 1.0
    for i in range(len(frame)):
        if i == 0:
            out[i] = np.nan  # the portfolio is set up at this close
        else:
            holdings = holdings * (1.0 + r[i])
            loan = loan * (1.0 + loan_growth[i])
            new_equity = float(holdings.sum() - loan)
            if new_equity <= 0.0:
                raise DataError(f"{portfolio.id}: equity reached zero on {frame.index[i]:%Y-%m-%d}")
            out[i] = new_equity / equity - 1.0
            equity = new_equity
        if resets[i]:
            holdings = target * equity
            loan = (portfolio.leverage - 1.0) * equity
    return pd.Series(out, index=frame.index, dtype="float64", name=portfolio.id).iloc[1:]


@dataclass(frozen=True)
class Drawdown:
    """The worst peak-to-trough fall of a value series."""

    depth: float  # fraction, positive (0.25 = a 25% fall)
    peak: pd.Timestamp
    trough: pd.Timestamp


def worst_drawdown(returns: pd.Series) -> Drawdown:
    """Return the deepest fall of the value (starting at 1 before the first return) from its
    running high, with the dates of that high and of the low."""
    if returns.empty or returns.isna().any():
        raise DataError("returns must be non-empty with no gaps")
    value = np.concatenate([[1.0], np.cumprod(1.0 + returns.to_numpy(dtype="float64"))])
    high = np.maximum.accumulate(value)
    fall = 1.0 - value / high
    t = int(np.argmax(fall))
    p = int(np.argmax(value[: t + 1] >= high[t]))
    dates = [returns.index[0], *returns.index]
    return Drawdown(depth=float(fall[t]), peak=pd.Timestamp(dates[p]),
                    trough=pd.Timestamp(dates[t]))  # fmt: skip


def yearly(returns: pd.Series) -> pd.DataFrame:
    """Return per calendar year: the compounded return and the worst drawdown within the year
    (fractions), from the days the series covers in that year."""
    rows = []
    years = pd.DatetimeIndex(returns.index).year
    for year in sorted(set(years)):
        r = returns[years == year]
        rows.append({"year": year, "return": float(np.prod(1.0 + r.to_numpy()) - 1.0),
                     "worst_drawdown": worst_drawdown(r).depth})  # fmt: skip
    return pd.DataFrame(rows).set_index("year")
