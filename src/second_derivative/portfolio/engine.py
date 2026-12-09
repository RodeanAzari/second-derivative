"""Unconditioned scenario engine: filtered historical simulation of the model portfolios
(spec/09c "Drawdown forecast method", phase 3c-i step 2; spec/decisions.md 2026-12-08).

Each asset's daily returns are divided by their EWMA volatility forecast (the forecast made
the evening before), giving standardised returns (rescaled to a mean square of 1). Paths are
built from blocks of consecutive historical days (a stationary bootstrap: each next day
continues the block, or with probability 1 / mean block length starts a new block at a random
day), drawing all assets'
standardised returns of the same historical day together so their co-movement is kept. Along
each path the volatility starts at today's EWMA forecast and is updated by the same recursion,
so calm and turbulent stretches cluster as they did in history. The portfolio is then rebuilt
along each path with the same monthly rebalancing and margin loan as `model.portfolio_returns`.

Only data known on the as-of date are used (the asset returns come from
`returns.asset_returns(con, as_of)`), and the draws use a seeded generator: the same inputs and
seed always give the same outlook.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from second_derivative.conventions.calendar import trading_days
from second_derivative.errors import DataError
from second_derivative.portfolio import margin as mg
from second_derivative.portfolio.config import ModelPortfolio
from second_derivative.portfolio.model import complete_stretch

HORIZONS = {"1m": 21, "3m": 63, "6m": 126, "1y": 252}
DRAWDOWN_LEVELS = (0.10, 0.20, 0.30, 0.50)
QUANTILES = (0.50, 0.75, 0.90, 0.95)
DEFAULT_SEED = 20261208


@dataclass(frozen=True)
class EngineSettings:
    """Fixed engine choices (spec/decisions.md 2026-12-08)."""

    paths: int = 10_000
    mean_block_days: float = 21.0
    ewma_lambda: float = 0.94
    warmup_days: int = 60  # the first EWMA variance is these days' mean square
    min_history_days: int = 756  # 3 years of standardised returns


@dataclass(frozen=True)
class HorizonOutlook:
    """The simulated distribution at one horizon (fractions; drawdowns positive)."""

    days: int
    drawdown_quantiles: dict[float, float]
    drawdown_quantile_ranges: dict[float, tuple[float, float]]  # 95% Monte Carlo range
    prob_drawdown_at_least: dict[float, float]
    prob_standard_error: dict[float, float]
    worst_5pct_average_drawdown: float
    end_return_quantiles: dict[float, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Outlook:
    """The engine's output for one portfolio on one as-of date."""

    portfolio: str
    as_of: date
    history_start: pd.Timestamp
    history_end: pd.Timestamp  # last day with every asset's return known
    paths: int
    horizons: dict[str, HorizonOutlook]
    margin: mg.MarginOutlook | None = None


def ewma_variance(r: np.ndarray, lam: float, warmup: int) -> np.ndarray:
    """Return EWMA variance forecasts, shape (T + 1, k): row t is the forecast for day t made
    after day t - 1; rows before `warmup` are NaN, row `warmup` is the mean square of the first
    `warmup` days, and row T is the forecast for the day after the history."""
    t_len, k = r.shape
    if t_len <= warmup or warmup < 1:
        raise DataError(f"need more than {warmup} days of returns")
    out = np.full((t_len + 1, k), np.nan)
    out[warmup] = np.mean(r[:warmup] ** 2, axis=0)
    for t in range(warmup, t_len):
        out[t + 1] = lam * out[t] + (1.0 - lam) * r[t] ** 2
    if (out[warmup:] <= 0).any():
        raise DataError("an asset had zero variance: its returns cannot be standardised")
    return out


def block_indices(
    n_hist: int,
    n_paths: int,
    horizon: int,
    mean_block: float,
    rng: np.random.Generator,
    start_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return historical day positions, shape (n_paths, horizon), from a stationary bootstrap:
    uniform starts, each next day continuing the block (wrapping round the end) unless a new
    block starts, with probability 1 / `mean_block`. With `start_weights` (one per historical
    day, non-negative, summing to 1) every block start is drawn with those probabilities
    instead (the conditioned variant, phase-3c-i gate); continuations are unchanged."""
    if mean_block < 1.0:
        raise DataError("mean block length must be at least 1 day")
    if start_weights is not None:
        w = np.asarray(start_weights, dtype="float64")
        if w.shape != (n_hist,) or (w < 0).any() or abs(w.sum() - 1.0) > 1e-9:
            raise DataError("start weights must be one non-negative weight per day, summing to 1")

    def starts() -> np.ndarray:
        if start_weights is None:
            return rng.integers(0, n_hist, n_paths)
        return rng.choice(n_hist, n_paths, p=w)

    idx = np.empty((n_paths, horizon), dtype=np.int64)
    idx[:, 0] = starts()
    for t in range(1, horizon):
        new = rng.random(n_paths) < 1.0 / mean_block
        idx[:, t] = np.where(new, starts(), (idx[:, t - 1] + 1) % n_hist)
    return idx


def standardised(history: np.ndarray, settings: EngineSettings) -> tuple[np.ndarray, np.ndarray]:
    """Return (standardised returns from day `warmup_days` on, EWMA variance forecasts): each
    day's return over the volatility forecast made the evening before, rescaled per asset to a
    mean square of 1. The rescaling matters: dividing by a noisy volatility estimate leaves a
    mean square above 1, which the volatility recursion along a path would compound (about 1.9x
    the variance over a year on i.i.d. data)."""
    var = ewma_variance(history, settings.ewma_lambda, settings.warmup_days)
    z = history[settings.warmup_days :] / np.sqrt(var[settings.warmup_days : -1])
    return z / np.sqrt(np.mean(z**2, axis=0)), var


def simulate_returns(
    history: np.ndarray, horizon: int, settings: EngineSettings, rng: np.random.Generator
) -> np.ndarray:
    """Return simulated daily returns, shape (paths, horizon, k), from the historical returns
    `history` (T, k): standardised by their EWMA forecast, block-bootstrapped jointly, and
    rescaled by a volatility that starts at the forecast for the day after the history."""
    return simulate(history, horizon, settings, rng)[0]


def simulate(
    history: np.ndarray,
    horizon: int,
    settings: EngineSettings,
    rng: np.random.Generator,
    start_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (simulated returns, each day's volatility forecast), both (paths, horizon, k);
    see `simulate_returns`. `start_weights`, if given, has one weight per standardised day
    (history day `warmup_days` on): see `block_indices`."""
    z, var = standardised(history, settings)
    if len(z) < settings.min_history_days:
        raise DataError(
            f"{len(z)} days of standardised returns; at least {settings.min_history_days} needed"
        )
    idx = block_indices(
        len(z), settings.paths, horizon, settings.mean_block_days, rng, start_weights
    )
    lam = settings.ewma_lambda
    out = np.empty((settings.paths, horizon, history.shape[1]))
    vol = np.empty_like(out)
    v = np.broadcast_to(var[-1], (settings.paths, history.shape[1])).copy()
    for t in range(horizon):
        vol[:, t] = np.sqrt(v)
        r = vol[:, t] * z[idx[:, t]]
        out[:, t] = r
        v = lam * v + (1.0 - lam) * r**2
    return out, vol


def future_month_ends(as_of: date, horizon: int) -> np.ndarray:
    """Return, for the `horizon` NYSE trading days after `as_of`, True on each month's last."""
    days = trading_days(as_of + timedelta(days=1), as_of + timedelta(days=2 * horizon + 30))
    if len(days) <= horizon:
        raise DataError("the trading calendar does not reach far enough")
    months = np.array([d.year * 12 + d.month for d in days[: horizon + 1]])
    last: np.ndarray = months[1:] != months[:-1]
    return last


def portfolio_path_returns(
    asset_paths: np.ndarray,
    weights: np.ndarray,
    leverage: float,
    loan_daily_growth: float,
    resets: np.ndarray,
) -> np.ndarray:
    """Return the portfolio's daily returns on equity along each path; see `simulate_account`."""
    return simulate_account(asset_paths, weights, leverage, loan_daily_growth, resets)[0]


def simulate_account(
    asset_paths: np.ndarray,
    weights: np.ndarray,
    leverage: float,
    loan_daily_growth: float | np.ndarray,
    resets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the portfolio's daily returns on equity along each path, shape (paths, horizon).

    Holdings start at `weights` x leverage of equity 1 with a loan of leverage - 1 (the
    portfolio as rebalanced at the as-of close), drift with the asset
    returns, and are reset at each `resets` day's close. A path whose equity reaches zero
    returns -100% that day and 0% after. `loan_daily_growth` is one rate for every day or one
    per day. Also returns the holdings' value at each close
    (before any reset) and the loan, both (paths, horizon), in units of the starting equity."""
    n_paths, horizon, _ = asset_paths.shape
    growth = np.broadcast_to(np.asarray(loan_daily_growth, dtype="float64"), (horizon,))
    target = weights * leverage
    holdings = np.broadcast_to(target, (n_paths, len(weights))).copy()
    loan = np.full(n_paths, leverage - 1.0)
    equity = np.ones(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    out = np.zeros((n_paths, horizon))
    long_close = np.zeros((n_paths, horizon))
    loans = np.zeros((n_paths, horizon))
    for t in range(horizon):
        holdings = holdings * (1.0 + asset_paths[:, t])
        loan = loan * (1.0 + growth[t])
        long_close[:, t] = holdings.sum(axis=1)
        loans[:, t] = loan
        new_equity = long_close[:, t] - loan
        dead = alive & (new_equity <= 0.0)
        ret = np.where(alive, new_equity / np.where(equity > 0, equity, 1.0) - 1.0, 0.0)
        ret[dead] = -1.0
        out[:, t] = ret
        alive &= ~dead
        equity = np.where(alive, new_equity, 0.0)
        if resets[t]:
            holdings = target[None, :] * equity[:, None]
            loan = (leverage - 1.0) * equity
    return out, long_close, loans


def drawdowns(path_returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (worst drawdown so far, value) for each path and day, shape (paths, horizon):
    the deepest fall from the running high, counting the starting value 1 as a high."""
    value = np.cumprod(1.0 + path_returns, axis=1)
    high = np.maximum(np.maximum.accumulate(value, axis=1), 1.0)
    fall = np.maximum.accumulate(1.0 - value / high, axis=1)
    return fall, value


def _quantile_range(x: np.ndarray, q: float) -> tuple[float, float]:
    """95% distribution-free range of the q-quantile from the order statistics."""
    n = len(x)
    s = np.sort(x)
    half = 1.96 * np.sqrt(n * q * (1.0 - q))
    lo = int(max(0, np.floor(n * q - half)))
    hi = int(min(n - 1, np.ceil(n * q + half)))
    return float(s[lo]), float(s[hi])


def summarise(path_returns: np.ndarray, horizons: dict[str, int]) -> dict[str, HorizonOutlook]:
    """Return the distribution of the worst drawdown and end return at each horizon."""
    fall, value = drawdowns(path_returns)
    n = len(path_returns)
    out = {}
    for name, h in horizons.items():
        dd = fall[:, h - 1]
        end = value[:, h - 1] - 1.0
        probs = {lv: float(np.mean(dd >= lv)) for lv in DRAWDOWN_LEVELS}
        worst = np.sort(dd)[-max(1, round(0.05 * n)) :]
        out[name] = HorizonOutlook(
            days=h,
            drawdown_quantiles={q: float(np.quantile(dd, q)) for q in QUANTILES},
            drawdown_quantile_ranges={q: _quantile_range(dd, q) for q in QUANTILES},
            prob_drawdown_at_least=probs,
            prob_standard_error={lv: float(np.sqrt(p * (1 - p) / n)) for lv, p in probs.items()},
            worst_5pct_average_drawdown=float(worst.mean()),
            end_return_quantiles={q: float(np.quantile(end, q)) for q in (0.05, 0.25, 0.5,
                                                                          0.75, 0.95)},
        )  # fmt: skip
    return out


def outlook(
    assets: pd.DataFrame,
    portfolio: ModelPortfolio,
    loan_rate_pct: float,
    as_of: date,
    settings: EngineSettings | None = None,
    seed: int = DEFAULT_SEED,
    excursion_pool: np.ndarray | None = None,
) -> Outlook:
    """Return the unconditioned outlook for `portfolio` from the asset returns known on
    `as_of` (`returns.asset_returns(con, as_of)`), rebalanced at the as-of close. A margin
    loan pays `loan_rate_pct` (the bill rate known on `as_of` plus the spread, percent a year)
    over 252 trading days a year for the whole horizon. A leveraged portfolio (one stock
    asset only, for now) also gets the margin outlook, which needs `excursion_pool`: past
    intraday excursions below the close in volatilities (`margin.excursions`), drawn
    independently for each simulated day. A breach does not stop the drawdown paths: they show
    the account as if it were never sold out."""
    settings = settings or EngineSettings()
    if len(assets) and assets.index[-1] > pd.Timestamp(as_of):
        raise DataError(f"asset returns after the as-of date {as_of} were passed")
    names = list(portfolio.weights)
    hist = complete_stretch(assets[names], portfolio.id)
    horizon = max(HORIZONS.values())
    rng = np.random.default_rng(seed)
    paths, vol = simulate(hist.to_numpy(dtype="float64"), horizon, settings, rng)
    growth = (1.0 + loan_rate_pct / 100.0) ** (1.0 / 252.0) - 1.0
    port, long_close, loan = simulate_account(
        paths,
        np.array([portfolio.weights[n] for n in names]),
        portfolio.leverage,
        growth,
        future_month_ends(as_of, horizon),
    )
    margin = None
    if portfolio.leverage > 1.0:
        if len(names) != 1:
            raise DataError(f"{portfolio.id}: margin is modelled for one stock asset only")
        if excursion_pool is None or len(excursion_pool) == 0:
            raise DataError(f"{portfolio.id}: a leveraged portfolio needs intraday excursions")
        draws = excursion_pool[rng.integers(0, len(excursion_pool), long_close.shape)]
        margin = mg.margin_outlook(long_close, loan, vol[:, :, 0], draws, portfolio.leverage,
                                   HORIZONS)  # fmt: skip
    return Outlook(
        portfolio=portfolio.id,
        as_of=as_of,
        history_start=pd.Timestamp(hist.index[0]),
        history_end=pd.Timestamp(hist.index[-1]),
        paths=settings.paths,
        horizons=summarise(port, HORIZONS),
        margin=margin,
    )
