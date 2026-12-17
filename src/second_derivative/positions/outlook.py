"""Personal drawdown outlook (phase 3c-ii step 5; spec/09c "Drawdown forecast method").

The 3c-i unconditioned engine (`portfolio.engine.simulate`: EWMA-filtered historical
simulation, block bootstrap, 10,000 paths) simulates the factors jointly: the S&P 500, the
TSX, the sector ETFs held and USD/CAD. Each stock or ETF held follows its step-4 factor model,
r = b_m r_market + b_s (r_sector - r_sp500) + e, with no alpha and e a Student-t draw
(`IDIO_DOF` degrees of freedom) scaled to the holding's residual volatility, independent across
holdings and days. Daily returns times a beta is a daily reset, which is also how a leveraged
or inverse ETF behaves. Each account is revalued in its base currency, buy and hold (no
rebalancing, no trades, no loan interest), and the accounts combined in CAD. Choices are in
`spec/decisions.md` (2026-12-17).

The risk share of a holding is its Euler contribution to the average of the worst 5% of
drawdowns (conditional drawdown-at-risk): on each tail path, the fall in its value from the
path's peak to its trough over the portfolio's value at the peak; the shares of every holding
and cash sum to the total. Description from a model with no tested skill on these holdings
(nothing tested on 2000-2026 before phase 4); the output carries the 3c-i exceedance note.
"""

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from second_derivative.errors import DataError
from second_derivative.portfolio import engine
from second_derivative.portfolio.model import complete_stretch
from second_derivative.positions.model import Snapshot

IDIO_DOF = 4.0  # Student-t degrees of freedom of the idiosyncratic draws (assumed)
DAYS_PER_YEAR = 252
STALE_DAYS = 10  # a factor level older than this is not carried onto a trading day
FX = "usdcad"  # factor column: daily change in Canadian dollars per US dollar
SP500 = "sp500"
CASH = "cash"  # risk-share key of cash balances (FX moves on foreign cash)
SUPPORTED = ("CAD", "USD")


@dataclass(frozen=True)
class Exposure:
    """One stock or ETF held, as the simulation sees it. `market` and `sector` name factor
    columns; `idio_vol` is the annualised residual volatility (a fraction)."""

    key: str
    currency: str
    market: str
    sector: str | None
    beta_market: float
    beta_sector: float | None
    idio_vol: float


@dataclass(frozen=True)
class Book:
    """An account (or the combined accounts) at the start: `values` per exposure key and
    `cash` per currency (in that currency, negative = a loan), both in amounts as held;
    `values` in the base currency. `left_out`: gross base-currency value not modelled."""

    name: str
    base: str
    values: dict[str, float]
    cash: dict[str, float] = field(default_factory=dict)
    left_out: float = 0.0
    other_cash: tuple[str, ...] = ()  # cash currencies not modelled (CAD and USD only)


@dataclass(frozen=True)
class BookOutlook:
    """The simulated outlook of one book. `risk_share[horizon][key]` is the key's share of the
    worst-5% average drawdown (shares sum to 1); `top5` and `herfindahl` are over the modelled
    holdings' gross values; `left_out_share` is the left-out value over all gross value."""

    name: str
    base: str
    start_value: float
    horizons: dict[str, engine.HorizonOutlook]
    risk_share: dict[str, dict[str, float]]
    top5: float
    herfindahl: float
    left_out_share: float


def on_days(returns: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Return daily `returns` re-cut onto trading `days`: compounded over days the series has
    and `days` lacks, 0 on a day in `days` its market was shut, NaN before the series starts
    or where its latest level is more than `STALE_DAYS` old."""
    if returns.empty:
        return pd.Series(np.nan, index=days, name=returns.name)
    level = (1.0 + returns.sort_index()).cumprod()
    start = pd.Timestamp(level.index[0]) - pd.Timedelta(days=1)
    level = pd.concat([pd.Series([1.0], index=[start]), level])
    on = level.reindex(days, method="ffill", tolerance=pd.Timedelta(days=STALE_DAYS))
    out: pd.Series = on / on.shift(1) - 1.0
    out.name = returns.name
    return out


def factor_frame(factors: dict[str, pd.Series], names: list[str], days: pd.DatetimeIndex,
                 ) -> pd.DataFrame:  # fmt: skip
    """Return the named factors' daily returns on `days`, cut to the longest stretch on which
    all are known (ending at the last such day)."""
    frame = pd.DataFrame({n: on_days(factors[n], days) for n in names}, index=days)
    return complete_stretch(frame.iloc[1:], "factors")


def books_from(snapshot: Snapshot, keys: dict[tuple[str, str | None], str], usdcad: float,
               ) -> list[Book]:  # fmt: skip
    """Return one book per account and one for all accounts combined (base CAD, named
    "combined"). A stock or ETF whose (symbol, listing exchange) is in `keys` is modelled at
    the broker's value times its FX rate to base; every other position is left out (options,
    bonds, futures and crypto come in steps 7-9). `usdcad`: CAD per USD at the start."""
    to_cad = {"CAD": 1.0, "USD": usdcad}
    books = []
    combined = Book("combined", "CAD", {}, {})
    other: list[str] = []
    left_combined = 0.0
    for a in snapshot.accounts:
        if a.base_currency not in SUPPORTED:
            raise DataError(f"account {a.account_key}: base currency {a.base_currency} is not "
                            "supported (CAD and USD only)")  # fmt: skip
        values: dict[str, float] = {}
        left = 0.0
        for p in (p for p in snapshot.positions if p.account_key == a.account_key):
            in_base = p.position_value * p.fx_to_base
            key = keys.get((p.symbol, p.listing_exchange)) if p.asset_category == "STK" else None
            if key is None:
                left += abs(in_base)
                continue
            values[key] = values.get(key, 0.0) + in_base
            combined.values[key] = combined.values.get(key, 0.0) + in_base * to_cad[a.base_currency]
        cash: dict[str, float] = {}
        others = []
        for c in (c for c in snapshot.cash if c.account_key == a.account_key):
            if c.currency in SUPPORTED:
                cash[c.currency] = cash.get(c.currency, 0.0) + c.amount
                combined.cash[c.currency] = combined.cash.get(c.currency, 0.0) + c.amount
            else:
                others.append(c.currency)
        other += others
        left_combined += left * to_cad[a.base_currency]
        books.append(Book(a.account_key, a.base_currency, values, cash, left,
                          tuple(sorted(set(others)))))  # fmt: skip
    if len(books) > 1:
        books.append(Book("combined", "CAD", combined.values, combined.cash, left_combined,
                          tuple(sorted(set(other)))))  # fmt: skip
    return books


def needed_factors(exposures: list[Exposure], books: list[Book]) -> list[str]:
    """Return the factor columns the exposures and books need, S&P 500 first."""
    names = {SP500}
    for e in exposures:
        names.add(e.market)
        if e.sector is not None:
            names.add(e.sector)
    if any(e.currency != b.base for b in books for e in exposures if e.key in b.values) or any(
        c != b.base for b in books for c in b.cash
    ):
        names.add(FX)
    return [SP500, *sorted(names - {SP500})]


def _convert(r: np.ndarray, currency: str, base: str, fx: np.ndarray | None) -> np.ndarray:
    """Local-currency returns -> base-currency returns through USD/CAD changes `fx`."""
    if currency == base:
        return r
    if fx is None:
        raise DataError(f"{currency} in a {base} account needs the USD/CAD factor")
    if (currency, base) == ("USD", "CAD"):
        return (1.0 + r) * (1.0 + fx) - 1.0
    if (currency, base) == ("CAD", "USD"):
        return (1.0 + r) / (1.0 + fx) - 1.0
    raise DataError(f"{currency} in a {base} account is not supported (CAD and USD only)")


def unit_path(e: Exposure, paths: np.ndarray, cols: dict[str, int], base: str,
              rng: np.random.Generator, dof: float = IDIO_DOF) -> np.ndarray:  # fmt: skip
    """Return the value in `base` at each simulated close of 1 unit of `e` held at the start,
    shape (paths, horizon). `paths` are the factors' simulated daily returns."""
    r = e.beta_market * paths[:, :, cols[e.market]]
    if e.sector is not None and e.beta_sector is not None:
        r = r + e.beta_sector * (paths[:, :, cols[e.sector]] - paths[:, :, cols[SP500]])
    scale = e.idio_vol / np.sqrt(DAYS_PER_YEAR) * np.sqrt((dof - 2.0) / dof)
    r = np.maximum(r + scale * rng.standard_t(dof, r.shape), -1.0)
    fx = paths[:, :, cols[FX]] if FX in cols else None
    out: np.ndarray = np.cumprod(1.0 + _convert(r, e.currency, base, fx), axis=1)
    return out


def cash_path(currency: str, base: str, paths: np.ndarray, cols: dict[str, int]) -> np.ndarray:
    """Return the base-currency value of 1 base unit of cash held in `currency`."""
    fx = paths[:, :, cols[FX]] if FX in cols else None
    zero = np.zeros(paths.shape[:2])
    out: np.ndarray = np.cumprod(1.0 + _convert(zero, currency, base, fx), axis=1)
    return out


def path_returns(value: np.ndarray, start: float) -> np.ndarray:
    """Return daily returns of value paths starting at `start` (> 0); a path whose value
    reaches zero or below returns -100% that day and 0% after."""
    value = np.maximum(value, 0.0)
    prev = np.concatenate([np.full((len(value), 1), start), value[:, :-1]], axis=1)
    out: np.ndarray = np.where(prev > 0.0, value / np.where(prev > 0.0, prev, 1.0) - 1.0, 0.0)
    return out


def peak_trough(value: np.ndarray, start: float, days: int) -> tuple[np.ndarray, np.ndarray,
                                                                      np.ndarray]:  # fmt: skip
    """Return (worst drawdown, peak index, trough index) over the first `days` closes, indices
    into the path with the start prepended at 0 (the start counts as a high)."""
    full = np.concatenate([np.full((len(value), 1), start), np.maximum(value[:, :days], 0.0)],
                          axis=1)  # fmt: skip
    high = np.maximum.accumulate(full, axis=1)
    fall = 1.0 - full / high
    trough = np.argmax(fall, axis=1)
    masked = np.where(np.arange(full.shape[1])[None, :] <= trough[:, None], full, -np.inf)
    return fall[np.arange(len(full)), trough], np.argmax(masked, axis=1), trough


def _tail(dd: np.ndarray) -> np.ndarray:
    """Indices of the worst 5% of paths, as `engine.summarise` averages them."""
    return np.argsort(dd, kind="stable")[-max(1, round(0.05 * len(dd))) :]


def concentration(values: dict[str, float]) -> tuple[float, float]:
    """Return (share of the five largest, Herfindahl index) of gross values."""
    gross = np.array(sorted((abs(v) for v in values.values()), reverse=True))
    if gross.sum() <= 0.0:
        return 0.0, 0.0
    w = gross / gross.sum()
    return float(w[:5].sum()), float((w**2).sum())


@dataclass(frozen=True)
class Simulation:
    """Simulated factor paths (paths, horizon, factors), their daily volatility forecasts and
    the seeds of each exposure's idiosyncratic draws: `unit` gives the same draws for a
    holding whatever account or use asks."""

    paths: np.ndarray
    vol: np.ndarray
    cols: dict[str, int]
    exposures: tuple[Exposure, ...]
    seeds: tuple[np.random.SeedSequence, ...]

    def unit(self, j: int, base: str) -> np.ndarray:
        """Return `unit_path` of exposure `j` in `base`."""
        rng = np.random.default_rng(self.seeds[j])
        return unit_path(self.exposures[j], self.paths, self.cols, base, rng)


def simulate(exposures: list[Exposure], frame: pd.DataFrame, as_of: date,
             settings: engine.EngineSettings | None = None, seed: int = engine.DEFAULT_SEED,
             ) -> Simulation:  # fmt: skip
    """Return the factor simulation over the longest horizon from the factor returns `frame`
    known on `as_of` (columns from `needed_factors`, from `factor_frame`)."""
    settings = settings or engine.EngineSettings()
    if len(frame) and frame.index[-1] > pd.Timestamp(as_of):
        raise DataError(f"factor returns after the as-of date {as_of} were passed")
    seeds = np.random.SeedSequence(seed).spawn(len(exposures) + 1)
    paths, vol = engine.simulate(frame.to_numpy(dtype="float64"), max(engine.HORIZONS.values()),
                                 settings, np.random.default_rng(seeds[0]))  # fmt: skip
    return Simulation(paths, vol, {n: i for i, n in enumerate(frame.columns)},
                      tuple(exposures), tuple(seeds[1:]))  # fmt: skip


def outlook(
    books: list[Book],
    exposures: list[Exposure],
    frame: pd.DataFrame,
    cash_rates: dict[tuple[str, str], float],
    as_of: date,
    settings: engine.EngineSettings | None = None,
    seed: int = engine.DEFAULT_SEED,
) -> list[BookOutlook]:
    """Return each book's outlook from the factor returns `frame` known on `as_of` (columns
    from `needed_factors`, from `factor_frame`). `cash_rates[(currency, base)]` converts cash at
    the start. The same simulated factors and idiosyncratic draws serve every book, so a stock
    held in two accounts moves the same way in both."""
    sim = simulate(exposures, frame, as_of, settings, seed)
    paths, cols, unit = sim.paths, sim.cols, sim.unit

    def cash_value(b: Book) -> tuple[float, np.ndarray]:
        start, value = 0.0, np.zeros(paths.shape[:2])
        for currency, amount in b.cash.items():
            in_base = amount * (1.0 if currency == b.base else cash_rates[(currency, b.base)])
            start += in_base
            value = value + in_base * cash_path(currency, b.base, paths, cols)
        return start, value

    starts, values = [], []
    for b in books:
        start, value = cash_value(b)
        for j, e in enumerate(exposures):
            if e.key in b.values:
                start += b.values[e.key]
                value = value + b.values[e.key] * unit(j, b.base)
        if start <= 0.0:
            raise DataError(f"{b.name}: the modelled value at the start is not positive")
        starts.append(start)
        values.append(value)

    out = []
    ones = np.ones((paths.shape[0], 1))
    for b, start, value in zip(books, starts, values, strict=True):
        cuts = {name: peak_trough(value, start, h) for name, h in engine.HORIZONS.items()}
        value_full = np.concatenate([start * ones, value], axis=1)
        share: dict[str, dict[str, float]] = {name: {} for name in engine.HORIZONS}
        parts = [(CASH, cash_path(c, b.base, paths, cols),
                  a * (1.0 if c == b.base else cash_rates[(c, b.base)]))
                 for c, a in b.cash.items()]  # fmt: skip
        parts += [(e.key, unit(j, b.base), b.values[e.key])
                  for j, e in enumerate(exposures) if e.key in b.values]  # fmt: skip
        for key, path, amount in parts:
            unit_full = np.concatenate([ones, path], axis=1)
            for name, (dd, peak, trough) in cuts.items():
                t = _tail(dd)
                fall = amount * (unit_full[t, peak[t]] - unit_full[t, trough[t]])
                share[name][key] = share[name].get(key, 0.0) + float(
                    (fall / value_full[t, peak[t]]).mean()
                )
        summary = engine.summarise(path_returns(value, start), engine.HORIZONS)
        for name, h in summary.items():
            total = h.worst_5pct_average_drawdown
            share[name] = {k: (v / total if total > 0 else 0.0) for k, v in share[name].items()}
        top5, hhi = concentration(b.values)
        gross = sum(abs(v) for v in b.values.values()) + b.left_out
        out.append(BookOutlook(b.name, b.base, start, summary, share, top5, hhi,
                               b.left_out / gross if gross > 0 else 0.0))  # fmt: skip
    return out
