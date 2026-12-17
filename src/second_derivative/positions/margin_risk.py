"""Margin on the owner's margin accounts (phase 3c-ii step 6; spec/09c "Leverage and
liquidation"; choices and the gate-part-1 test in `spec/decisions.md` 2026-12-17, written
before any comparison).

The broker's maintenance requirement is modelled as a scale factor times FINRA Rule 4210's
minimums on the stocks and ETFs held (25% of long value, 30% of short value). IBKR's own house
requirements are not published in a form this code can read, so the scale is calibrated per
account on the first margin reading taken while the markets were shut, paired with the Flex
report of that day's close; every later such pair tests the model (gate part 1: within
`TOLERANCE` of IBKR's requirement). Positions the model does not cover (options, bonds,
futures, crypto) enter only through that scale and never move.

From the latest snapshot: the falls in the S&P 500, the TSX and each large holding that bring
excess liquidity down to 10% of the requirement (the warning) and to 0 (liquidation), under
the calibrated requirement and the house-stress one (`HOUSE_STRESS_SCALE` times it); the
chance of each by horizon on the step-5 simulation, tested at an estimated intraday low; and
the event library's S&P 500 declines replayed on today's holdings (factor proxies where a
holding did not yet trade, labelled). Description, not a tested forecast.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from second_derivative.conventions.calendar import is_trading_day, trading_days
from second_derivative.portfolio import engine
from second_derivative.portfolio import margin as mg
from second_derivative.positions import relative as rel
from second_derivative.positions.model import MarginReading, Snapshot
from second_derivative.positions.outlook import Exposure, Simulation

LONG_RATE = 0.25  # FINRA Rule 4210(c)(1): long stock
SHORT_RATE = 0.30  # FINRA Rule 4210(c)(2)(B): short stock at $5 or more
HOUSE_STRESS_SCALE = mg.HOUSE_STRESS / mg.MAINTENANCE  # 40% instead of 25%, as in 3c-i
WARNING_SHARE = mg.WARNING_SHARE
TOLERANCE = 0.10  # gate part 1: |model - IBKR| within 10% of IBKR's requirement
GATE_PAIRS = 5  # later pairs needed per margin account before the gate can be met
MARKET_OPEN, MARKET_CLOSE = time(9, 30), time(16, 0)
LARGE_SHARE = 0.10  # a holding with this share of the account's gross value is shocked alone
MAX_SHORT_RISE = 5.0  # a short is shocked by a rise of up to 500%
STEP = 0.0005  # grid step of the shock search (fraction)


def rate(value: float) -> float:
    """Return the FINRA minimum for a position worth `value` (negative = short)."""
    return LONG_RATE if value >= 0.0 else SHORT_RATE


def pair_date(read_at: datetime) -> date | None:
    """Return the NYSE trading day whose close a margin reading reflects: the reading's day
    after 16:00 ET, else the trading day before; None if read while the market was open
    (prices then differ from the snapshot's). `read_at` is New York time."""
    day, clock = read_at.date(), read_at.time()
    if is_trading_day(day):
        if MARKET_OPEN <= clock < MARKET_CLOSE:
            return None
        if clock >= MARKET_CLOSE:
            return day
    before = trading_days(day - timedelta(days=10), day - timedelta(days=1))
    return before[-1]


@dataclass(frozen=True)
class Pair:
    """One account's margin reading beside the snapshot of the same close (base currency)."""

    report_date: date
    account_key: str
    model_requirement: float  # FINRA minimums on the snapshot's stocks and ETFs, unscaled
    broker_requirement: float
    broker_excess: float | None
    broker_net_liquidation: float | None
    snapshot_net_liquidation: float | None


def model_requirement(snapshot: Snapshot, account_key: str) -> float:
    """Return the FINRA-minimum requirement on the account's stocks and ETFs (base currency)."""
    values = [p.position_value * p.fx_to_base for p in snapshot.positions
              if p.account_key == account_key and p.asset_category == "STK"]  # fmt: skip
    return float(sum(rate(v) * abs(v) for v in values))


def pairs(snapshots: Sequence[Snapshot], readings: Sequence[MarginReading]) -> list[Pair]:
    """Return every (reading, account) with a snapshot of the reading's close and a positive
    requirement, in reading order. A reading taken while the market was open is not paired."""
    by_date = {s.report_date: s for s in snapshots}
    out = []
    for reading in sorted(readings, key=lambda r: r.read_at):
        day = pair_date(reading.read_at)
        snap = by_date.get(day) if day is not None else None
        if snap is None or day is None:
            continue
        nlv = {a.account_key: a.net_liquidation for a in snap.accounts}
        for m in reading.accounts:
            if m.maintenance_requirement is None or m.maintenance_requirement <= 0.0:
                continue
            if m.account_key not in nlv:
                continue
            out.append(Pair(day, m.account_key, model_requirement(snap, m.account_key),
                            m.maintenance_requirement, m.excess_liquidity, m.net_liquidation,
                            nlv[m.account_key]))  # fmt: skip
    return out


@dataclass(frozen=True)
class Calibration:
    """An account's scale (IBKR's requirement over the FINRA minimums) and its later checks:
    (date, relative error of the scaled model against IBKR's requirement)."""

    account_key: str
    scale: float
    calibrated_on: date
    checks: tuple[tuple[date, float], ...]

    @property
    def gate(self) -> str:
        """'met', 'not met' or 'pending' (fewer than `GATE_PAIRS` later pairs, all within)."""
        if any(abs(e) > TOLERANCE for _, e in self.checks):
            return "not met"
        return "met" if len(self.checks) >= GATE_PAIRS else "pending"


def calibrate(found: Sequence[Pair]) -> dict[str, Calibration]:
    """Return each account's calibration from its first pair with a positive model
    requirement; every later pair (a later close) is a check."""
    out: dict[str, Calibration] = {}
    for p in found:
        if p.model_requirement <= 0.0:
            continue
        c = out.get(p.account_key)
        if c is None:
            out[p.account_key] = Calibration(p.account_key,
                                             p.broker_requirement / p.model_requirement,
                                             p.report_date, ())  # fmt: skip
        elif p.report_date > c.calibrated_on and p.report_date not in {d for d, _ in c.checks}:
            error = (c.scale * p.model_requirement - p.broker_requirement) / p.broker_requirement
            out[p.account_key] = Calibration(c.account_key, c.scale, c.calibrated_on,
                                             (*c.checks, (p.report_date, error)))  # fmt: skip
    return out


@dataclass(frozen=True)
class Line:
    """A stock or ETF in the account: value in base currency (negative = short), its
    exposure (None: not measured, it never moves) and its single-factor beta to its own
    market (step 4, shrunk: the whole move with the market, sector included)."""

    key: str
    value: float
    exposure: Exposure | None
    beta: float = 0.0


@dataclass(frozen=True)
class Account:
    """A margin account at the snapshot: equity (net liquidation, base currency), its stock
    and ETF lines and the calibrated scale."""

    key: str
    base: str
    equity: float
    lines: tuple[Line, ...]
    scale: float

    def requirement(self, values: np.ndarray, stress: bool = False) -> np.ndarray:
        """Requirement for line values `values` (..., lines), base currency."""
        rates = np.where(values >= 0.0, LONG_RATE, SHORT_RATE)
        factor = self.scale * (HOUSE_STRESS_SCALE if stress else 1.0)
        out: np.ndarray = factor * (rates * np.abs(values)).sum(axis=-1)
        return out

    def values(self) -> np.ndarray:
        return np.array([ln.value for ln in self.lines])


def excess_share(account: Account, values: np.ndarray, stress: bool = False) -> np.ndarray:
    """Return excess liquidity over the requirement for line values `values` (..., lines);
    the equity moves by the change in the lines' value. inf where nothing is required."""
    equity = account.equity + (values - account.values()).sum(axis=-1)
    req = account.requirement(values, stress)
    out: np.ndarray = np.where(req > 0.0, (equity - req) / np.where(req > 0.0, req, 1.0),
                               np.inf)  # fmt: skip
    return out


def move_to(account: Account, moved: Callable[[np.ndarray], np.ndarray], level: float,
            top: float = 1.0, stress: bool = False) -> float | None:  # fmt: skip
    """Return the smallest shock x in [0, `top`] (grid `STEP`) at which excess liquidity
    falls to `level` x the requirement, given `moved(x)` = line values (len(x), lines); None
    if it never does within `top`."""
    grid = np.arange(0.0, top + STEP / 2, STEP)
    hit = excess_share(account, moved(grid), stress) <= level
    return float(grid[np.argmax(hit)]) if hit.any() else None


def beta_to(ln: Line, market: str, cross: float) -> float:
    """Beta of a line to a fall in `market` ("sp500" or the TSX column): its single beta if
    that is its market, else that times `cross` (its market's beta to the shocked one)."""
    if ln.exposure is None:
        return 0.0
    return ln.beta * (1.0 if ln.exposure.market == market else cross)


def market_move(account: Account, market: str, cross: float) -> Callable[[np.ndarray],
                                                                         np.ndarray]:  # fmt: skip
    """Return line values after `market` falls by x (FX unchanged, sectors with the market)."""
    v = account.values()
    b = np.array([beta_to(ln, market, cross) for ln in account.lines])

    def moved(x: np.ndarray) -> np.ndarray:
        out: np.ndarray = v[None, :] * (1.0 - b[None, :] * x[:, None])
        return out

    return moved


def holding_move(account: Account, i: int) -> Callable[[np.ndarray], np.ndarray]:
    """Return line values after line `i` moves against the account by x: a long falls x, a
    short rises x."""
    v = account.values()
    sign = -1.0 if v[i] >= 0.0 else 1.0

    def moved(x: np.ndarray) -> np.ndarray:
        out = np.broadcast_to(v, (len(x), len(v))).copy()
        out[:, i] = v[i] * (1.0 + sign * x)
        return out

    return moved


def large_lines(account: Account) -> list[int]:
    """Indices of lines worth at least `LARGE_SHARE` of the account's gross line value."""
    gross = np.abs(account.values())
    if gross.sum() <= 0.0:
        return []
    return [i for i in np.argsort(-gross) if gross[i] / gross.sum() >= LARGE_SHARE]


@dataclass(frozen=True)
class Shock:
    """Moves that bring the warning and liquidation, normal and house-stress (fractions;
    None = not within the range searched)."""

    label: str
    warning: float | None
    liquidation: float | None
    warning_stress: float | None
    liquidation_stress: float | None


def shocks(account: Account, tsx_on_sp: float, sp_on_tsx: float) -> list[Shock]:
    """Return the S&P 500, TSX and large-holding shocks for `account`."""
    out = []
    cases: list[tuple[str, Callable[[np.ndarray], np.ndarray], float]] = [
        ("S&P 500 falls", market_move(account, "sp500", tsx_on_sp), 1.0),
    ]
    if any(ln.exposure is not None and ln.exposure.market != "sp500" for ln in account.lines):
        tsx = next(ln.exposure.market for ln in account.lines
                   if ln.exposure is not None and ln.exposure.market != "sp500")  # fmt: skip
        cases.append(("TSX falls", market_move(account, tsx, sp_on_tsx), 1.0))
    for i in large_lines(account):
        ln = account.lines[i]
        short = ln.value < 0.0
        cases.append((f"{ln.key} {'rises' if short else 'falls'}", holding_move(account, i),
                      MAX_SHORT_RISE if short else 1.0))  # fmt: skip
    for label, moved, top in cases:
        out.append(Shock(label,
                         move_to(account, moved, WARNING_SHARE, top),
                         move_to(account, moved, 0.0, top),
                         move_to(account, moved, WARNING_SHARE, top, stress=True),
                         move_to(account, moved, 0.0, top, stress=True)))  # fmt: skip
    return out


@dataclass(frozen=True)
class Chances:
    """P(warning) and P(liquidation) by horizon, normal and house-stress (0-1)."""

    warning: dict[str, float]
    liquidation: dict[str, float]
    warning_stress: dict[str, float]
    liquidation_stress: dict[str, float]


def chances(account: Account, sim: Simulation, cash_base: float, loan_rate_pct: float,
            excursion_draws: np.ndarray, sp500_beta: np.ndarray) -> Chances:  # fmt: skip
    """Return the chance of the warning and of liquidation by horizon along the simulated
    paths. Lines move with `sim.unit` (base currency); a negative cash balance `cash_base`
    grows at `loan_rate_pct` a year (252 days), a positive one earns nothing, and positions the
    model does not cover, and cash, stay at their value (FX unchanged on them).
    Intraday: the equity at the low = the lower of the previous and the day's close, minus the
    net S&P 500-beta exposure (`sp500_beta` per line) x the S&P 500's volatility forecast x
    `excursion_draws` (paths, days), the 3c-i excursion below the close in volatilities."""
    n_paths, horizon = sim.paths.shape[:2]
    j_of = {e.key: j for j, e in enumerate(sim.exposures)}
    lines_value = np.zeros((n_paths, horizon))
    req = np.zeros((n_paths, horizon))  # unscaled FINRA minimums; a line keeps its sign
    exposure = np.zeros((n_paths, horizon))
    for ln, beta in zip(account.lines, sp500_beta, strict=True):
        v = (ln.value * sim.unit(j_of[ln.exposure.key], account.base)
             if ln.exposure is not None else np.full((n_paths, horizon), ln.value))  # fmt: skip
        lines_value += v
        req += rate(ln.value) * np.abs(v)
        exposure += beta * v
    growth = (1.0 + loan_rate_pct / 100.0) ** (np.arange(1, horizon + 1) / 252.0) - 1.0
    interest = min(cash_base, 0.0) * growth  # negative: the loan grows
    other = account.equity - account.values().sum()  # cash and positions not modelled
    equity = other + interest[None, :] + lines_value
    prev = np.concatenate([np.full((n_paths, 1), account.equity), equity[:, :-1]], axis=1)
    sp_vol = sim.vol[:, :, sim.cols["sp500"]]
    low = np.minimum(prev, equity) - np.abs(exposure) * sp_vol * excursion_draws
    out = {}
    for stress in (False, True):
        required = account.scale * (HOUSE_STRESS_SCALE if stress else 1.0) * req
        for name, level in (("warning", WARNING_SHARE), ("liquidation", 0.0)):
            breach = (low - required) <= level * required
            first = np.where(breach.any(axis=1), np.argmax(breach, axis=1), horizon)
            out[(name, stress)] = {h: float(np.mean(first < d))
                                   for h, d in engine.HORIZONS.items()}  # fmt: skip
    return Chances(out[("warning", False)], out[("liquidation", False)],
                   out[("warning", True)], out[("liquidation", True)])  # fmt: skip


@dataclass(frozen=True)
class Replay:
    """One S&P 500 decline replayed on today's account: the account's equity change (a
    fraction of today's equity), excess liquidity over the requirement at the trough, and how
    many lines used a factor proxy (the holding did not trade then)."""

    peak: date
    trough: date
    market_depth: float
    equity_change: float
    excess_share: float
    excess_share_stress: float
    proxies: int


def _window_return(daily: pd.Series | None, peak: pd.Timestamp, trough: pd.Timestamp,
                   ) -> float | None:  # fmt: skip
    if daily is None or daily.empty or daily.index[0] > peak:
        return None
    inside = daily[(daily.index > peak) & (daily.index <= trough)]
    return float(np.prod(1.0 + inside.to_numpy()) - 1.0)


def replay(account: Account, own: dict[str, pd.Series], factors: dict[str, pd.Series],
           sp500_close: pd.Series, tsx_on_sp: float) -> list[Replay]:  # fmt: skip
    """Return each S&P 500 down leg of 10%+ (`relative.episodes`' windows) replayed on the
    account's lines: a holding's own total return over the window if it traded before the
    peak (`own[key]`, local currency), else its factor model on the factors' returns (its
    two-factor model if the sector ETF traded then, else its single beta; the TSX through
    `tsx_on_sp` before it traded);
    lines not measured stay. FX unchanged; only the window's end is tested, not its path."""
    out = []
    for peak, trough, depth, _ in rel._windows(sp500_close):
        sp = _window_return(factors.get("sp500"), peak, trough)
        if sp is None:
            continue
        new = account.values().copy()
        proxies = 0
        for i, ln in enumerate(account.lines):
            e = ln.exposure
            if e is None:
                continue
            r = _window_return(own.get(e.key), peak, trough)
            if r is None:
                proxies += 1
                market = sp if e.market == "sp500" else _window_return(
                    factors.get(e.market), peak, trough)  # fmt: skip
                if market is None:
                    market = tsx_on_sp * sp
                sector = (_window_return(factors.get(e.sector), peak, trough)
                          if e.sector is not None else None)  # fmt: skip
                if sector is not None and e.beta_sector is not None:
                    r = e.beta_market * market + e.beta_sector * (sector - sp)
                else:
                    r = ln.beta * market  # the single beta carries the sector's move
            new[i] = ln.value * (1.0 + max(r, -1.0))
        change = float((new - account.values()).sum())
        out.append(Replay(peak.date(), trough.date(), depth, change / account.equity,
                          float(excess_share(account, new)),
                          float(excess_share(account, new, stress=True)), proxies))  # fmt: skip
    return out
