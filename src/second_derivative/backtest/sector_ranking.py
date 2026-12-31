"""Sector risk ranking: its pre-2000 gate (`reports/sector_ranking_v1.md`).

Each month-end the sectors are ordered by the equal average of two ranks, volatility and
current drawdown against the market, and compared with their worst fall against the market over
the next 252 trading days. Design and conditions: spec/decisions.md 2026-12-29. `standing` is
the order on any date, for the web app; it reads no outcome."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from statistics import NormalDist

import duckdb
import numpy as np
import pandas as pd

from second_derivative.backtest.window import TRAINING
from second_derivative.errors import DataError
from second_derivative.provenance import library_versions
from second_derivative.sectors import inputs as si
from second_derivative.sectors.registry import SectorConfig, load_sectors
from second_derivative.validation.metrics import ranks, spearman_ic

DAYS = 252
MIN_SECTORS = 10
SOURCE_LAG = 75  # calendar days until the stored industry file covers a day
ONE_DAY = 1
NW_LAG = 12
MAX_P = 0.05
SEED = 20261230
SHUFFLES = 200
FALL = 0.20
END = pd.Timestamp(TRAINING.grid_end)
DECADES = (1970, 1980, 1990)
RANKING, STATIC = "ranking", "fixed list"


@dataclass(frozen=True)
class Panel:
    """Month-ends by sector: the inputs and the outcome (NaN where a sector has no full
    history), as risk (more = riskier) and as the worst fall in log points."""

    volatility: pd.DataFrame
    drawdown: pd.DataFrame
    fixed: pd.DataFrame  # average of the volatilities of every day so far
    outcome: pd.DataFrame


@dataclass(frozen=True)
class Result:
    """One ordering's monthly rank correlations with the outcome."""

    monthly: pd.Series
    mean: float
    p: float  # one-sided, mean above 0
    decades: dict[int, float]
    top: float  # share of the riskiest third that fell 20% against the market
    bottom: float


@dataclass(frozen=True)
class Check:
    """One condition of the gate, the numbers behind it and whether it is met."""

    name: str
    result: str
    met: bool


def levels_on(con: duckdb.DuckDBPyConnection, as_of: date) -> tuple[pd.DataFrame, pd.Series]:
    """Return the sectors' and the market's daily total-return indices as known on `as_of`."""
    sectors: Mapping[str, SectorConfig] = {c.id: c for c in load_sectors()}
    levels = pd.DataFrame({k: si.sector_level(con, c, as_of) for k, c in sectors.items()})
    return levels, si.market_level(con, as_of)


def load_levels(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.Series]:
    """Return the sectors' and the market's daily total-return indices up to 1999."""
    levels, market = levels_on(con, TRAINING.label_as_of)
    return levels.loc[:END], market.loc[:END]


def _daily(levels: pd.DataFrame, market: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return the sectors' daily returns and their log level against the market."""
    if not levels.index.isin(market.index).all():
        raise DataError("a sector has a return on a day without a market return")
    returns = levels.pct_change(fill_method=None).to_numpy()
    against = np.log(levels.to_numpy()) - np.log(market.reindex(levels.index).to_numpy())[:, None]
    return returns, against


def _inputs(returns: np.ndarray, against: np.ndarray, e: int) -> tuple[np.ndarray, np.ndarray]:
    """Return each sector's volatility and drawdown against the market over the 252 days to row
    `e` (NaN without a full year)."""
    window, past = returns[e - DAYS + 1 : e + 1], against[e - DAYS + 1 : e + 1]
    ok = ~np.isnan(window).any(axis=0)
    vol = np.where(ok, window.std(axis=0, ddof=1), np.nan)
    return vol, np.where(ok, past.max(axis=0) - past[-1], np.nan)


def _known_row(days: pd.DatetimeIndex, on: pd.Timestamp, lag_days: int) -> int:
    """Return the row of the last day known `lag_days` calendar days before `on`."""
    e = int(days.searchsorted(on - pd.Timedelta(days=lag_days), side="right")) - 1
    if e < DAYS:
        raise DataError(f"{on:%Y-%m-%d}: less than a year of history")
    return e


@dataclass(frozen=True)
class Standing:
    """The order on some dates (rows) by sector: `score` is the average of the two ranks, more =
    riskier; `last_day` the newest day each row uses."""

    score: pd.DataFrame
    volatility: pd.DataFrame
    drawdown: pd.DataFrame
    last_day: pd.Series


def standing(
    levels: pd.DataFrame, market: pd.Series, dates: Sequence[pd.Timestamp],
    lag_days: int = SOURCE_LAG,
) -> Standing:  # fmt: skip
    """Return the sectors' order on each of `dates`, from the days known `lag_days` calendar
    days earlier: the inputs `panel` tests, without any outcome."""
    returns, against = _daily(levels, market)
    days = pd.DatetimeIndex(levels.index)
    rows = [_known_row(days, t, lag_days) for t in dates]
    pairs = [_inputs(returns, against, e) for e in rows]
    index = pd.DatetimeIndex(list(dates))
    vol, dd = (pd.DataFrame([p[k] for p in pairs], index=index, columns=levels.columns)
               for k in (0, 1))  # fmt: skip
    few = vol.notna().sum(axis=1).min()
    if few < MIN_SECTORS:
        raise DataError(f"{few} sectors with full history")
    return Standing(_order(vol, dd), vol, dd, pd.Series(days[rows], index=index))


def panel(
    levels: pd.DataFrame, market: pd.Series, lag_days: int, first_year: int = DECADES[0]
) -> Panel:
    """Return the inputs known `lag_days` calendar days before each month-end from `first_year` and
    the outcome over the next 252 trading days. Only month-ends whose 252 days are in the data."""
    returns, rel = _daily(levels, market)
    days = pd.DatetimeIndex(levels.index)
    usual = pd.DataFrame(returns).rolling(DAYS).std().expanding().mean().to_numpy()
    last = np.flatnonzero(np.r_[days.month[1:] != days.month[:-1], False])
    rows = last[(days.year[last] >= first_year) & (last + DAYS < len(days))]
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("vol", "dd", "fixed", "fall")}
    for i in rows:
        e = _known_row(days, days[i], lag_days)
        vol, dd = _inputs(returns, rel, e)
        ahead = rel[i + 1 : i + DAYS + 1] - rel[i]
        ok = ~np.isnan(vol) & ~np.isnan(ahead).any(axis=0)
        out["vol"].append(np.where(ok, vol, np.nan))
        out["dd"].append(np.where(ok, dd, np.nan))
        out["fixed"].append(np.where(ok, usual[e], np.nan))
        out["fall"].append(np.where(ok, np.maximum(-ahead.min(axis=0), 0.0), np.nan))
        if ok.sum() < MIN_SECTORS:
            raise DataError(f"{days[i]:%Y-%m-%d}: {ok.sum()} sectors with full history")
    frames = {k: pd.DataFrame(v, index=days[rows], columns=levels.columns) for k, v in out.items()}
    return Panel(frames["vol"], frames["dd"], frames["fixed"], frames["fall"])


def _order(volatility: pd.DataFrame, drawdown: pd.DataFrame) -> pd.DataFrame:
    return (volatility.rank(axis=1) + drawdown.rank(axis=1)) / 2.0


def ranking(p: Panel) -> pd.DataFrame:
    """Return the equal average of each month's volatility and drawdown ranks (1 = least)."""
    return _order(p.volatility, p.drawdown)


def mean_test(x: np.ndarray, lag: int = NW_LAG) -> tuple[float, float]:
    """Return the mean of `x` and the one-sided p that it is above 0, with a Newey-West
    (Bartlett) variance of `lag` lags."""
    n, d = len(x), x - x.mean()
    var = float(d @ d) / n
    for k in range(1, min(lag, n - 1) + 1):
        var += 2.0 * (1.0 - k / (lag + 1.0)) * float(d[k:] @ d[:-k]) / n
    if var <= 0:
        raise DataError("mean_test: no variance")
    mean = float(x.mean())
    return mean, 1.0 - NormalDist().cdf(mean / (var / n) ** 0.5)


def score(order: pd.DataFrame, outcome: pd.DataFrame) -> Result:
    """Return how well one ordering ranked the outcome."""
    ic, top, bottom = [], [], []
    for o, y in zip(order.to_numpy(), outcome.to_numpy(), strict=True):
        ok = ~np.isnan(y)
        a, b = o[ok], y[ok]
        ic.append(spearman_ic(a, b))
        fell = 1.0 - np.exp(-b) >= FALL
        third, by = len(a) // 3, np.argsort(ranks(a), kind="stable")
        bottom.append(fell[by[:third]].mean())
        top.append(fell[by[-third:]].mean())
    monthly = pd.Series(ic, index=order.index)
    mean, p = mean_test(monthly.to_numpy())
    year = pd.DatetimeIndex(order.index).year
    decades = {int(d): float(monthly[year // 10 * 10 == d].mean())
               for d in sorted(set(year // 10 * 10))}  # fmt: skip
    return Result(monthly, mean, p, decades, float(np.mean(top)), float(np.mean(bottom)))


def placebo(
    order: pd.DataFrame, outcome: pd.DataFrame, rng: np.random.Generator, draws: int = SHUFFLES
) -> np.ndarray:
    """Return the mean rank correlation of each of `draws` draws in which, year by year, the
    sectors' outcomes are handed to other sectors (those present all year)."""
    y = outcome.to_numpy()
    year = pd.DatetimeIndex(outcome.index).year
    out = []
    for _ in range(draws):
        z = y.copy()
        for k in np.unique(year):
            rows = np.flatnonzero(year == k)
            cols = np.flatnonzero(~np.isnan(y[rows]).any(axis=0))
            z[np.ix_(rows, cols)] = y[np.ix_(rows, rng.permutation(cols))]
        pairs = zip(order.to_numpy(), z, strict=True)
        out.append(np.mean([spearman_ic(a[~np.isnan(b)], b[~np.isnan(b)]) for a, b in pairs]))
    return np.array(out)


def orders(p: Panel) -> dict[str, pd.DataFrame]:
    """Return every ordering that is scored, by name."""
    return {
        RANKING: ranking(p), STATIC: p.fixed,
        "volatility alone": p.volatility, "drawdown alone": p.drawdown,
    }  # fmt: skip


def gate(results: Mapping[str, Result]) -> list[Check]:
    """Return the three conditions, from the results at the source's lag."""
    r, fixed = results[RANKING], results[STATIC]
    return [
        Check(
            f"Rank correlation above 0 (one-sided p < {MAX_P:.2f})",
            f"{r.mean:.3f}, p {_p(r.p)}",
            r.mean > 0 and r.p < MAX_P,
        ),
        Check(
            "Above 0 in each decade",
            ", ".join(f"{d}s {v:.3f}" for d, v in r.decades.items()),
            all(v > 0 for v in r.decades.values()),
        ),
        Check(
            "Better than a fixed list of risky sectors",
            f"{r.mean:.3f} against {fixed.mean:.3f}",
            r.mean > fixed.mean,
        ),
    ]


def _p(v: float) -> str:
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def build_report(
    at_source: Mapping[str, Result], one_day: Mapping[str, Result], shuffled: np.ndarray,
    outcome: pd.DataFrame, generated_at: datetime, snapshot: str, code: str,
) -> str:  # fmt: skip
    """Return the gate report."""
    checks = gate(at_source)
    passed = all(c.met for c in checks)
    n = outcome.notna().sum(axis=1)
    low, high = np.quantile(shuffled, (0.025, 0.975))
    lines = [
        "# Sector risk ranking: gate before 2000",
        "",
        "Generated by `uv run sd sector-ranking`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{code}`; seed {SEED}",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {', '.join(f'{k} {v}' for k, v in library_versions().items())}",
        f"- {len(outcome)} month-ends, {outcome.index[0]:%Y-%m} to {outcome.index[-1]:%Y-%m}, "
        f"{n.min()} to {n.max()} sectors each",
        "",
        f"**Gate: {'passed' if passed else 'NOT passed'}.** Design and conditions fixed before "
        "any number (spec/decisions.md 2026-12-29). The idea came from the same industries' "
        "data, so this is no independent evidence.",
        "",
        "| Condition | Result | Met |",
        "|---|---|---|",
        *(f"| {c.name} | {c.result} | {'yes' if c.met else '**no**'} |" for c in checks),
        "",
        "## Every ordering",
        "",
        "Mean monthly rank correlation with the worst fall against the market over the next 252 "
        f"trading days, and the share that fell {FALL:.0%} against it.",
        "",
        "| Ordering | Inputs end | Mean | p | 1970s | 1980s | 1990s | Riskiest third fell "
        "| Safest third fell |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for when, results in ((f"{SOURCE_LAG} days before", at_source), ("1 day before", one_day)):
        for name, r in results.items():
            by = " | ".join(f"{r.decades[d]:.3f}" for d in DECADES)
            lines.append(
                f"| {name} | {when} | {r.mean:.3f} | {_p(r.p)} | {by} | {r.top:.0%} "
                f"| {r.bottom:.0%} |"
            )
    return "\n".join([
        *lines,
        "",
        f"Placebo, outcomes handed to other sectors year by year ({len(shuffled)} draws): mean "
        f"{shuffled.mean():+.3f}, 95% between {low:+.3f} and {high:+.3f}.",
        "",
        "## Limits",
        "",
        "- The 252-day outcomes of neighbouring months overlap, so there are about "
        f"{len(outcome) // 12} independent years.",
        "- It orders sectors by how far they may fall against the market. It says nothing about "
        "when, nor about returns.",
        "- Sectors here are groups of French's industries, not today's funds.",
        "",
    ])  # fmt: skip
