"""M7, pooled discovery (spec/10 §10c.5 and "Hurdles in Monte Carlo terms").

The tier hurdles are tested on the pooled discovery samples: US 1970-1989 plus the discovery
markets. The pooled statistic is the event-weighted average AUC over the samples; its null comes
from multivariate IAAFT surrogates of every sample's indicator at once (one set of phases, so
the cross-market correlation of the indicators is kept). This module checks that test the way
the US-only study (`simulation_study.py`) checks the single-sample one.

Each run is one indicator in one synthetic world of correlated markets on a common calendar of
360 months (like 1970-1999), after a ten-year burn-in:
- Markets: weekly GARCH(1,1) with Student-t(5) shocks (as in the US-only study) whose shocks
  share a common factor (`ret_corr`), each with its own volatility; the US label uses weekly
  closes and a 10% drop, the other markets' labels use monthly *averages* and their own
  threshold T_m, like the OECD data.
- Indicators: one per market, AR(1) with the persistence of a real indicator and innovations
  correlated across markets (`ind_corr`, drawn per run from `IND_CORRS`). Regime nulls share
  one hidden chain across markets (the worst case for correlated level shifts).
- Signals drive their own market (as in the US-only study); nulls are unrelated to every market.
- Samples: the US for months 0-239 (1970-1989); the other markets for their real pre-2000 span.

Weights: each sample's AUC counts in proportion to its number of events (positive label spells)
in the sample, which is what its precision depends on. The weights depend on the labels only,
so they are the same for the observed indicator and its surrogates.
"""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from second_derivative.backtest.labels import market_label
from second_derivative.errors import DataError
from second_derivative.indicators.normalize import expanding_percentile
from second_derivative.validation import bootstrap as bs
from second_derivative.validation import simulation_study as sim
from second_derivative.validation.metrics import auc
from second_derivative.validation.surrogates import iaaft, tail_p

Floats = NDArray[np.float64]

MONTHS = 360  # the common calendar, like 1970-1999
BURN_MONTHS = 120
WEEKS_PER_MONTH = 52 / 12
US_DISCOVERY_MONTHS = 240  # 1970-1989; US 1990-1999 is replication, not pooled
IND_CORRS = (0.3, 0.6, 0.9)  # cross-market correlation of the indicators' innovations


@dataclass(frozen=True)
class MarketSpec:
    """One sample of the pool: its volatility, label threshold and discovery months."""

    code: str
    vol: float  # annual volatility of weekly log returns in the synthetic world
    threshold: float  # label drop (US: from weekly closes; others: from monthly averages)
    first_month: int  # first month of its discovery sample (0 = 1970-01)
    last_month: int  # one past the last
    monthly_average: bool  # True: label on monthly averages (OECD data)


@dataclass(frozen=True)
class PooledSettings:
    """One pooled study's settings (recorded in the report)."""

    markets: tuple[MarketSpec, ...]
    ret_corr: float  # share of each weekly shock that is common to all markets
    surrogates: int = 999
    boot_reps: int = 200
    min_block_months: float = 12.0  # the label horizon: block lengths never go below it
    true_months: int = 3600  # one long world per signal run for its true pooled AUC


@dataclass(frozen=True)
class PooledRun:
    """One indicator tested on one synthetic pool."""

    kind: str
    phi: float
    strength: float
    seed: int
    ind_corr: float
    true_auc: float  # pooled AUC on a long independent world (0.5 for nulls)
    events: int  # positive spells across the samples
    label_corr: float  # average pairwise correlation of the labels (shared months)
    auc_pooled: float
    p_pooled: float
    auc_us: float
    p_us: float  # the US discovery sample alone, same months (for comparison)
    ci_lo: float  # calendar-block bootstrap 95% interval of the pooled AUC
    ci_hi: float


def _month_ends(months: int) -> NDArray[np.int64]:
    """Return the week index of each month's last week, after the burn-in."""
    m = np.arange(1, months + 1)
    return np.asarray(np.round(m * WEEKS_PER_MONTH).astype(np.int64) - 1, dtype=np.int64)


def indicators(
    kind: str, n: int, m: int, phi: float, ind_corr: float, rng: np.random.Generator
) -> Floats:
    """Return (n weeks, m markets) indicator values: AR(1) with unit variance, persistence
    phi and cross-correlated innovations; for "regime", plus one shared two-state level."""
    common = rng.normal(size=(n, 1))
    own = rng.normal(size=(n, m))
    e = (np.sqrt(ind_corr) * common + np.sqrt(1 - ind_corr) * own) * np.sqrt(1 - phi**2)
    x = np.empty((n, m))
    x[0] = rng.normal(size=m)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    if kind == "regime":
        # One hidden chain for every market, staying put with chance (1 + phi) / 2 so its
        # lag-1 autocorrelation is phi (as in `simulation_study.regime_null`).
        stay = rng.random(n) < (1.0 + phi) / 2.0
        state = np.empty(n)
        state[0] = float(rng.random() < 0.5)
        for t in range(1, n):
            state[t] = state[t - 1] if stay[t] else 1.0 - state[t - 1]
        x = x + 2.0 * state[:, None]
    return x


def markets(
    x: Floats, strength: float, vols: Floats, ret_corr: float, rng: np.random.Generator
) -> Floats:
    """Return weekly log closes (n + 1, m): GARCH(1,1) per market with t(5) shocks sharing a
    common factor; a signal's own lagged indicator scales its market's volatility and drift
    as in `simulation_study.market` (the variance updates on the base shock)."""
    n, m = x.shape
    var = vols**2 / 52
    a, b = 0.10, 0.85
    omega = var * (1 - a - b)
    scale = np.sqrt(5 / 3)
    z = (
        np.sqrt(ret_corr) * rng.standard_t(5, (n, 1)) / scale
        + np.sqrt(1 - ret_corr) * rng.standard_t(5, (n, m)) / scale
    )
    h = var.copy()
    e = np.empty((n, m))
    for t in range(n):
        if t > 0:
            h = omega + a * e[t - 1] ** 2 + b * h
        e[t] = np.sqrt(h) * z[t]
    lagged = np.vstack([np.zeros((1, m)), x[:-1]])
    r = sim.DRIFT - 0.0025 * strength * lagged + np.exp(0.35 * strength * lagged) * e
    return np.vstack([np.zeros((1, m)), np.cumsum(r, axis=0)])


@dataclass(frozen=True)
class World:
    """A pool's monthly features and labels on the common calendar."""

    feature: Floats  # (months, m) expanding percentile of the month-end indicator value
    labels: Floats  # (months, m) 0/1, NaN where unknown
    masks: NDArray[np.bool_]  # (months, m) the discovery months of each sample


def build_world(
    kind: str, phi: float, strength: float, ind_corr: float, settings: PooledSettings,
    months: int, rng: np.random.Generator, full: bool = False,
) -> World:  # fmt: skip
    """Return one synthetic pool of `months` months after the burn-in; `full` = every month
    is in every sample (for the long world that measures the true AUC)."""
    specs = settings.markets
    m = len(specs)
    total = BURN_MONTHS + months + 13
    ends = _month_ends(total)
    n = int(ends[-1]) + 1
    x = indicators(kind, n, m, phi, ind_corr, rng)
    signal = kind == "signal"
    vols = np.array([s.vol for s in specs])
    logp = markets(x if signal else np.zeros_like(x), strength if signal else 0.0, vols,
                   settings.ret_corr, rng)  # fmt: skip
    idx = pd.date_range("1960-01-01", periods=total, freq="MS")
    feature = np.empty((months, m))
    labels = np.empty((months, m))
    masks = np.zeros((months, m), dtype=bool)
    keep = slice(BURN_MONTHS, BURN_MONTHS + months)
    starts = np.r_[0, ends[:-1] + 1]
    for j, s in enumerate(specs):
        pct = expanding_percentile(pd.Series(x[ends, j], index=idx)).to_numpy()
        feature[:, j] = pct[keep]
        if s.monthly_average:
            closes = np.exp(logp[1:, j])
            level = np.array([closes[a : b + 1].mean() for a, b in zip(starts, ends, strict=True)])
            lab = market_label(pd.Series(level, index=idx), s.threshold).to_numpy()
        else:
            weekly = sim.drop_labels(logp[:, j], n - sim.H)
            lab = np.r_[weekly, np.full(sim.H, np.nan)][ends]
        labels[:, j] = lab[keep]
        if full:
            masks[:, j] = True
        else:
            masks[s.first_month : s.last_month, j] = True
    masks &= ~np.isnan(labels)
    return World(feature, labels, masks)


def _spells(y: Floats) -> int:
    return int(np.sum((y[1:] == 1) & (y[:-1] == 0)) + (y[0] == 1)) if len(y) else 0


def event_count(y: Floats, rows: NDArray[np.bool_]) -> int:
    """Return how many events (spells of 1) of the whole label series `y` have a week in `rows`.
    A week without a label ends a spell, so two events stay two when the weeks between them are
    unknown; a week merely left out of `rows` does not split one."""
    on = y == 1.0
    spell = np.cumsum(on & ~np.r_[False, on[:-1]])
    return len(np.unique(spell[on & rows]))


def pooled_auc(feature: Floats, labels: Floats, masks: NDArray[np.bool_]) -> float:
    """Return the event-weighted average AUC over the samples (columns) with both classes in
    their masked months; weight = number of positive spells there."""
    total = weight = 0.0
    for j in range(labels.shape[1]):
        y = labels[masks[:, j], j]
        if len(y) == 0 or y.min() == y.max():
            continue
        w = _spells(y)
        total += w * auc(y, feature[masks[:, j], j])
        weight += w
    if weight == 0:
        raise DataError("no sample has both classes")
    return total / weight


def label_corr(labels: Floats, masks: NDArray[np.bool_]) -> float:
    """Return the average correlation of the labels over every pair of samples, each pair on
    the months both cover (NaN if no pair has varying labels on shared months)."""
    vals = []
    m = labels.shape[1]
    for i in range(m):
        for j in range(i + 1, m):
            both = masks[:, i] & masks[:, j]
            a, b = labels[both, i], labels[both, j]
            if len(a) > 2 and a.std() > 0 and b.std() > 0:
                vals.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


def true_pooled_auc(
    phi: float, strength: float, ind_corr: float, settings: PooledSettings, rng: np.random.Generator
) -> float:
    """Return a signal's pooled AUC on one long independent world (every month counts)."""
    w = build_world("signal", phi, strength, ind_corr, settings, settings.true_months, rng,
                    full=True)  # fmt: skip
    return pooled_auc(w.feature, w.labels, w.masks)


def simulate_pooled(
    kind: str, phi: float, strength: float, seed: int, settings: PooledSettings
) -> PooledRun:
    """Return one run: build a pool, test its indicator on the pooled discovery samples."""
    rng = np.random.default_rng(seed)
    ind_corr = float(rng.choice(IND_CORRS))
    w = build_world(kind, phi, strength, ind_corr, settings, MONTHS, rng)
    obs = pooled_auc(w.feature, w.labels, w.masks)
    sur = iaaft(w.feature, settings.surrogates, rng, max_iter=50)
    null = np.array([pooled_auc(s, w.labels, w.masks) for s in sur])
    us = w.masks[:, 0]
    y_us, x_us = w.labels[us, 0], w.feature[us, 0]
    if y_us.min() == y_us.max():
        raise DataError("the US sample has one class only")
    auc_us = auc(y_us, x_us)
    null_us = np.array([auc(y_us, s[us, 0]) for s in sur])

    def stat(idx: NDArray[np.int64]) -> float:
        return pooled_auc(w.feature[idx], w.labels[idx], w.masks[idx])

    block = bs.block_length(w.feature, settings.min_block_months)  # Politis-White, all samples
    draws = bs.stationary_bootstrap(stat, MONTHS, block, settings.boot_reps, rng)
    lo, hi = bs.interval(draws)
    ta = true_pooled_auc(phi, strength, ind_corr, settings, rng) if kind == "signal" else 0.5
    events = sum(_spells(w.labels[w.masks[:, j], j]) for j in range(w.labels.shape[1]))
    return PooledRun(
        kind=kind, phi=phi, strength=strength, seed=seed, ind_corr=ind_corr, true_auc=ta,
        events=events, label_corr=label_corr(w.labels, w.masks), auc_pooled=obs,
        p_pooled=tail_p(obs, null), auc_us=auc_us, p_us=tail_p(auc_us, null_us),
        ci_lo=lo, ci_hi=hi,
    )  # fmt: skip


def _do(job_and_settings: tuple[sim.Job, PooledSettings]) -> dict[str, object] | None:
    job, settings = job_and_settings
    try:
        return asdict(simulate_pooled(job.kind, job.phi, job.strength, job.seed, settings))
    except DataError:
        return None


def run_pooled(jobs: Sequence[sim.Job], settings: PooledSettings, workers: int) -> pd.DataFrame:
    """Return one row per completed run (runs with no usable sample are dropped, counted)."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_do, [(j, settings) for j in jobs], chunksize=1))
    return pd.DataFrame([r for r in rows if r is not None])
