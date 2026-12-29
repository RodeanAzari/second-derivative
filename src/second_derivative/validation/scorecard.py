"""Training scorecards (spec/10 §10b, §10c; phase 1 step 10): one indicator x one score it feeds,
tested on pre-2000 data only.

Pure computation on arrays prepared by `backtest/scorecards.py`. What is measured, in the order
of §10c.10:
- **Discovery test** (the tier hurdle): IAAFT surrogate test (M3) of the AUC on US 1950-1999,
  or, for indicators with international versions (`config/international.yaml`), on the pooled
  discovery samples (the US and the discovery markets before 2000, event-weighted AUC,
  multivariate surrogates). The circular-shift screen (M2) is shown beside it.
- **Simulated markets** (repair 2, spec/decisions.md 2026-12-23): where the indicator is made
  from the same prices as the label, each Monte Carlo p (discovery, leave-one-out) is the
  larger of the surrogate p and the counted p against redrawn markets with nothing to
  forecast, and the noise line comes from those markets.
- **Replication:** none before the holdout, since every year is in the test (repair 4,
  spec/decisions.md 2026-12-27): part R is 0 and the grade C at most.
- **Skill parts** on the training sample (US 1970-1999): out-of-fold CPCV probabilities (Firth
  logit, slope >= 0), AUC10, BSS10 and J10 (early-warning weeks) from block and episode
  bootstraps; stability over decades (and markets).
- **Leave-one-episode-out** for tests that come close to their hurdle; the **noise line** from
  surrogates run through the same score; M4 matched random alarms for the flag.
Benjamini-Hochberg, the hurdle and the grade are applied across all tests afterwards
(`finish`), since they need every p-value of a tier and score.
"""

import contextlib
import copy
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from second_derivative.backtest.window import frozen_split
from second_derivative.errors import DataError
from second_derivative.validation import bootstrap as bs
from second_derivative.validation.cv import Split, cpcv
from second_derivative.validation.mapping import out_of_fold
from second_derivative.validation.metrics import auc, log_loss
from second_derivative.validation.montecarlo import matched_alarm_test, rotation_test
from second_derivative.validation.pooled_study import _spells, event_count, pooled_auc
from second_derivative.validation.score import (
    Parts,
    ScoreInputs,
    accuracy_score,
    passes_hurdle,
)
from second_derivative.validation.simulated_null import DISCOVERY, LOEO, SimulatedNull, simulated_p
from second_derivative.validation.surrogates import iaaft, tail_p
from second_derivative.validation.tests import benjamini_hochberg

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]

LOEO_P = 0.10  # dropping one episode must not push p to this or above (§10c.7 gate 4)
LOEO_CHECK_BELOW = 0.10  # LOEO is run only when the discovery p is below this (else moot)
REPLICATION_P = 0.05  # on the holdout
DISCOVERY_YEARS = (1950, 1999)  # the years of the discovery test
MIN_EVENTS = 3
M2_MIN_SHIFT = 104  # M2 rotates by at least two years each way (§10c.5)


@dataclass(frozen=True)
class Settings:
    """Monte Carlo sizes (recorded in the report; §10c.5 M8 for the precision of p)."""

    surrogates: int = 999  # M3, with the generalised Pareto tail fit (as in M7)
    boot_reps: int = 200  # M1, per bootstrap kind
    noise_reps: int = 200  # surrogates run through the whole score for the noise line
    noise_rep_surrogates: int = 199  # M3 inside each holdout noise draw (its replication part)
    alarm_reps: int = 999  # M4
    iaaft_iter: int = 50
    # Sector panels only (spec/decisions.md 2026-12-03): stop the leave-one-episode-out check at
    # the first window that pushes p to LOEO_P, trying the windows with the most discovery
    # positives first. Same pass/fail; the window named is the first that breaks it.
    loeo_first_break: bool = False


@dataclass(frozen=True)
class UsSample:
    """One indicator x score on the US weekly grid (1950-1999). x: oriented percentile 0-100
    (100 = more of what the score measures), NaN where not known; y: label, NaN where unknown
    or not graded; calm: early-warning weeks; flag: the frozen warning flag (0/1, NaN with x)."""

    dates: pd.DatetimeIndex
    x: Floats
    y: Floats
    calm: Bools
    flag: Floats
    horizon_months: int
    timing: str = "leading"
    in_event: Bools | None = None  # coincident: weeks inside an event (recession)
    event_starts: Bools | None = None  # coincident: first week of each event


@dataclass(frozen=True)
class Pool:
    """Pooled discovery samples on a monthly calendar 1950-1999: column 0 the US, then each
    discovery market. x oriented percentiles, y labels, masks = months
    that count (both known, inside the sample's span)."""

    codes: tuple[str, ...]
    months: pd.DatetimeIndex
    x: Floats
    y: Floats
    masks: Bools


@dataclass(frozen=True)
class Window:
    """An episode window to leave out (LOEO): from `start` to `end` inclusive."""

    name: str
    start: pd.Timestamp
    end: pd.Timestamp


@dataclass
class Card:
    """What one test measured (before BH, hurdle and grade)."""

    indicator: str
    score: str
    tier: str
    primary: bool
    timing: str
    lookahead_risk: bool
    status: str = "tested"  # or the reason it could not be tested
    control: str = ""  # "negative" or "positive" for a control (tier N), else ""
    pooled: bool = False
    n_events: int = 0  # positive spells in the training sample
    n_events_disc: int = 0  # and in the discovery years
    base_rate: float = float("nan")
    auc_train: float = float("nan")
    auc_lo: float = float("nan")
    auc_hi: float = float("nan")
    auc_disc: float = float("nan")
    p_disc_us: float = float("nan")
    p_m2: float = float("nan")
    auc_pooled: float = float("nan")
    p_pooled: float = float("nan")
    p_sim: float = float("nan")  # against simulated markets (price-based indicators only)
    sim_paths: int = 0  # paths p_sim rests on
    sim_left_out: int = 0  # paths with fewer than 3 discovery events
    sim_size: float = float("nan")  # share of held-back paths with p < 0.05
    p_sim_garch: float = float("nan")  # the GARCH check, reported only
    p_hurdle: float = float("nan")
    bss: float = float("nan")
    log_loss: float = float("nan")
    log_loss_base: float = float("nan")
    auc10: float = float("nan")
    bss10: float = float("nan")
    j10: float = float("nan")
    detect_delay_weeks: float = float("nan")
    false_detection: float = float("nan")
    stability: float = float("nan")
    stability_n: int = 0
    replication: float = 0.0  # only the holdout replicates: 0 and 1 on every training card
    confirm_p: float = 1.0
    loeo_run: bool = False
    rests_on_one_episode: bool = False
    loeo_worst: str = ""
    loeo_worst_p: float = float("nan")
    noise_line: float = float("nan")
    p_m4: float = float("nan")
    hit_rate: float = float("nan")
    false_alarm: float = float("nan")
    market_aucs: dict[str, float] = field(default_factory=dict)
    decade_aucs: dict[str, float] = field(default_factory=dict)


# --- Monte Carlo pieces -----------------------------------------------------------------------


def _both(y: Floats) -> bool:
    """Return True if y holds both classes."""
    return len(y) > 0 and bool(np.any(y != y[0]))


def _m3(
    x: Floats, y: Floats, reps: int, rng: np.random.Generator, iters: int
) -> tuple[float, float]:
    """Return (AUC, M3 p) of x for y over a contiguous run: surrogates of the whole run, AUC on
    the rows with a label (labels may be missing inside the run, e.g. outside episodes)."""
    ok = ~np.isnan(y)
    yy = y[ok]
    if not _both(yy):
        raise DataError("needs both classes")
    observed = auc(yy, x[ok])
    null = np.array([auc(yy, s[ok]) for s in _surrogates(x, reps, rng, iters)])
    return observed, tail_p(observed, null)


def _surrogates(x: Floats, reps: int, rng: np.random.Generator, iters: int) -> Floats:
    return np.concatenate(list(_batches(x, reps, rng, iters)), axis=0)


def _batches(x: Floats, reps: int, rng: np.random.Generator, iters: int) -> Iterator[Floats]:
    for start in range(0, reps, 200):  # batches keep memory flat
        yield iaaft(x, min(200, reps - start), rng, max_iter=iters)


def _run(x: Floats, y: Floats, rows: Bools) -> tuple[Floats, Floats]:
    """Return x and y over the contiguous run from the first to the last selected row with a
    known x; labels outside `rows` are blanked. Inner gaps in x (stale weeks) are carried
    forward so the surrogate sees one series."""
    pos = np.flatnonzero(rows & ~np.isnan(x))
    if len(pos) == 0:
        raise DataError("no rows")
    sl = slice(pos[0], pos[-1] + 1)
    xs = np.asarray(pd.Series(x[sl]).ffill().to_numpy(), dtype="float64")
    ys = np.asarray(np.where(rows[sl] & ~np.isnan(x[sl]), y[sl], np.nan), dtype="float64")
    return xs, ys


def m3_on(
    s: UsSample, rows: Bools, settings: Settings, rng: np.random.Generator
) -> tuple[float, float]:
    """Return (AUC, M3 p) on the selected weeks."""
    xs, ys = _run(s.x, s.y, rows)
    return _m3(xs, ys, settings.surrogates, rng, settings.iaaft_iter)


def _mirror_fill(col: Floats) -> Floats:
    """Fill leading and trailing NaNs by reflecting the observed run (repeatedly if needed)
    and inner gaps by carrying forward: only so the multivariate surrogate has full columns;
    filled months are masked out of every statistic."""
    ok = np.flatnonzero(~np.isnan(col))
    if len(ok) == 0:
        raise DataError("empty column")
    run = pd.Series(col[ok[0] : ok[-1] + 1]).ffill().to_numpy()
    cycle = np.r_[run, run[::-1]]
    out = np.empty(len(col))
    out[ok[0] : ok[-1] + 1] = run
    for k, i in enumerate(range(ok[0] - 1, -1, -1)):
        out[i] = cycle[(k + 1) % len(cycle)]
    for k, i in enumerate(range(ok[-1] + 1, len(col))):
        out[i] = cycle[(len(run) - 2 - k) % len(cycle)]
    return out


def fill_columns(x: Floats) -> Floats:
    """Return x (rows x columns) with every unknown value filled, so that multivariate surrogates
    keep the correlation between columns known for different spans. Known values are kept;
    filled ones are masked out of every statistic.

    The column with the fewest unknown rows is filled by `_mirror_fill`. Each next one gets the
    least-squares fit on the average of the columns already filled (one slope, over its own
    known rows) plus its mirrored residual. Mirroring the values themselves, as before
    2026-12-28, put months unrelated to the other columns there, so the surrogates varied less
    than the real statistic and useless indicators passed too often (spec/decisions.md)."""
    out = np.empty_like(x)
    unknown = np.isnan(x).sum(axis=0)
    done: list[int] = []
    for j in np.argsort(unknown, kind="stable"):
        col = x[:, j]
        fitted = np.zeros(len(col))
        if done and unknown[j]:
            common = out[:, done].mean(axis=1)
            ok = ~np.isnan(col)
            if ok.any() and np.ptp(common[ok]) > 0:
                centred = common[ok] - common[ok].mean()
                fitted = (
                    common * float(centred @ (col[ok] - col[ok].mean())) / float(centred @ centred)
                )
        filled = fitted + _mirror_fill(col - fitted)
        out[:, j] = np.where(np.isnan(col), filled, col)
        done.append(int(j))
    return out


def pooled_p(
    pool: Pool, masks: Bools, settings: Settings, rng: np.random.Generator
) -> tuple[float, float]:
    """Return (pooled AUC, p) with multivariate IAAFT surrogates of every sample's indicator on
    the common calendar (cross-market correlation kept, §10c.5)."""
    observed = pooled_auc(pool.x, pool.y, masks)
    null = [pooled_auc(s, pool.y, masks) for sur in _pool_draws(pool, settings, rng) for s in sur]
    return observed, tail_p(observed, np.array(null))


def _pool_draws(pool: Pool, settings: Settings, rng: np.random.Generator) -> Iterator[Floats]:
    """Yield the pool's multivariate surrogates in batches (draws x months x samples)."""
    filled = fill_columns(pool.x)
    for start in range(0, settings.surrogates, 100):
        yield iaaft(
            filled, min(100, settings.surrogates - start), rng, max_iter=settings.iaaft_iter
        )


# --- Leave one episode out: every window on one set of surrogates (spec/decisions.md 2026-12-25)


def window_tests(
    x: Floats, y: Floats, masks: Sequence[Bools], draws: Iterable[Floats], by_spells: bool = True
) -> list[tuple[float, float]]:
    """Return (AUC, M3 p) on the cells of each mask (weeks x samples), all from the same `draws`
    of `x` (batches of draws x weeks x samples): the AUC averaged over the samples with both
    classes, weighted by their positive spells unless `by_spells` is false (`pooled_auc`). A mask
    that leaves no such sample gives (NaN, 1): the result rested on what was left out."""
    # One window changes one sample, so most (sample, weeks) pairs are shared between masks.
    index: dict[tuple[int, bytes], int] = {}
    parts: list[tuple[int, NDArray[np.int64], Floats]] = []
    uses: list[list[tuple[int, int]]] = []
    for mask in masks:
        used: list[tuple[int, int]] = []
        for j in range(y.shape[1]):
            rows = np.flatnonzero(mask[:, j])
            yy = y[rows, j]
            if len(yy) == 0 or yy.min() == yy.max():
                continue
            key = (j, rows.tobytes())
            if key not in index:
                index[key] = len(parts)
                parts.append((j, rows, yy))
            used.append((index[key], _spells(yy) if by_spells else 1))
        uses.append(used)

    def stat(v: Floats) -> list[float]:
        a = [auc(yy, v[rows, j]) for j, rows, yy in parts]
        out = []
        for used in uses:
            total = weight = 0.0  # added as `pooled_auc` adds, so that equal means equal
            for i, w in used:
                total += w * a[i]
                weight += w
            out.append(total / weight if used else float("nan"))
        return out

    observed = stat(x)
    null = np.array([stat(s) for batch in draws for s in batch])
    return [
        (o, tail_p(o, null[:, k]) if used else 1.0)
        for k, (o, used) in enumerate(zip(observed, uses, strict=True))
    ]


def m3_windows(
    s: UsSample, rows: Bools, keeps: Sequence[Bools], settings: Settings, rng: np.random.Generator
) -> list[tuple[float, float]]:
    """Return `m3_on(s, rows & keep)` for each keep, on the surrogates `m3_on(s, rows)` draws
    from the same random state."""
    xs, ys = _run(s.x, s.y, rows)
    first = int(np.flatnonzero(rows & ~np.isnan(s.x))[0])
    known = ~np.isnan(ys)
    masks = [(known & k[first : first + len(xs)])[:, None] for k in keeps]
    draws = (b[:, :, None] for b in _batches(xs, settings.surrogates, rng, settings.iaaft_iter))
    return window_tests(xs[:, None], ys[:, None], masks, draws, by_spells=False)


def pooled_windows(
    pool: Pool, masks: Sequence[Bools], settings: Settings, rng: np.random.Generator
) -> list[tuple[float, float]]:
    """Return `pooled_p(pool, mask)` for each mask, on one set of surrogates: the one
    `pooled_p` draws from the same random state."""
    return window_tests(pool.x, pool.y, masks, _pool_draws(pool, settings, rng))


# --- Skill parts ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Skill:
    """Out-of-fold skill on the training weeks and its pessimistic parts."""

    auc10: float
    bss10: float
    j10: float
    auc_ci: tuple[float, float]
    bss: float
    log_loss: float
    log_loss_base: float
    hit: float
    false_alarm: float


def _undefined_as_zero(v: float) -> float:
    return 0.0 if np.isnan(v) else v


def skill(
    x: Floats,
    y: Floats,
    calm: Bools,
    flag: Floats,
    dates: pd.DatetimeIndex,
    horizon_months: int,
    boot_reps: int,
    rng: np.random.Generator,
    splits: list[Split] | None = None,
) -> Skill:
    """Return the skill parts from CPCV out-of-fold Firth probabilities (§10c.3) on the rows
    given (all with x and y known), or from `splits` when given (the holdout's one frozen fit:
    the parts are then measured on its test rows only). A part whose bootstrap is undefined on
    every draw (e.g. no event on early-warning weeks) counts as 0."""
    oof = out_of_fold(x, y, cpcv(dates, horizon_months) if splits is None else splits, firth=True)
    r = oof.rows
    min_block = horizon_months * 52 / 12
    try:
        pp = bs.pessimistic_parts(
            x[r], y[r], oof.prob, oof.base, flag[r], calm[r], boot_reps, min_block, rng
        )
        parts = (pp.auc10, pp.bss10, pp.j10)
        ci = bs.wider(pp.auc_block, pp.auc_episode)
    except DataError:
        parts, ci = (float("nan"),) * 3, (float("nan"), float("nan"))
    yr, pr, br = y[r], oof.prob, oof.base
    c = calm[r]
    hit = fa = float("nan")
    if _both(yr[c]):
        f = flag[r][c] == 1
        hit = float(np.mean(f[yr[c] == 1]))
        fa = float(np.mean(f[yr[c] == 0]))
    base_ll = float(np.mean(-(yr * np.log(br) + (1 - yr) * np.log(1 - br))))
    return Skill(
        auc10=_undefined_as_zero(parts[0] if not np.isnan(parts[0]) else 0.5),
        bss10=_undefined_as_zero(parts[1]),
        j10=_undefined_as_zero(parts[2]),
        auc_ci=ci,
        bss=1.0 - float(np.mean((pr - yr) ** 2)) / float(np.mean((br - yr) ** 2)),
        log_loss=log_loss(yr, pr),
        log_loss_base=base_ll,
        hit=hit,
        false_alarm=fa,
    )


def decade_aucs(s: UsSample, rows: Bools, first: int = 1950, last: int = 1999) -> dict[str, float]:
    """Return the AUC in each calendar decade from `first`'s to `last` (years outside
    `first`-`last` left out) with at least one event and both classes."""
    out: dict[str, float] = {}
    rows = rows & _years(s.dates, first, last)
    for start in range(first - first % 10, last + 1, 10):
        m = rows & (s.dates.year >= start) & (s.dates.year < start + 10)
        m &= ~np.isnan(s.x) & ~np.isnan(s.y)
        yy = s.y[m]
        if _both(yy) and _spells(yy) >= 1:
            out[f"{start}s"] = auc(yy, s.x[m])
    return out


def market_aucs(pool: Pool) -> dict[str, float]:
    """Return each discovery market's AUC over its months (not the US column)."""
    out: dict[str, float] = {}
    for j, code in enumerate(pool.codes[1:], start=1):
        m = pool.masks[:, j]
        yy = pool.y[m, j]
        if _both(yy):
            out[code] = auc(yy, pool.x[m, j])
    return out


def detection(s: UsSample, rows: Bools) -> tuple[float, float]:
    """Coincident indicators (§10c.7 gate 5): median weeks from each event's first week to the
    flag's first week on (52 if never within a year), and the share of flag spells with no
    event week inside them. Events from before the indicator's first reading do not count."""
    if s.in_event is None or s.event_starts is None:
        raise DataError("coincident scoring needs the event weeks")
    f = np.nan_to_num(s.flag) == 1
    delays: list[float] = []
    seen = np.maximum.accumulate(~np.isnan(s.flag))
    for start in np.flatnonzero(s.event_starts & rows & seen):
        on = np.flatnonzero(f[start : start + 53])
        delays.append(float(on[0]) if len(on) else 52.0)
    spells, false = 0, 0
    i, n = 0, len(f)
    while i < n:
        if f[i] and rows[i]:
            j = i
            while j < n and f[j]:
                j += 1
            spells += 1
            false += int(not s.in_event[i:j].any())
            i = j
        else:
            i += 1
    if not delays:
        raise DataError("no event to detect")
    return float(np.median(delays)), (false / spells if spells else 0.0)


# --- One test ---------------------------------------------------------------------------------


def _years(dates: pd.DatetimeIndex, first: int, last: int) -> Bools:
    return np.asarray((dates.year >= first) & (dates.year <= last), dtype=bool)


def detection_quality(delay_weeks: float, false_detection: float) -> float:
    """Return the warning part of a coincident indicator (§10c.7 gate 5)."""
    return float(np.clip(1.0 - delay_weeks / 26.0, 0, 1) * (1.0 - np.clip(false_detection, 0, 1)))


def raw_score(sk: Skill, stability: float, replication: float, w: float | None = None) -> float:
    """Return the Accuracy Score before gates (§10c.7) from the parts; `w` replaces the
    warning part for coincident indicators."""
    return Parts(
        d=float(np.clip((sk.auc10 - 0.5) / 0.20, 0, 1)),
        k=float(np.clip(sk.bss10 / 0.10, 0, 1)),
        w=float(np.clip(sk.j10 / 0.40, 0, 1)) if w is None else w,
        s=max(0.0, 2.0 * stability - 1.0),
        r=float(np.clip(replication, 0, 1)),
    ).total()


def _stability(aucs: Sequence[float]) -> float:
    return float(np.mean(np.array(aucs) > 0.5)) if len(aucs) else 0.0


def _noise_draws(s: UsSample, settings: Settings, rng: np.random.Generator) -> Iterator[UsSample]:
    """Yield `settings.noise_reps` copies of `s` whose feature is an IAAFT surrogate of x (same
    values and persistence, missing weeks kept) with a flag cut at the quantile that keeps the
    real flag's time in alarm. All surrogates are drawn from `rng` before the first copy."""
    xs_full, _ = _run(s.x, s.y, np.ones(len(s.x), dtype=bool))
    first = int(np.flatnonzero(~np.isnan(s.x))[0])
    sur = _surrogates(xs_full, settings.noise_reps, rng, settings.iaaft_iter)
    known = ~np.isnan(s.x)
    alarm = float(np.mean(s.flag[known] == 1))
    cut = float(np.quantile(s.x[known], 1.0 - alarm)) if alarm > 0 else np.inf
    for k in range(settings.noise_reps):
        xk = s.x.copy()
        xk[first : first + len(xs_full)] = sur[k]
        xk[~known] = np.nan
        fk = np.where(known, (xk >= cut).astype("float64"), np.nan)
        yield UsSample(s.dates, xk, s.y, s.calm, fk, s.horizon_months, s.timing,
                       s.in_event, s.event_starts)  # fmt: skip


def _path_draws(s: UsSample, sim: SimulatedNull) -> Iterator[UsSample]:
    """Yield the simulated markets kept for the noise line, each with its own label."""
    for d in sim.noise:
        yield UsSample(s.dates, d.x, d.y, d.calm, d.flag, s.horizon_months, s.timing)


def noise_line(
    s: UsSample,
    train: Bools,
    pool: Pool | None,
    settings: Settings,
    rng: np.random.Generator,
    sim: SimulatedNull | None = None,
) -> float:
    """Return the 95th percentile of the raw Accuracy Score of IAAFT surrogates of the
    indicator (same persistence, same labels) run through the same score (§10c.7 gate 3), or,
    with `sim`, of the indicator on simulated markets."""
    scores = []
    draws = _noise_draws(s, settings, rng) if sim is None else _path_draws(s, sim)
    for sk_s in draws:
        xk = sk_s.x
        rows = train & ~np.isnan(xk) & ~np.isnan(sk_s.y)
        try:
            sk = skill(xk[rows], sk_s.y[rows], sk_s.calm[rows], sk_s.flag[rows], s.dates[rows],
                       s.horizon_months, settings.boot_reps, rng)  # fmt: skip
        except DataError:
            continue
        aucs = list(decade_aucs(sk_s, np.ones(len(xk), dtype=bool)).values())
        if pool is not None:
            px = pool.x.copy()
            for j in range(1, px.shape[1]):
                col = _mirror_fill(px[:, j])
                px[:, j] = iaaft(col, 1, rng, max_iter=settings.iaaft_iter)[0]
            aucs += list(
                market_aucs(Pool(pool.codes, pool.months, px, pool.y, pool.masks)).values()
            )
        w = None
        if s.timing == "coincident":
            w = detection_quality(*detection(sk_s, train))
        scores.append(raw_score(sk, _stability(aucs), 0.0, w))
    if not scores:
        raise DataError("no noise draw could be scored")
    return float(np.percentile(scores, 95))


def _with_paths(
    tests: Sequence[tuple[float, float]], names: Sequence[str], sim: SimulatedNull | None
) -> list[float]:
    """Return each window's p: the larger of the surrogate one and, where there are simulated
    markets, theirs on the same weeks. A window that leaves nothing to test keeps p = 1."""
    return [
        p if sim is None or np.isnan(a) else max(p, sim.p(LOEO + n, a))
        for (a, p), n in zip(tests, names, strict=True)
    ]


def loeo(
    test: Callable[[list[Bools], list[str]], list[float]],
    dates: pd.DatetimeIndex,
    windows: Sequence[Window],
    scope: Bools,
) -> tuple[bool, str, float]:
    """Return (rests on one episode, worst window, its p): `test(keeps, names)` recomputes the
    discovery p with the rows of each `keep` (window `name` left out); any window whose removal
    gives p >= 0.10 fails. Windows that miss every row of `scope` (the discovery rows) cannot
    change p: skipped."""
    keeps: list[Bools] = []
    names: list[str] = []
    for w in windows:
        keep = ~np.asarray((dates >= w.start) & (dates <= w.end), dtype=bool)
        if (~keep & scope).any():
            keeps.append(keep)
            names.append(w.name)
    worst, worst_p = "", -1.0
    for name, p in zip(names, test(keeps, names) if keeps else [], strict=True):
        if p > worst_p:
            worst, worst_p = name, p
    return worst_p >= LOEO_P, worst, worst_p


def run_card(
    card: Card,
    s: UsSample,
    pool: Pool | None,
    windows: Sequence[Window],
    settings: Settings,
    rng: np.random.Generator,
    sim: SimulatedNull | None = None,
) -> Card:
    """Measure one test (everything except BH, the hurdle and the grade). `sim`: simulated markets,
    for an indicator made from the same prices as its label."""
    if sim is not None and pool is not None:
        raise DataError(f"{card.indicator}: simulated markets do not cover pooled tests")
    has = ~np.isnan(s.x) & ~np.isnan(s.y)
    train = _years(s.dates, 1970, 1999)
    disc = _years(s.dates, *DISCOVERY_YEARS)
    t_rows = train & has
    card.n_events = event_count(s.y, t_rows)
    card.n_events_disc = event_count(s.y, disc & has)
    if card.n_events_disc < MIN_EVENTS or card.n_events < MIN_EVENTS:
        card.status = "not enough events before 2000"
        return card
    card.base_rate = float(np.mean(s.y[t_rows]))
    card.auc_train = auc(s.y[t_rows], s.x[t_rows])
    # Discovery.
    same = copy.deepcopy(rng)  # draws the tested set again for leave-one-episode-out
    card.auc_disc, card.p_disc_us = m3_on(s, disc, settings, rng)
    xs, ys = _run(s.x, s.y, disc)
    if not np.isnan(ys).any() and len(ys) > 2 * M2_MIN_SHIFT:  # else no allowed shift: M2 n/a
        card.p_m2 = rotation_test(xs, ys, M2_MIN_SHIFT).p
    card.p_hurdle = card.p_disc_us
    if sim is not None:
        card.p_sim, card.sim_paths = sim.p(DISCOVERY, card.auc_disc), sim.used(DISCOVERY)
        card.sim_left_out = len(sim.aucs[DISCOVERY]) - card.sim_paths
        card.sim_size = sim.size()
        if not np.isnan(sim.garch).all():
            card.p_sim_garch = simulated_p(card.auc_disc, sim.garch)
        card.p_hurdle = max(card.p_disc_us, card.p_sim)
    if pool is not None:
        card.pooled = True
        same = copy.deepcopy(rng)
        card.auc_pooled, card.p_pooled = pooled_p(pool, pool.masks, settings, rng)
        card.p_hurdle = card.p_pooled
        card.market_aucs = market_aucs(pool)
    # Skill on the training weeks.
    sk = skill(s.x[t_rows], s.y[t_rows], s.calm[t_rows], s.flag[t_rows], s.dates[t_rows],
               s.horizon_months, settings.boot_reps, rng)  # fmt: skip
    card.auc10, card.bss10, card.j10 = sk.auc10, sk.bss10, sk.j10
    card.auc_lo, card.auc_hi = sk.auc_ci
    card.bss, card.log_loss, card.log_loss_base = sk.bss, sk.log_loss, sk.log_loss_base
    card.hit_rate, card.false_alarm = sk.hit, sk.false_alarm
    if s.timing == "coincident":
        card.detect_delay_weeks, card.false_detection = detection(s, train)
    card.decade_aucs = decade_aucs(s, np.ones(len(s.x), dtype=bool))
    aucs = list(card.decade_aucs.values()) + list(card.market_aucs.values())
    card.stability, card.stability_n = _stability(aucs), len(aucs)
    # M4: random alarms with the flag's time in alarm and spell length, on early-warning weeks.
    m4_rows = train & ~np.isnan(s.flag)
    keep = (s.calm & ~np.isnan(s.y))[m4_rows]
    with contextlib.suppress(DataError):  # no event on early-warning weeks: M4 undefined
        card.p_m4 = matched_alarm_test(np.nan_to_num(s.y[m4_rows]), s.flag[m4_rows],
                                       settings.alarm_reps, rng, keep).p  # fmt: skip
    # Leave one episode out, where it can matter.
    if card.p_hurdle < LOEO_CHECK_BELOW:
        card.loeo_run = True
        if pool is not None:

            def test(keeps: list[Bools], names: list[str]) -> list[float]:
                masks = [pool.masks & k[:, None] for k in keeps]
                return [p for _, p in pooled_windows(pool, masks, settings, same)]

            dates = pool.months
            scope = pool.masks.any(axis=1)
        else:

            def test(keeps: list[Bools], names: list[str]) -> list[float]:
                return _with_paths(m3_windows(s, disc, keeps, settings, same), names, sim)

            dates = s.dates
            scope = disc & has
        card.rests_on_one_episode, card.loeo_worst, card.loeo_worst_p = loeo(
            test, dates, windows, scope
        )
    card.noise_line = noise_line(s, train, pool, settings, rng, sim)
    return card


# --- Across tests -----------------------------------------------------------------------------


def finish(cards: Sequence[Card], others: ArrayLike = ()) -> pd.DataFrame:
    """Return one row per test with its BH q (on the hurdle p of every tested card), the hurdle,
    the Accuracy Score, gates
    and grade (§10c.7). `lookahead_risk` indicators are capped at grade B (CLAUDE.md §5).

    All indicators are one family, whatever their tier, score or timing, together with `others`:
    the hurdle p of the runs graded with this one (`backtest.family`; owner, spec/decisions.md
    2026-12-28). Controls stay apart, by kind, tier, score and timing."""
    rows = [asdict(c) for c in cards]
    frame = pd.DataFrame(rows)
    frame["q"] = np.nan
    tested = frame[frame.status == "tested"]
    own = tested[tested.control == ""]
    if len(own):
        family = np.r_[own["p_hurdle"].to_numpy(dtype="float64"), np.asarray(others, dtype=float)]
        frame.loc[own.index, "q"] = benjamini_hochberg(family)[: len(own)]
    controls = tested[tested.control != ""].groupby(["tier", "score", "timing", "control"]).groups
    for _, idx in controls.items():
        frame.loc[idx, "q"] = benjamini_hochberg(frame.loc[idx, "p_hurdle"].to_numpy())
    out = []
    for _, r in frame.iterrows():
        rec = dict(r)
        if r.status != "tested":
            rec.update(hurdle=False, accuracy=np.nan, raw=np.nan, grade="U", gates="")
            out.append(rec)
            continue
        passed = passes_hurdle(r.tier, float(r.p_hurdle), float(r.q))
        res = accuracy_score(
            ScoreInputs(
                auc10=r.auc10, bss10=r.bss10, j10=r.j10, stability=r.stability,
                replication=r.replication, n_events=int(r.n_events), hurdle_passed=passed,
                noise_line=r.noise_line, rests_on_one_episode=bool(r.rests_on_one_episode),
                confirm_p=r.confirm_p, timing=r.timing,
                median_delay_weeks=r.detect_delay_weeks, false_detection_rate=r.false_detection,
            )
        )  # fmt: skip
        grade = res.grade
        gates = list(res.gates)
        if r.lookahead_risk and grade == "A":
            grade = "B"
            gates.append("look-ahead risk: capped at B")
        rec.update(hurdle=passed, accuracy=res.score, raw=res.raw, grade=grade,
                   gates="; ".join(gates))  # fmt: skip
        out.append(rec)
    return pd.DataFrame(out)


WEIGHT_USE = {"A": "normal weight", "B": "normal weight", "C": "half weight", "U": "weight 0"}


# --- The holdout (phase 4; spec/decisions.md 2026-12-20, part 6) ------------------------------

FIT_FROM = 1970  # the holdout's frozen fit uses the training weeks from this year


@dataclass
class HoldoutCard:
    """One indicator x score on a holdout window. `full`: the test passed its tier hurdle in
    training, so the whole card is measured (noise line, LOEO); otherwise only the descriptive
    part. `p` is the holdout Monte Carlo p: M3 (`p_surrogate`) or, for an indicator made from the
    label's own prices, the larger of it and `p_sim` (spec/decisions.md 2026-12-24)."""

    indicator: str
    score: str
    tier: str
    timing: str
    lookahead_risk: bool
    hurdle_passed: bool  # in training
    full: bool
    control: str = ""
    status: str = "tested"
    n_events: int = 0
    base_rate_train: float = float("nan")
    auc: float = float("nan")
    auc_lo: float = float("nan")
    auc_hi: float = float("nan")
    p: float = float("nan")
    p_surrogate: float = float("nan")
    p_sim: float = float("nan")
    sim_paths: int = 0  # paths p_sim rests on
    sim_left_out: int = 0  # paths with fewer than 3 events
    no_paths: str = ""  # why a test made from stock or option prices has no simulated p
    sim_fault: str = ""  # why a full card's simulated p cannot be graded on
    auc10: float = float("nan")
    bss10: float = float("nan")
    j10: float = float("nan")
    bss: float = float("nan")
    hit_rate: float = float("nan")
    false_alarm: float = float("nan")
    detect_delay_weeks: float = float("nan")
    false_detection: float = float("nan")
    decade_aucs: dict[str, float] = field(default_factory=dict)
    stability: float = float("nan")
    replication: float = 0.0
    loeo_run: bool = False
    rests_on_one_episode: bool = False
    loeo_worst: str = ""
    loeo_worst_p: float = float("nan")
    noise_line: float = float("nan")


def _holdout_rows(s: UsSample, first_test_year: int) -> tuple[Bools, Bools]:
    """Return (rows of the frozen fit and the holdout, holdout rows), all with x and y known."""
    has = ~np.isnan(s.x) & ~np.isnan(s.y)
    hold = has & np.asarray(s.dates.year >= first_test_year, dtype=bool)
    return has & np.asarray(s.dates.year >= FIT_FROM, dtype=bool), hold


def _holdout_years(s: UsSample, first_test_year: int) -> Bools:
    """Return the holdout weeks by date alone, for `detection`: weeks inside a recession, its
    first one included, have no label."""
    return np.asarray(s.dates.year >= first_test_year, dtype=bool)


def _holdout_skill(
    s: UsSample, first_test_year: int, boot_reps: int, rng: np.random.Generator
) -> Skill:
    """Return the skill parts on the holdout rows from one frozen Firth fit (`frozen_split`)."""
    rows, _ = _holdout_rows(s, first_test_year)
    d = s.dates[rows]
    splits = frozen_split(d, first_test_year, s.horizon_months)
    if not splits:
        raise DataError("no frozen fit: one side of the split is empty")
    return skill(s.x[rows], s.y[rows], s.calm[rows], s.flag[rows], d, s.horizon_months, boot_reps,
                 rng, splits)  # fmt: skip


def _holdout_replication(auc_: float, p: float) -> float:
    """Return R from the US holdout alone: 1 when its AUC is above 0.5 with p < 0.05."""
    return 1.0 if auc_ > 0.5 and p < REPLICATION_P else 0.0


def holdout_noise_line(
    s: UsSample, first_test_year: int, last_year: int, settings: Settings,
    rng: np.random.Generator, sim: SimulatedNull | None = None,
) -> float:  # fmt: skip
    """Return the 95th percentile of the raw holdout Accuracy Score of IAAFT surrogates of the
    indicator run through the holdout score (§10c.7 gate 3), or, with `sim`, of the indicator on
    simulated markets (those with enough events to be scored)."""
    scores = []
    draws = _noise_draws(s, settings, rng) if sim is None else _path_draws(s, sim)
    for k, sk_s in enumerate(draws):
        path = -1 if sim is None else sim.noise[k].path
        if sim is not None and np.isnan(sim.aucs[DISCOVERY][path]):
            continue
        try:
            sk = _holdout_skill(sk_s, first_test_year, settings.boot_reps, rng)
        except DataError:
            continue
        _, hold = _holdout_rows(sk_s, first_test_year)
        aucs = list(decade_aucs(sk_s, hold, first_test_year, last_year).values())
        xs, ys = _run(sk_s.x, sk_s.y, hold)
        try:
            a, p = _m3(xs, ys, settings.noise_rep_surrogates, rng, settings.iaaft_iter)
        except DataError:
            continue
        if sim is not None:
            p = max(p, sim.p_of_path(DISCOVERY, path))
        w = None
        if s.timing == "coincident":
            w = detection_quality(*detection(sk_s, _holdout_years(sk_s, first_test_year)))
        scores.append(raw_score(sk, _stability(aucs), _holdout_replication(a, p), w))
    if not scores:
        raise DataError("no noise draw could be scored")
    return float(np.percentile(scores, 95))


def set_holdout_p(card: HoldoutCard, sim: SimulatedNull | None) -> None:
    """Set the holdout p from the card's AUC and surrogate p: the larger of it and the simulated
    one where there are paths; and, for a full card, why it cannot be graded (check 2 failed, or
    it needs paths and has none)."""
    card.p = card.p_surrogate
    if sim is not None:
        card.p_sim, card.sim_paths = sim.p(DISCOVERY, card.auc), sim.used(DISCOVERY)
        card.sim_left_out = len(sim.aucs[DISCOVERY]) - card.sim_paths
        card.p = max(card.p_surrogate, card.p_sim)
    if card.full:
        missing = f"no simulated markets: {card.no_paths}" if card.no_paths else ""
        card.sim_fault = missing if sim is None else sim.size_fault()


def holdout_card(
    card: HoldoutCard,
    s: UsSample,
    windows: Sequence[Window],
    settings: Settings,
    rng: np.random.Generator,
    first_test_year: int,
    sim: SimulatedNull | None = None,
) -> HoldoutCard:
    """Measure one test on the holdout weeks (from 1 January of `first_test_year`): the
    descriptive part always, the noise line and LOEO only when `card.full`. `sim`: simulated
    markets, for an indicator made from the same prices as its label."""
    fit_rows, hold = _holdout_rows(s, first_test_year)
    card.n_events = event_count(s.y, hold)
    if card.n_events < MIN_EVENTS:
        card.status = "not enough events in the holdout"
        return card
    last_year = int(s.dates[hold].year.max())
    split = frozen_split(s.dates[fit_rows], first_test_year, s.horizon_months)
    if not split:
        raise DataError("no frozen fit: one side of the split is empty")
    card.base_rate_train = float(np.mean(s.y[fit_rows][split[0].train]))
    same = copy.deepcopy(rng)  # draws the tested set again for leave-one-episode-out
    card.auc, card.p_surrogate = m3_on(s, hold, settings, rng)
    set_holdout_p(card, sim)
    sk = _holdout_skill(s, first_test_year, settings.boot_reps, rng)
    card.auc10, card.bss10, card.j10 = sk.auc10, sk.bss10, sk.j10
    card.auc_lo, card.auc_hi = sk.auc_ci
    card.bss, card.hit_rate, card.false_alarm = sk.bss, sk.hit, sk.false_alarm
    if s.timing == "coincident":
        card.detect_delay_weeks, card.false_detection = detection(
            s, _holdout_years(s, first_test_year)
        )
    card.decade_aucs = decade_aucs(s, hold, first_test_year, last_year)
    card.stability = _stability(list(card.decade_aucs.values()))
    card.replication = _holdout_replication(card.auc, card.p)
    if not card.full:
        return card
    if card.p < LOEO_CHECK_BELOW:
        card.loeo_run = True

        def test(keeps: list[Bools], names: list[str]) -> list[float]:
            return _with_paths(m3_windows(s, hold, keeps, settings, same), names, sim)

        card.rests_on_one_episode, card.loeo_worst, card.loeo_worst_p = loeo(
            test, s.dates, windows, hold
        )
    card.noise_line = holdout_noise_line(s, first_test_year, last_year, settings, rng, sim)
    return card


def finish_holdout(cards: Sequence[HoldoutCard]) -> pd.DataFrame:
    """Return one row per holdout test with its Accuracy Score, gates and grade (§10c.7): the
    training hurdle, the holdout Monte Carlo p as `confirm_p`, `lookahead_risk` capped at B.
    Descriptive-only tests get no score and grade U ("capped by training")."""
    out = []
    for c in cards:
        rec: dict[str, object] = asdict(c)
        if c.status != "tested" or not c.full:
            why = "capped by training" if c.status == "tested" else c.status
            rec.update(accuracy=np.nan, raw=np.nan, grade="U", gates=why)
            out.append(rec)
            continue
        res = accuracy_score(
            ScoreInputs(
                auc10=c.auc10, bss10=c.bss10, j10=c.j10, stability=c.stability,
                replication=c.replication, n_events=c.n_events, hurdle_passed=c.hurdle_passed,
                noise_line=c.noise_line, rests_on_one_episode=c.rests_on_one_episode,
                confirm_p=c.p, timing=c.timing,  # type: ignore[arg-type]  # leading|coincident
                median_delay_weeks=c.detect_delay_weeks, false_detection_rate=c.false_detection,
            )
        )  # fmt: skip
        grade, gates = res.grade, list(res.gates)
        if c.lookahead_risk and grade == "A":
            grade = "B"
            gates.append("look-ahead risk: capped at B")
        if c.sim_fault:
            grade = "U"
            gates.append(c.sim_fault)
        rec.update(accuracy=res.score, raw=res.raw, grade=grade, gates="; ".join(gates))
        out.append(rec)
    return pd.DataFrame(out)
