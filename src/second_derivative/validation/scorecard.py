"""Training scorecards (spec/10 §10b, §10c; phase 1 step 10): one indicator x one score it feeds,
tested on pre-2000 data only.

Pure computation on arrays prepared by `backtest/scorecards.py`. What is measured, in the order
of §10c.10:
- **Discovery test** (the tier hurdle): IAAFT surrogate test (M3) of the AUC on US 1970-1989,
  or, for indicators with international versions (`config/international.yaml`), on the pooled
  discovery samples (US 1970-1989 and the discovery markets, event-weighted AUC, multivariate
  surrogates). The circular-shift screen (M2) is shown beside it.
- **Replication:** M3 on US 1990-1999 and on US before 1970 where the indicator exists.
- **Skill parts** on the training sample (US 1970-1999): out-of-fold CPCV probabilities (Firth
  logit, slope >= 0), AUC10, BSS10 and J10 (early-warning weeks) from block and episode
  bootstraps; stability over decades (and markets); replication share.
- **Leave-one-episode-out** for tests that come close to their hurdle; the **noise line** from
  surrogates run through the same score; M4 matched random alarms for the flag.
Benjamini-Hochberg, the hurdle and the grade are applied across all tests afterwards
(`finish`), since they need every p-value of a tier.
"""

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from second_derivative.errors import DataError
from second_derivative.validation import bootstrap as bs
from second_derivative.validation.cv import cpcv
from second_derivative.validation.mapping import out_of_fold
from second_derivative.validation.metrics import auc, log_loss
from second_derivative.validation.montecarlo import matched_alarm_test, rotation_test
from second_derivative.validation.pooled_study import _spells, pooled_auc
from second_derivative.validation.score import (
    Parts,
    ScoreInputs,
    accuracy_score,
    passes_hurdle,
)
from second_derivative.validation.surrogates import iaaft, tail_p
from second_derivative.validation.tests import benjamini_hochberg

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]

LOEO_P = 0.10  # dropping one episode must not push p to this or above (§10c.7 gate 4)
LOEO_CHECK_BELOW = 0.10  # LOEO is run only when the discovery p is below this (else moot)
REPLICATION_P = 0.05
MIN_EVENTS = 3
M2_MIN_SHIFT = 104  # M2 rotates by at least two years each way (§10c.5)


@dataclass(frozen=True)
class Settings:
    """Monte Carlo sizes (recorded in the report; §10c.5 M8 for the precision of p)."""

    surrogates: int = 999  # M3, with the generalised Pareto tail fit (as in M7)
    boot_reps: int = 200  # M1, per bootstrap kind
    noise_reps: int = 200  # surrogates run through the whole score for the noise line
    noise_rep_surrogates: int = 199  # M3 inside each noise draw (its replication part)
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
    """Pooled discovery samples on a monthly calendar 1970-1999: column 0 the US (masked to
    1970-1989), then each discovery market. x oriented percentiles, y labels, masks = months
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
    n_events_disc: int = 0
    base_rate: float = float("nan")
    auc_train: float = float("nan")
    auc_lo: float = float("nan")
    auc_hi: float = float("nan")
    auc_disc: float = float("nan")
    p_disc_us: float = float("nan")
    p_m2: float = float("nan")
    auc_pooled: float = float("nan")
    p_pooled: float = float("nan")
    p_hurdle: float = float("nan")
    auc_rep_1990s: float = float("nan")
    p_rep_1990s: float = float("nan")
    auc_rep_pre1970: float = float("nan")
    p_rep_pre1970: float = float("nan")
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
    replication: float = 0.0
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
    out = []
    for start in range(0, reps, 200):  # batches keep memory flat
        out.append(iaaft(x, min(200, reps - start), rng, max_iter=iters))
    return np.concatenate(out, axis=0)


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


def pooled_p(
    pool: Pool, masks: Bools, settings: Settings, rng: np.random.Generator
) -> tuple[float, float]:
    """Return (pooled AUC, p) with multivariate IAAFT surrogates of every sample's indicator on
    the common calendar (cross-market correlation kept, §10c.5)."""
    observed = pooled_auc(pool.x, pool.y, masks)
    filled = np.column_stack([_mirror_fill(pool.x[:, j]) for j in range(pool.x.shape[1])])
    null: list[float] = []
    for start in range(0, settings.surrogates, 100):
        sur = iaaft(
            filled, min(100, settings.surrogates - start), rng, max_iter=settings.iaaft_iter
        )
        null.extend(pooled_auc(s, pool.y, masks) for s in sur)
    return observed, tail_p(observed, np.array(null))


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
) -> Skill:
    """Return the skill parts from CPCV out-of-fold Firth probabilities (§10c.3) on the rows
    given (all with x and y known). A part whose bootstrap is undefined on every draw (e.g. no
    event on early-warning weeks) counts as 0."""
    oof = out_of_fold(x, y, cpcv(dates, horizon_months), firth=True)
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


def decade_aucs(s: UsSample, rows: Bools) -> dict[str, float]:
    """Return the AUC in each decade 1950-1999 with at least one event and both classes."""
    out: dict[str, float] = {}
    for start in range(1950, 2000, 10):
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
    event week inside them."""
    if s.in_event is None or s.event_starts is None:
        raise DataError("coincident scoring needs the event weeks")
    f = np.nan_to_num(s.flag) == 1
    delays: list[float] = []
    for start in np.flatnonzero(s.event_starts & rows):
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


def _replication(
    s: UsSample, settings: Settings, rng: np.random.Generator, reps: int
) -> dict[str, tuple[float, float]]:
    """Return {sample: (AUC, M3 p)} for each replication sample with both classes."""
    out: dict[str, tuple[float, float]] = {}
    for name, rows in (
        ("1990s", _years(s.dates, 1990, 1999)),
        ("pre1970", _years(s.dates, 1950, 1969)),
    ):
        sel = rows & ~np.isnan(s.x) & ~np.isnan(s.y)
        if not _both(s.y[sel]):
            continue
        xs, ys = _run(s.x, s.y, rows)
        out[name] = _m3(xs, ys, reps, rng, settings.iaaft_iter)
    return out


def _replication_share(rep: dict[str, tuple[float, float]]) -> tuple[float, float]:
    if not rep:
        return 0.0, 1.0
    ok = [a > 0.5 and p < REPLICATION_P for a, p in rep.values()]
    same_sign = [p for a, p in rep.values() if a > 0.5]
    return float(np.mean(ok)), (min(same_sign) if same_sign else 1.0)


def noise_line(
    s: UsSample, train: Bools, pool: Pool | None, settings: Settings, rng: np.random.Generator
) -> float:
    """Return the 95th percentile of the raw Accuracy Score of IAAFT surrogates of the
    indicator (same persistence, same labels) run through the same score (§10c.7 gate 3)."""
    xs_full, _ = _run(s.x, s.y, np.ones(len(s.x), dtype=bool))
    first = int(np.flatnonzero(~np.isnan(s.x))[0])
    sur = _surrogates(xs_full, settings.noise_reps, rng, settings.iaaft_iter)
    # Surrogates keep x's values, so a cut at the same quantile keeps the real flag's time in
    # alarm.
    known = ~np.isnan(s.x)
    alarm = float(np.mean(s.flag[known] == 1))
    cut = float(np.quantile(s.x[known], 1.0 - alarm)) if alarm > 0 else np.inf
    scores = []
    for k in range(settings.noise_reps):
        xk = s.x.copy()
        xk[first : first + len(xs_full)] = sur[k]
        xk[~known] = np.nan
        fk = np.where(known, (xk >= cut).astype("float64"), np.nan)
        sk_s = UsSample(s.dates, xk, s.y, s.calm, fk, s.horizon_months, s.timing,
                        s.in_event, s.event_starts)  # fmt: skip
        rows = train & ~np.isnan(xk) & ~np.isnan(s.y)
        try:
            sk = skill(xk[rows], s.y[rows], s.calm[rows], sk_s.flag[rows], s.dates[rows],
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
        rep, _ = _replication_share(
            _replication(sk_s, settings, rng, settings.noise_rep_surrogates)
        )
        w = None
        if s.timing == "coincident":
            w = detection_quality(*detection(sk_s, train))
        scores.append(raw_score(sk, _stability(aucs), rep, w))
    if not scores:
        raise DataError("no noise draw could be scored")
    return float(np.percentile(scores, 95))


def loeo(
    test: Callable[[Bools], float],
    dates: pd.DatetimeIndex,
    windows: Sequence[Window],
    scope: Bools,
) -> tuple[bool, str, float]:
    """Return (rests on one episode, worst window, its p): `test(keep)` recomputes the
    discovery p with the rows in `keep`; any window whose removal gives p >= 0.10 fails.
    Windows that miss every row of `scope` (the discovery rows) cannot change p: skipped."""
    worst, worst_p = "", -1.0
    for w in windows:
        keep = ~np.asarray((dates >= w.start) & (dates <= w.end), dtype=bool)
        if not (~keep & scope).any():
            continue
        p = test(keep)
        if p > worst_p:
            worst, worst_p = w.name, p
    return worst_p >= LOEO_P, worst, worst_p


def run_card(
    card: Card,
    s: UsSample,
    pool: Pool | None,
    windows: Sequence[Window],
    settings: Settings,
    rng: np.random.Generator,
) -> Card:
    """Measure one test (everything except BH, the hurdle and the grade)."""
    has = ~np.isnan(s.x) & ~np.isnan(s.y)
    train = _years(s.dates, 1970, 1999)
    disc = _years(s.dates, 1970, 1989)
    t_rows = train & has
    card.n_events = _spells(s.y[t_rows]) if t_rows.any() else 0
    card.n_events_disc = _spells(s.y[disc & has]) if (disc & has).any() else 0
    if card.n_events_disc < MIN_EVENTS or card.n_events < MIN_EVENTS:
        card.status = "not enough events before 2000"
        return card
    card.base_rate = float(np.mean(s.y[t_rows]))
    card.auc_train = auc(s.y[t_rows], s.x[t_rows])
    # Discovery.
    card.auc_disc, card.p_disc_us = m3_on(s, disc, settings, rng)
    xs, ys = _run(s.x, s.y, disc)
    if not np.isnan(ys).any() and len(ys) > 2 * M2_MIN_SHIFT:  # else no allowed shift: M2 n/a
        card.p_m2 = rotation_test(xs, ys, M2_MIN_SHIFT).p
    card.p_hurdle = card.p_disc_us
    if pool is not None:
        card.pooled = True
        card.auc_pooled, card.p_pooled = pooled_p(pool, pool.masks, settings, rng)
        card.p_hurdle = card.p_pooled
        card.market_aucs = market_aucs(pool)
    # Replication.
    rep = _replication(s, settings, rng, settings.surrogates)
    if "1990s" in rep:
        card.auc_rep_1990s, card.p_rep_1990s = rep["1990s"]
    if "pre1970" in rep:
        card.auc_rep_pre1970, card.p_rep_pre1970 = rep["pre1970"]
    card.replication, card.confirm_p = _replication_share(rep)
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

            def test(keep: Bools) -> float:
                m = pool.masks & keep[:, None]
                return pooled_p(pool, m, settings, rng)[1]

            dates = pool.months
            scope = pool.masks.any(axis=1)
        else:

            def test(keep: Bools) -> float:
                return m3_on(s, disc & keep, settings, rng)[1]

            dates = s.dates
            scope = disc & has
        card.rests_on_one_episode, card.loeo_worst, card.loeo_worst_p = loeo(
            test, dates, windows, scope
        )
    card.noise_line = noise_line(s, train, pool, settings, rng)
    return card


# --- Across tests -----------------------------------------------------------------------------


def finish(cards: Sequence[Card]) -> pd.DataFrame:
    """Return one row per test with BH q within each tier (on the hurdle p of every tested
    card; negative and positive controls are separate families), the hurdle, the Accuracy
    Score, gates and grade (§10c.7). `lookahead_risk` indicators are capped at grade B
    (CLAUDE.md §5)."""
    rows = [asdict(c) for c in cards]
    frame = pd.DataFrame(rows)
    frame["q"] = np.nan
    families = frame[frame.status == "tested"].groupby(["tier", "control"]).groups
    for _, idx in families.items():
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
