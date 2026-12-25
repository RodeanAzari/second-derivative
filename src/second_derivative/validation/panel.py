"""Training scorecards on a panel of samples: the sector indicators (spec/09b; spec/10 §10c.3
"sector panels", §10c.5; phase 3b step 4).

One test = one sector indicator x one sector score it feeds, over the sectors it has a sign
for (13 for a generic indicator, one for a sector-specific one). Each sector is a sample, as each
market is in the market pool (`validation.scorecard`). What is measured, in the order of
§10c.10, and how it differs from the market scorecard:
- **Discovery (tier hurdle):** the event-weighted average AUC over the sectors on 1970-1989,
  with multivariate IAAFT surrogates of every sector's feature at once (cross-sector
  correlation kept, `scorecard.pooled_p`) over the discovery span only, on month-end weeks
  (as the market pool). With one sector this is the single-sample M3 test.
- **Replication:** the same pooled test on 1990-1999 and on the weeks before 1970.
- **Skill parts:** each sector's out-of-fold CPCV skill on 1970-1999 (`scorecard.skill`),
  combined as the event-weighted mean (weight = the sector's positive spells). Each part is
  already a lower 10th percentile, so the mean of them is cautious.
- **Stability:** share of AUCs above 0.5 over the pooled decades and, with several sectors,
  each sector's training AUC.
- **Leave-one-episode-out:** each sector's own declines of T_s (104 weeks before the peak to the
  recovery), dropped from that sector only.
- **Noise line:** multivariate surrogates of the panel run through the same score.
- M2 and M4 are not run on panels (screens shown beside the market tests, not part of the
  score).
"""

import copy
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from second_derivative.backtest.window import frozen_split
from second_derivative.errors import DataError
from second_derivative.validation import scorecard as sc
from second_derivative.validation.metrics import auc
from second_derivative.validation.pooled_study import _spells, pooled_auc
from second_derivative.validation.simulated_null import DISCOVERY as DISC
from second_derivative.validation.simulated_null import LOEO, SimulatedNull
from second_derivative.validation.surrogates import iaaft

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]

DISCOVERY = (1970, 1989)
TRAINING = (1970, 1999)
REPLICATION = (("1990s", 1990, 1999), ("pre1970", 0, 1969))
# The replication years that simulated markets redraw (before 1950 they hold the real data).
REDRAWN = {"1990s": (1990, 1999), "pre1970": (1950, 1969)}
DECADES = tuple(range(1930, 2000, 10))


@dataclass(frozen=True)
class Panel:
    """One test's samples on a common weekly calendar: column j is sector `codes[j]`. x: the
    oriented percentile (100 = more of what the score measures), NaN where not known; y: the
    sector's label, NaN where open or not graded; calm: its early-warning weeks; flag: the frozen
    warning flag (0/1, NaN with x); windows: each sector's own episode windows (LOEO)."""

    codes: tuple[str, ...]
    dates: pd.DatetimeIndex
    x: Floats
    y: Floats
    calm: Bools
    flag: Floats
    horizon_months: int
    windows: tuple[tuple[sc.Window, ...], ...]

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.codes))
        for name in ("x", "y", "calm", "flag"):
            if getattr(self, name).shape != shape:
                raise DataError(f"panel {name} must have shape {shape}")
        if len(self.windows) != len(self.codes):
            raise DataError("one tuple of windows per sample")


def _years(dates: pd.DatetimeIndex, first: int, last: int) -> Bools:
    return np.asarray((dates.year >= first) & (dates.year <= last), dtype=bool)


def _has(p: Panel) -> Bools:
    return np.asarray(~np.isnan(p.x) & ~np.isnan(p.y), dtype=bool)


def window_name(code: str, w: sc.Window) -> str:
    """Return the name of the simulated sample that leaves out window `w` of sector `code`."""
    return f"{LOEO}{code} {w.name}"


def spells(p: Panel, rows: Bools) -> int:
    """Return the positive spells summed over the samples, on the selected weeks."""
    has = _has(p)
    return sum(_spells(p.y[rows & has[:, j], j]) for j in range(len(p.codes)))


def _pool(p: Panel, masks: Bools) -> sc.Pool:
    """Return the samples with a selected week as a `scorecard.Pool`, cut to the weeks from the
    first to the last selected one (surrogates are drawn over that span only)."""
    cols = np.flatnonzero(masks.any(axis=0))
    rows = np.flatnonzero(masks.any(axis=1))
    if len(cols) == 0:
        raise DataError("no selected week")
    sl = slice(int(rows[0]), int(rows[-1]) + 1)
    return sc.Pool(
        tuple(p.codes[j] for j in cols),
        p.dates[sl],
        p.x[sl][:, cols],
        p.y[sl][:, cols],
        masks[sl][:, cols],
    )


def month_ends(dates: pd.DatetimeIndex) -> Bools:
    """Return True on the last grid week of each month."""
    m = dates.to_period("M").asi8
    return np.asarray(np.r_[m[1:] != m[:-1], True], dtype=bool)


def pooled_m3(
    p: Panel, masks: Bools, settings: sc.Settings, rng: np.random.Generator
) -> tuple[float, float]:
    """Return (event-weighted AUC, multivariate M3 p) on the selected cells at month ends (as
    the market pool, `scorecard.pooled_p`: weekly 12-month labels overlap 51 weeks in 52, so
    month ends lose little, and the surrogates of 13 weekly series would cost about 20 times
    as much); `DataError` if no sample has both classes there."""
    pool = _monthly_pool(p, masks)
    return sc.pooled_p(pool, pool.masks, settings, rng)


def _monthly_pool(p: Panel, masks: Bools) -> sc.Pool:
    """Return the selected cells at month ends as a pool."""
    me = month_ends(p.dates)
    monthly = replace(p, dates=p.dates[me], x=p.x[me], y=p.y[me], calm=p.calm[me],
                      flag=p.flag[me])  # fmt: skip
    return _pool(monthly, (masks & _has(p))[me])


def _rows(p: Panel, first: int, last: int) -> Bools:
    return np.asarray(_years(p.dates, first, last)[:, None] & _has(p), dtype=bool)


def replication(
    p: Panel, settings: sc.Settings, rng: np.random.Generator
) -> dict[str, tuple[float, float]]:
    """Return {sample: (AUC, p)} for each replication span where a sector has both classes."""
    out: dict[str, tuple[float, float]] = {}
    for name, first, last in REPLICATION:
        try:
            out[name] = pooled_m3(p, _rows(p, first, last), settings, rng)
        except DataError:
            continue
    return out


def _wmean(values: Sequence[float], weights: Sequence[float]) -> float:
    v, w = np.asarray(values, dtype="float64"), np.asarray(weights, dtype="float64")
    ok = ~np.isnan(v)
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else float("nan")


def skill(
    p: Panel, boot_reps: int, rng: np.random.Generator, first_test_year: int | None = None
) -> sc.Skill:
    """Return the event-weighted mean of the sectors' skill (module docstring): out-of-fold
    CPCV on 1970-1999 (training), or with `first_test_year` each sector's frozen fit on its
    weeks from `scorecard.FIT_FROM` predicting its weeks from that year (holdout; weight = the
    sector's holdout spells, a sector with no fit or one class there left out)."""
    has = _has(p)
    if first_test_year is None:
        rows, scored = _years(p.dates, *TRAINING), _years(p.dates, *TRAINING)
    else:
        rows = np.asarray(p.dates.year >= sc.FIT_FROM, dtype=bool)
        scored = np.asarray(p.dates.year >= first_test_year, dtype=bool)
    parts: list[sc.Skill] = []
    weights: list[float] = []
    for j in range(len(p.codes)):
        r = rows & has[:, j]
        y = p.y[r, j]
        y_scored = p.y[scored & has[:, j], j]
        n = _spells(y_scored)
        if n < 1 or not sc._both(y_scored):
            continue
        splits = None
        if first_test_year is not None:
            splits = frozen_split(p.dates[r], first_test_year, p.horizon_months)
            if not splits:
                continue
        try:
            sk = sc.skill(p.x[r, j], y, p.calm[r, j], p.flag[r, j], p.dates[r],
                          p.horizon_months, boot_reps, rng, splits)  # fmt: skip
        except DataError:
            continue
        parts.append(sk)
        weights.append(float(n))
    if not parts:
        raise DataError("no sector could be scored")

    def m(name: str) -> float:
        return _wmean([float(getattr(s, name)) for s in parts], weights)

    lo = _wmean([s.auc_ci[0] for s in parts], weights)
    hi = _wmean([s.auc_ci[1] for s in parts], weights)
    return sc.Skill(auc10=m("auc10"), bss10=m("bss10"), j10=m("j10"), auc_ci=(lo, hi),
                    bss=m("bss"), log_loss=m("log_loss"), log_loss_base=m("log_loss_base"),
                    hit=m("hit"), false_alarm=m("false_alarm"))  # fmt: skip


def decade_aucs(p: Panel, first: int = DECADES[0], last: int = DECADES[-1] + 9) -> dict[str, float]:
    """Return the pooled AUC of each calendar decade, cut to the years `first` to `last`, with
    an event in some sector."""
    out: dict[str, float] = {}
    for start in range(first // 10 * 10, last + 1, 10):
        lo, hi = max(start, first), min(start + 9, last)
        masks = _rows(p, lo, hi)
        if spells(p, _years(p.dates, lo, hi)) < 1:
            continue
        try:
            out[f"{start}s"] = pooled_auc(p.x, p.y, masks)
        except DataError:
            continue
    return out


def sector_aucs(p: Panel, first: int = TRAINING[0], last: int = TRAINING[1]) -> dict[str, float]:
    """Return each sector's AUC over its weeks from `first` to `last` (training: 1970-1999)
    with both classes."""
    rows = _rows(p, first, last)
    out: dict[str, float] = {}
    for j, code in enumerate(p.codes):
        y = p.y[rows[:, j], j]
        if sc._both(y):
            out[code] = auc(y, p.x[rows[:, j], j])
    return out


def _stability_aucs(p: Panel, span: tuple[int, int] | None = None) -> list[float]:
    """Decade AUCs and, with several sectors, each sector's AUC: over training, or over the
    holdout years `span`."""
    if span is None:
        aucs = list(decade_aucs(p).values())
        if len(p.codes) > 1:
            aucs += list(sector_aucs(p).values())
        return aucs
    aucs = list(decade_aucs(p, *span).values())
    if len(p.codes) > 1:
        aucs += list(sector_aucs(p, *span).values())
    return aucs


def loeo(
    p: Panel, settings: sc.Settings, rng: np.random.Generator, cells: Bools | None = None,
    sim: SimulatedNull | None = None,
) -> tuple[bool, str, float]:  # fmt: skip
    """Return (rests on one episode, worst window, its p): each sector's own episode windows are
    dropped from that sector in turn and the discovery p recomputed, all on the surrogates
    `pooled_m3` draws from `rng`'s state; a window that misses the sector's discovery weeks
    cannot change p and is skipped. With `settings.loeo_first_break`
    the windows are read in order of their discovery positive weeks (most first, ties in the
    usual order) up to the first p >= LOEO_P, which is the window returned.
    `cells`: the tested cells (default: the discovery weeks; the holdout cells in the holdout).
    `sim`: p is the larger of the surrogate one and that of the same weeks on simulated markets."""
    disc = _rows(p, *DISCOVERY) if cells is None else cells
    order: list[tuple[int, int, sc.Window]] = []
    for j in range(len(p.codes)):
        for w in p.windows[j]:
            out = np.asarray((p.dates >= w.start) & (p.dates <= w.end), dtype=bool)
            hit = out & disc[:, j]
            if hit.any():
                order.append((int(np.sum(p.y[hit, j] == 1)), j, w))
    if not order:
        return False, "", -1.0
    if settings.loeo_first_break:
        order.sort(key=lambda t: -t[0])  # stable: ties keep the usual order
    worst, worst_p = "", -1.0
    pool = _monthly_pool(p, disc)
    masks: list[Bools] = []
    for _, j, w in order:
        m = pool.masks.copy()
        if p.codes[j] in pool.codes:
            out = np.asarray((pool.months >= w.start) & (pool.months <= w.end), dtype=bool)
            m[out, pool.codes.index(p.codes[j])] = False
        masks.append(m)
    tests = sc.pooled_windows(pool, masks, settings, rng)
    for (_, j, w), (a, pv) in zip(order, tests, strict=True):
        if sim is not None and not np.isnan(a):
            pv = max(pv, sim.p(window_name(p.codes[j], w), a))
        if pv > worst_p:
            worst, worst_p = f"{p.codes[j]} {w.name}", pv
        if settings.loeo_first_break and pv >= sc.LOEO_P:
            break
    return worst_p >= sc.LOEO_P, worst, worst_p


def _noise_panels(p: Panel, settings: sc.Settings, rng: np.random.Generator) -> Iterator[Panel]:
    """Yield `settings.noise_reps` panels whose features are multivariate IAAFT surrogates of
    the panel's (same persistence, same cross-sector correlation, same labels), each with the
    frozen flag cut at the real flag's share of weeks in alarm. Lazy: the caller's draws from
    `rng` fall between the surrogates, as before the generator was split out."""
    known = ~np.isnan(p.x)
    rows = np.flatnonzero(known.any(axis=1))
    sl = slice(int(rows[0]), int(rows[-1]) + 1)
    filled = np.column_stack([sc._mirror_fill(p.x[sl, j]) for j in range(len(p.codes))])
    # Surrogates keep each column's values, so a cut at the same quantile keeps the real flag's
    # time in alarm.
    cuts = np.full(len(p.codes), np.inf)
    for j in range(len(p.codes)):
        k = known[:, j]
        alarm = float(np.mean(p.flag[k, j] == 1)) if k.any() else 0.0
        if alarm > 0:
            cuts[j] = float(np.quantile(p.x[k, j], 1.0 - alarm))
    for _ in range(settings.noise_reps):
        sur = iaaft(filled, 1, rng, max_iter=settings.iaaft_iter)[0]
        xk = p.x.copy()
        xk[sl] = sur.reshape(xk[sl].shape)
        xk[~known] = np.nan
        fk = np.where(known, (xk >= cuts[None, :]).astype("float64"), np.nan)
        yield replace(p, x=xk, flag=fk)


def noise_line(p: Panel, settings: sc.Settings, rng: np.random.Generator) -> float:
    """Return the 95th percentile of the raw Accuracy Score of multivariate IAAFT surrogates of
    the panel's features run through the same score (§10c.7 gate 3)."""
    rep_settings = replace(settings, surrogates=settings.noise_rep_surrogates)
    scores: list[float] = []
    for pk in _noise_panels(p, settings, rng):
        try:
            sk = skill(pk, settings.boot_reps, rng)
        except DataError:
            continue
        rep, _ = sc._replication_share(replication(pk, rep_settings, rng))
        scores.append(sc.raw_score(sk, sc._stability(_stability_aucs(pk)), rep))
    if not scores:
        raise DataError("no noise draw could be scored")
    return float(np.percentile(scores, 95))


@dataclass(frozen=True)
class ScoredDraw:
    """One simulated market scored as a real panel, for the noise line: its skill, stability
    and {replication sample: (AUC, surrogate p)} (on a holdout window the one sample is
    `DISC`, its scored years). `path` is its position in the AUC arrays."""

    path: int
    skill: sc.Skill
    stability: float
    replication: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class PanelNull:
    """A panel test on simulated markets (`backtest.simulated_sector_run`)."""

    aucs: SimulatedNull
    draws: tuple[ScoredDraw, ...]


def month_end_auc(p: Panel, masks: Bools) -> float:
    """Return the event-weighted AUC of the selected cells at month ends (as `pooled_m3`)."""
    return pooled_auc(p.x, p.y, masks & _has(p) & month_ends(p.dates)[:, None])


def _simulated_replication(
    p: Panel, rep: Mapping[str, tuple[float, float]], sim: SimulatedNull
) -> dict[str, tuple[float, float]]:
    """Return `rep` with each p the larger of itself and the simulated one, over the years the
    paths redraw (before 1950 every path holds the real data). Years that cannot be scored give
    p = 1: nothing there confirms the result."""
    out: dict[str, tuple[float, float]] = {}
    for name, (a, pv) in rep.items():
        try:
            p_sim = sim.p(name, month_end_auc(p, _rows(p, *REDRAWN[name])))
        except DataError:
            p_sim = 1.0
        out[name] = (a, max(pv, p_sim))
    return out


def simulated_noise_line(sim: PanelNull) -> float:
    """Return the 95th percentile of the raw Accuracy Score of the simulated markets, each
    one's replication p the larger of its surrogate p and its rank among the other paths."""
    scores = []
    for d in sim.draws:
        rep = {}
        for name, (a, pv) in d.replication.items():
            known = not np.isnan(sim.aucs.aucs[name][d.path])
            rep[name] = (a, max(pv, sim.aucs.p_of_path(name, d.path)) if known else 1.0)
        scores.append(sc.raw_score(d.skill, d.stability, sc._replication_share(rep)[0]))
    if not scores:
        raise DataError("no noise draw could be scored")
    return float(np.percentile(scores, 95))


def run_panel_card(
    card: sc.Card,
    p: Panel,
    settings: sc.Settings,
    rng: np.random.Generator,
    sim: PanelNull | None = None,
) -> sc.Card:
    """Measure one panel test (everything except BH, the hurdle and the grade, which
    `scorecard.finish` applies across tests). `sim`: simulated markets, for an indicator made
    from the same prices as its labels."""
    if card.timing != "leading":
        raise DataError(f"{card.indicator}: panel tests score leading indicators only")
    train = _years(p.dates, *TRAINING)
    card.n_events = spells(p, train)
    card.n_events_disc = spells(p, _years(p.dates, *DISCOVERY))
    if card.n_events_disc < sc.MIN_EVENTS or card.n_events < sc.MIN_EVENTS:
        card.status = "not enough events before 2000"
        return card
    t_rows = _rows(p, *TRAINING)
    card.base_rate = float(np.mean(p.y[t_rows]))
    card.auc_train = pooled_auc(p.x, p.y, t_rows)
    # Discovery: the hurdle.
    card.pooled = len(p.codes) > 1
    same = copy.deepcopy(rng)  # draws the tested set again for leave-one-episode-out
    card.auc_disc, card.p_disc_us = pooled_m3(p, _rows(p, *DISCOVERY), settings, rng)
    card.auc_pooled, card.p_pooled = card.auc_disc, card.p_disc_us
    card.p_hurdle = card.p_disc_us
    if sim is not None:
        null = sim.aucs
        card.p_sim, card.sim_paths = null.p(DISC, card.auc_disc), null.used(DISC)
        card.sim_left_out = len(null.aucs[DISC]) - card.sim_paths
        card.sim_size = null.size()
        card.p_hurdle = max(card.p_disc_us, card.p_sim)
    # Replication.
    rep = replication(p, settings, rng)
    if sim is not None:
        rep = _simulated_replication(p, rep, sim.aucs)
    if "1990s" in rep:
        card.auc_rep_1990s, card.p_rep_1990s = rep["1990s"]
    if "pre1970" in rep:
        card.auc_rep_pre1970, card.p_rep_pre1970 = rep["pre1970"]
    card.replication, card.confirm_p = sc._replication_share(rep)
    # Skill on the training weeks.
    sk = skill(p, settings.boot_reps, rng)
    card.auc10, card.bss10, card.j10 = sk.auc10, sk.bss10, sk.j10
    card.auc_lo, card.auc_hi = sk.auc_ci
    card.bss, card.log_loss, card.log_loss_base = sk.bss, sk.log_loss, sk.log_loss_base
    card.hit_rate, card.false_alarm = sk.hit, sk.false_alarm
    card.decade_aucs = decade_aucs(p)
    card.market_aucs = sector_aucs(p)  # per sector (the market card's per-market field)
    aucs = _stability_aucs(p)
    card.stability, card.stability_n = sc._stability(aucs), len(aucs)
    if card.p_hurdle < sc.LOEO_CHECK_BELOW:
        card.loeo_run = True
        card.rests_on_one_episode, card.loeo_worst, card.loeo_worst_p = loeo(
            p, settings, same, sim=None if sim is None else sim.aucs
        )
    card.noise_line = noise_line(p, settings, rng) if sim is None else simulated_noise_line(sim)
    return card


# ---- the holdout (spec/decisions.md 2026-12-21, part 7b)


def _holdout_cells(p: Panel, first_test_year: int) -> Bools:
    """Return the cells from 1 January of `first_test_year` with feature and label known."""
    return np.asarray((p.dates.year >= first_test_year)[:, None] & _has(p), dtype=bool)


def holdout_noise_line(
    p: Panel, first_test_year: int, last_year: int, settings: sc.Settings,
    rng: np.random.Generator,
) -> float:  # fmt: skip
    """Return the 95th percentile of the raw holdout Accuracy Score of multivariate IAAFT
    surrogates of the panel run through the holdout score (§10c.7 gate 3; R inside each draw
    from `settings.noise_rep_surrogates` surrogates)."""
    rep_settings = replace(settings, surrogates=settings.noise_rep_surrogates)
    span = (first_test_year, last_year)
    scores: list[float] = []
    for pk in _noise_panels(p, settings, rng):
        try:
            sk = skill(pk, settings.boot_reps, rng, first_test_year)
            a, pv = pooled_m3(pk, _holdout_cells(pk, first_test_year), rep_settings, rng)
        except DataError:
            continue
        scores.append(sc.raw_score(sk, sc._stability(_stability_aucs(pk, span)),
                                   sc._holdout_replication(a, pv)))  # fmt: skip
    if not scores:
        raise DataError("no noise draw could be scored")
    return float(np.percentile(scores, 95))


def simulated_holdout_noise_line(sim: PanelNull) -> float:
    """Return the 95th percentile of the raw holdout Accuracy Score of the simulated markets,
    each one's p the larger of its surrogate p and its rank among the other paths. A market with
    fewer than 3 events at the month ends has no rank and is left out, as from the p."""
    scores: list[float] = []
    for d in sim.draws:
        if np.isnan(sim.aucs.aucs[DISC][d.path]):
            continue
        a, pv = d.replication[DISC]
        r = sc._holdout_replication(a, max(pv, sim.aucs.p_of_path(DISC, d.path)))
        scores.append(sc.raw_score(d.skill, d.stability, r))
    if not scores:
        raise DataError("no noise draw could be scored")
    return float(np.percentile(scores, 95))


def holdout_panel_card(
    card: sc.HoldoutCard,
    p: Panel,
    settings: sc.Settings,
    rng: np.random.Generator,
    first_test_year: int,
    sim: PanelNull | None = None,
) -> sc.HoldoutCard:
    """Measure one panel test on the holdout cells (from 1 January of `first_test_year`): the
    descriptive part always, LOEO and the noise line only when `card.full`. `sim`: simulated
    markets, for an indicator made from the same prices as its labels."""
    paths = None if sim is None else sim.aucs
    if card.timing != "leading":
        raise DataError(f"{card.indicator}: panel tests score leading indicators only")
    hold = _holdout_cells(p, first_test_year)
    card.n_events = spells(p, np.asarray(p.dates.year >= first_test_year, dtype=bool))
    if card.n_events < sc.MIN_EVENTS:
        card.status = "not enough events in the holdout"
        return card
    last_year = int(p.dates[hold.any(axis=1)].year.max())
    fit_y: list[Floats] = []
    for j in range(len(p.codes)):
        r = np.asarray(p.dates.year >= sc.FIT_FROM, dtype=bool) & _has(p)[:, j]
        split = frozen_split(p.dates[r], first_test_year, p.horizon_months)
        if split:
            fit_y.append(p.y[r, j][split[0].train])
    if not fit_y:
        raise DataError("no frozen fit: one side of the split is empty")
    card.base_rate_train = float(np.mean(np.concatenate(fit_y)))
    same = copy.deepcopy(rng)  # draws the tested set again for leave-one-episode-out
    card.auc, card.p_surrogate = pooled_m3(p, hold, settings, rng)
    sc.set_holdout_p(card, paths)
    sk = skill(p, settings.boot_reps, rng, first_test_year)
    card.auc10, card.bss10, card.j10 = sk.auc10, sk.bss10, sk.j10
    card.auc_lo, card.auc_hi = sk.auc_ci
    card.bss, card.hit_rate, card.false_alarm = sk.bss, sk.hit, sk.false_alarm
    card.decade_aucs = decade_aucs(p, first_test_year, last_year)
    card.stability = sc._stability(_stability_aucs(p, (first_test_year, last_year)))
    card.replication = sc._holdout_replication(card.auc, card.p)
    if not card.full:
        return card
    if card.p < sc.LOEO_CHECK_BELOW:
        card.loeo_run = True
        card.rests_on_one_episode, card.loeo_worst, card.loeo_worst_p = loeo(
            p, settings, same, hold, paths
        )
    card.noise_line = (
        holdout_noise_line(p, first_test_year, last_year, settings, rng)
        if sim is None
        else simulated_holdout_noise_line(sim)
    )
    return card
