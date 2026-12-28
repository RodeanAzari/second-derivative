"""Sector training scorecards (spec/09b, spec/10 §10b-§10c; phase 3b step 4): data in.

Builds every sector indicator's weekly feature for each sector it has a sign for
(`backtest.sector_features`), the sector labels of phase 3b step 1 on the weekly grid, and one
`validation.panel.Panel` per indicator x sector score; adds the negative and positive controls;
runs them in parallel. Grid: weekly from the first French daily return (1926-07) to 1999; nothing
after 1999 is scored or used, labels included (they are cut at 1999-12-31 as in step 1, so the
last year's weeks are open and not scored). Experimental sectors (`ai_infra`, `big_tech`: loose
proxies) are listed, not tested.
"""

import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from second_derivative.analog.events import declines_from_highs
from second_derivative.backtest import controls as ctl
from second_derivative.backtest import features as ft
from second_derivative.backtest import scorecards as scs
from second_derivative.backtest.labels import bottoming_label, rebound_label
from second_derivative.backtest.sector_features import sector_feature
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.sectors import inputs as si
from second_derivative.sectors.labels import drop_label, opportunity_label, relative_label
from second_derivative.sectors.registry import SectorConfig
from second_derivative.store.schema import worker_reader
from second_derivative.validation import montecarlo as mc
from second_derivative.validation import panel as pn
from second_derivative.validation import scorecard as sc

GRID_START = date(1926, 7, 1)
TRAINING_END = date(1999, 12, 31)
# Sector data as known when the test design was fixed: later re-downloads (revisions) are not
# read, so a rerun sees the same history.
LABEL_DATE = date(2026, 12, 1)
HORIZON = {"sector_correction_risk": 12, "sector_relative_risk": 12, "sector_bottoming": 3,
           "sector_rebound": 12, "sector_relative_opportunity": 12,
           "sector_long_run_opportunity": 36}  # fmt: skip
CONTROL_SCORES = ("sector_correction_risk", "sector_relative_risk")
# Batch 2 (phase 3b step 4b, owner 2026-12-02): the crowding and valuation indicators and every
# test of the two Relative Opportunity scores, a family of its own with controls on those scores.
NEW_SCORES = ("sector_relative_opportunity", "sector_long_run_opportunity")
BATCH2_INDICATORS = frozenset({
    "sg__dividend_yield_vs_market", "sg__relative_valuation_vs_market", "sg__net_issuance_12m",
    "sg__firm_share_growth_3y", "sg__market_value_share_z10y",
})  # fmt: skip
BATCH_CONTROL_SCORES = {1: CONTROL_SCORES, 2: NEW_SCORES}


def in_batch(indicator: str, score: str, batch: int) -> bool:
    """Return True if the test (indicator x score) belongs to `batch`: 2 = a batch-2 indicator
    or a Relative Opportunity score, 1 = every other test (the step-4 run)."""
    second = indicator in BATCH2_INDICATORS or score in NEW_SCORES
    return second if batch == 2 else not second


CONTROL_STREAM = 7  # SeedSequence entropy word for the sector controls
WINDOW_BEFORE_WEEKS = 104


def grid(end: date = TRAINING_END) -> list[date]:
    """Return the weekly grid of the sector tests, 1926-07 to `end` (1999 in training)."""
    return weekly_grid(GRID_START, end)


@dataclass(frozen=True)
class SectorInputs:
    """One sector's labels, early-warning weeks and episode windows on the grid, and its
    drawdown from its 52-week high (for the positive control)."""

    labels: dict[str, np.ndarray]  # score -> label (1, 0, NaN)
    calm: dict[str, np.ndarray]  # score -> early-warning weeks
    windows: tuple[sc.Window, ...]
    drawdown: np.ndarray


def _cut(series: pd.Series, end: date = TRAINING_END) -> pd.Series:
    s = series.loc[: pd.Timestamp(end)]
    s.index = pd.DatetimeIndex(s.index)
    return s


def sector_inputs(
    level: pd.Series,
    market: pd.Series,
    threshold: float,
    dates: pd.DatetimeIndex,
    end: date = TRAINING_END,
) -> SectorInputs:
    """Return a sector's inputs on `dates` from its total-return index and the market's (both
    cut at `end`: 1999 in training, the window's label date in the holdout).

    Labels (phase 3b step 1): Correction Risk = a fall of T_s within 12 months; Relative Risk =
    trailing the market's total return by 10+ points over 12 months; Bottoming and Rebound =
    the §10 definitions with T_s as the episode depth; Relative Opportunity = beating the
    market by 10+ points over 12 months, Long-run by 20+ over 36 (step 4b). Early-warning
    weeks: for Correction Risk the sector within T_s / 2 of its 52-week high (the market's 5%
    for a 10% threshold, scaled); every week for the others (Bottoming and Rebound condition on
    the episode already; Relative Risk has no "already under way" state of its own). Episode
    windows: each decline of T_s
    from a high, recovered by `end`, from 104 weeks before its peak to its recovery."""
    lv, mk = _cut(level, end), _cut(market, end)
    labels = {
        "sector_correction_risk": drop_label(lv, threshold, 12),
        "sector_relative_risk": relative_label(lv, mk, 12),
        "sector_bottoming": bottoming_label(lv, threshold),
        "sector_rebound": rebound_label(lv, threshold),
        "sector_relative_opportunity": opportunity_label(lv, mk, 12),
        "sector_long_run_opportunity": opportunity_label(lv, mk, 36),
    }
    on = {k: v.reindex(dates).to_numpy(dtype="float64") for k, v in labels.items()}
    dd = 1.0 - lv / lv.rolling("365D").max()
    near = (dd <= threshold / 2).reindex(dates).fillna(False).to_numpy(dtype=bool)
    every = np.ones(len(dates), dtype=bool)
    calm = {k: (near if k == "sector_correction_risk" else every) for k in labels}
    windows = tuple(
        sc.Window(f"{d.peak:%Y-%m}", d.peak - pd.Timedelta(weeks=WINDOW_BEFORE_WEEKS), d.recovery)
        for d in declines_from_highs(lv, min_depth=threshold)
        if d.recovery is not None
    )
    drawdown = dd.reindex(dates, method="ffill").to_numpy(dtype="float64")
    return SectorInputs(on, calm, windows, drawdown)


def load_sector_inputs(
    con: duckdb.DuckDBPyConnection,
    sectors: Sequence[SectorConfig],
    thresholds: Mapping[str, float],
    dates: pd.DatetimeIndex,
    end: date = TRAINING_END,
) -> dict[str, SectorInputs]:
    """Return each sector's inputs from the data known on `LABEL_DATE`, cut at `end`."""
    market = si.market_level(con, LABEL_DATE)
    return {
        c.id: sector_inputs(
            si.sector_level(con, c, LABEL_DATE), market, thresholds[c.id], dates, end
        )
        for c in sectors
    }


def testable(sectors: Sequence[SectorConfig]) -> list[SectorConfig]:
    """Return the sectors that are tested (not experimental)."""
    return [c for c in sectors if not c.experimental]


def feature_jobs(
    specs: Mapping[str, IndicatorSpec], sectors: Sequence[SectorConfig]
) -> list[tuple[str, str]]:
    """Return every (indicator, sector) whose weekly feature the tests need, sorted."""
    ids = {c.id for c in testable(sectors)}
    return sorted((i, s) for i, spec in specs.items() for s in spec.sector_feeds if s in ids)


def _feature_one(
    args: tuple[str, IndicatorSpec, SectorConfig, list[date]],
) -> tuple[pd.Series, pd.Series, str] | str:
    db, spec, cfg, g = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        f = sector_feature(worker_reader(db), spec, cfg, g)
        return f.value, f.pct, f.path
    except DataError as exc:
        return f"no usable data before 2000 ({exc})"


def features(
    db: str,
    specs: Mapping[str, IndicatorSpec],
    sectors: Sequence[SectorConfig],
    g: list[date],
    workers: int,
) -> dict[tuple[str, str], tuple[pd.Series, pd.Series, str] | str]:
    """Return each (indicator, sector)'s (value, pct, path) on the grid, or why it has none
    (in parallel)."""
    cfgs = {c.id: c for c in sectors}
    keys = feature_jobs(specs, sectors)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = pool.map(_feature_one, [(db, specs[i], cfgs[s], g) for i, s in keys])
        return dict(zip(keys, out, strict=True))


def build_panel(
    spec: IndicatorSpec,
    score: str,
    feats: Mapping[tuple[str, str], tuple[pd.Series, pd.Series, str] | str],
    inputs: Mapping[str, SectorInputs],
    dates: pd.DatetimeIndex,
    ranks: Mapping[tuple[str, str], np.ndarray] | None = None,
) -> pn.Panel | str:
    """Return the test's panel over the tested sectors with a sign for `score` and a feature,
    or why there is none. It ranks `features.WeeklyFeature.tested`; one sector where that is
    refused (an undeclared resting value) refuses the test. `ranks`: the same already worked out
    (simulated markets, whose `feats` hold only some of the weeks)."""
    codes, xs, ys, calms, flags, windows = [], [], [], [], [], []
    reasons: list[str] = []
    for sector, signs in sorted(spec.sector_feeds.items()):
        if score not in signs or sector not in inputs:
            continue
        f = feats.get((spec.id, sector))
        if f is None or isinstance(f, str):
            reasons.append(f"{sector}: {f or 'no feature'}")
            continue
        value, pct, _ = f
        sign = signs[score]
        if ranks is not None:
            tested = ranks[spec.id, sector]
        else:
            try:
                weekly = ft.WeeklyFeature(value, pct, "live", spec.resting_value)
                tested = weekly.tested.to_numpy()
            except DataError as exc:
                return f"{sector}: {exc}"
        x = tested if sign == 1 else 100.0 - tested
        codes.append(sector)
        xs.append(x)
        ys.append(inputs[sector].labels[score])
        calms.append(inputs[sector].calm[score])
        flags.append(scs.flag_from(spec, sign, value, pct))
        windows.append(inputs[sector].windows)
    if not codes:
        return "; ".join(reasons) if reasons else "no tested sector has a sign for this score"
    return pn.Panel(tuple(codes), dates, np.column_stack(xs), np.column_stack(ys),
                    np.column_stack(calms), np.column_stack(flags), HORIZON[score],
                    tuple(windows))  # fmt: skip


@dataclass(frozen=True)
class PanelJob:
    """One panel test: an indicator (or control) x sector score."""

    card: sc.Card
    panel: pn.Panel
    settings: sc.Settings
    seed: int
    sim: pn.PanelNull | None = None  # simulated markets, if the indicator reads their prices


def run_one(job: PanelJob) -> sc.Card:
    """Run one panel test; a `DataError` becomes that card's not-tested reason."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(job.seed)
    try:
        return pn.run_panel_card(job.card, job.panel, job.settings, rng, job.sim)
    except DataError as exc:
        c = job.card
        return sc.Card(c.indicator, c.score, c.tier, c.primary, c.timing, c.lookahead_risk,
                       status=f"could not be scored: {exc}", control=c.control)  # fmt: skip


def _pct(x: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    return ctl._pct(x, dates)


def _with_x(p: pn.Panel, x: np.ndarray) -> pn.Panel:
    flag = np.where(np.isnan(x), np.nan, (x >= ctl.FLAG_PCT).astype("float64"))
    return replace(p, x=x, flag=flag)


def build_controls(
    templates: Mapping[str, pn.Panel],
    real: Mapping[str, Mapping[str, pn.Panel]],
    inputs: Mapping[str, SectorInputs],
    rng: np.random.Generator,
) -> list[tuple[str, str, str, pn.Panel]]:
    """Return (name, kind, score, panel) for the sector controls (as `backtest.controls`, per
    sector column). `templates`: score -> a panel over every tested sector (its labels, weeks
    and windows). `real`: score -> {indicator: its tested panel}. Negative: Gaussian random
    walks (one per sector), real panels with each sector's weeks shuffled in two-year blocks,
    and lagged 24 months; positive: a noisy copy of each sector's outcome, and (Correction
    Risk) each sector's drawdown from its 52-week high moved 52 weeks earlier."""
    out: list[tuple[str, str, str, pn.Panel]] = []
    for score in templates:
        t = templates[score]
        n, m = t.x.shape
        for i in range(ctl.PER_KIND):
            x = np.column_stack([_pct(mc.random_walk(n, rng), t.dates) for _ in range(m)])
            out.append((f"placebo_random_walk_{i + 1:02d}", "negative", score, _with_x(t, x)))
        pool = sorted(real.get(score, {}))
        chosen = sorted(rng.choice(pool, size=min(ctl.PER_KIND, len(pool)), replace=False))
        for ind in chosen:
            p = real[score][ind]
            sh = np.column_stack(
                [ctl.block_shuffle(p.x[:, j], ctl.BLOCK_WEEKS, rng) for j in range(len(p.codes))]
            )
            out.append((f"placebo_shuffled_dates:{ind}", "negative", score, _with_x(p, sh)))
            lag = np.column_stack([mc.lagged(p.x[:, j], ctl.LAG_WEEKS)
                                   for j in range(len(p.codes))])  # fmt: skip
            out.append((f"placebo_lagged_24m:{ind}", "negative", score, _with_x(p, lag)))
        noisy = np.column_stack(
            [_pct(ctl.noisy_outcome(t.y[:, j], ctl.NOISE_SD, rng), t.dates) for j in range(m)]
        )
        out.append(("control_noisy_outcome", "positive", score, _with_x(t, noisy)))
        if score == "sector_correction_risk":
            led = np.column_stack(
                [_pct(mc.led(inputs[c].drawdown, ctl.LEAD_WEEKS), t.dates) for c in t.codes]
            )
            out.append(("control_drawdown_led_12m", "positive", score, _with_x(t, led)))
    return out


def template(score: str, inputs: Mapping[str, SectorInputs], dates: pd.DatetimeIndex) -> pn.Panel:
    """Return a panel over every tested sector carrying `score`'s labels (x all NaN)."""
    codes = tuple(sorted(inputs))
    m = len(codes)
    return pn.Panel(
        codes, dates, np.full((len(dates), m), np.nan),
        np.column_stack([inputs[c].labels[score] for c in codes]),
        np.column_stack([inputs[c].calm[score] for c in codes]),
        np.full((len(dates), m), np.nan), HORIZON[score],
        tuple(inputs[c].windows for c in codes),
    )  # fmt: skip


def panel_jobs(
    panels: Mapping[tuple[str, str], pn.Panel | str],
    specs: Mapping[str, IndicatorSpec],
    inputs: Mapping[str, SectorInputs],
    dates: pd.DatetimeIndex,
    settings: sc.Settings,
    surrogates_by_tier: Mapping[str, int],
    seed: int,
    control_scores: Sequence[str] = CONTROL_SCORES,
    nulls: Mapping[tuple[str, str], pn.PanelNull] | None = None,
) -> tuple[list[sc.Card], list[PanelJob]]:
    """Return the cards that cannot be run (with why) and one job per (indicator, score) in
    `panels` with a panel and per control (on `control_scores`). Seeds come from one
    SeedSequence over the sorted tests (and their own stream for the controls), so results do
    not depend on `workers`; each test uses its tier's frozen surrogate count (tier N uses tier
    A's). `nulls`: simulated markets by (indicator, score) (`backtest.simulated_sector_run`); the
    controls have none."""
    tests = sorted(panels)
    seeds = np.random.SeedSequence(seed).generate_state(len(tests), dtype=np.uint32)
    jobs: list[PanelJob] = []
    cards: list[sc.Card] = []
    real: dict[str, dict[str, pn.Panel]] = {}
    for (ind, score), sd in zip(tests, seeds, strict=True):
        spec = specs[ind]
        card = sc.Card(ind, score, spec.tier, spec.primary_target.score == score, spec.timing,
                       spec.lookahead_risk)  # fmt: skip
        p = panels[(ind, score)]
        if isinstance(p, str):
            card.status = p
            cards.append(card)
            continue
        own = replace(settings, surrogates=surrogates_by_tier[spec.tier])
        jobs.append(PanelJob(card, p, own, int(sd), (nulls or {}).get((ind, score))))
        real.setdefault(score, {})[ind] = p
    build_seed, run_seed = np.random.SeedSequence([seed, CONTROL_STREAM]).spawn(2)
    templates = {s: template(s, inputs, dates) for s in control_scores}
    made = build_controls(templates, real, inputs, np.random.default_rng(build_seed))
    c_seeds = run_seed.generate_state(len(made), dtype=np.uint32)
    own = replace(settings, surrogates=surrogates_by_tier[scs.CONTROL_SURROGATES_FROM])
    for (name, kind, score, p), sd in zip(made, c_seeds, strict=True):
        card = sc.Card(name, score, "N", True, "leading", False, control=kind)
        jobs.append(PanelJob(card, p, own, int(sd)))
    return cards, jobs


def run_all(
    panels: Mapping[tuple[str, str], pn.Panel | str],
    specs: Mapping[str, IndicatorSpec],
    inputs: Mapping[str, SectorInputs],
    dates: pd.DatetimeIndex,
    settings: sc.Settings,
    surrogates_by_tier: Mapping[str, int],
    seed: int,
    workers: int,
    checkpoint: Path | None = None,
    control_scores: Sequence[str] = CONTROL_SCORES,
    nulls: Mapping[tuple[str, str], pn.PanelNull] | None = None,
) -> list[sc.Card]:
    """Return one card per (indicator, score) in `panels` and per control (`panel_jobs`)."""
    cards, jobs = panel_jobs(panels, specs, inputs, dates, settings, surrogates_by_tier, seed,
                             control_scores, nulls)  # fmt: skip
    cards.extend(scs.run_jobs(jobs, workers, checkpoint, runner=run_one))
    return sorted(cards, key=lambda c: (c.control, c.indicator, c.score))


# ---- the holdout (spec/decisions.md 2026-12-21, part 7b)


@dataclass(frozen=True)
class HoldoutPanelJob:
    """One sector holdout test: its card, panel, Monte Carlo settings and seed."""

    card: sc.HoldoutCard
    panel: pn.Panel
    settings: sc.Settings
    seed: int
    sim: pn.PanelNull | None = None  # simulated markets, if the indicator reads their prices


def _holdout_card(c: sc.Card, passed: bool) -> sc.HoldoutCard:
    return sc.HoldoutCard(c.indicator, c.score, c.tier, c.timing, c.lookahead_risk, passed,
                          passed, control=c.control)  # fmt: skip


def holdout_jobs(
    idle: Sequence[sc.Card], jobs: Sequence[PanelJob], hurdles: Mapping[tuple[str, str], bool]
) -> tuple[list[HoldoutPanelJob], list[sc.HoldoutCard]]:
    """Return `panel_jobs`' jobs and idle cards as holdout ones: a test is measured in full
    when it passed its tier hurdle in training (`hurdles`), same panel, settings, seed and
    simulated markets."""
    out = [
        HoldoutPanelJob(
            _holdout_card(j.card, hurdles.get((j.card.indicator, j.card.score), False)),
            j.panel, j.settings, j.seed, j.sim,
        )
        for j in jobs
    ]  # fmt: skip
    rest = []
    for c in idle:
        h = _holdout_card(c, hurdles.get((c.indicator, c.score), False))
        h.status = c.status
        rest.append(h)
    return out, rest


def run_holdout_job(job: HoldoutPanelJob, first_test_year: int) -> sc.HoldoutCard:
    """Run one sector holdout test; a `DataError` becomes that card's status."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(job.seed)
    try:
        return pn.holdout_panel_card(job.card, job.panel, job.settings, rng, first_test_year,
                                     job.sim)  # fmt: skip
    except DataError as exc:
        job.card.status = f"could not be scored: {exc}"
        return job.card
