"""Training scorecards for the MVP indicators (spec/10 §10b, §10c; phase 1 step 10): data in.

Builds, for every MVP indicator x score it feeds, the weekly US sample (feature, label,
early-warning weeks, frozen flag) and, for indicators with international versions, the pooled
discovery samples; then runs `validation.scorecard.run_card` on each test in parallel. Nothing
after 1999 is scored; labels may look ahead to 2003-01-31 (as for the baselines).
"""

import hashlib
import os
import pickle
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import TypeVar

import duckdb
import numpy as np
import pandas as pd
import structlog
import yaml

from second_derivative.analog.events import declines_from_highs
from second_derivative.backtest import baselines as bl
from second_derivative.backtest import controls as ctl
from second_derivative.backtest.features import weekly_feature
from second_derivative.backtest.labels import (
    bottoming_label,
    detection_label,
    market_label,
    rebound_label,
)
from second_derivative.backtest.window import TRAINING, Window
from second_derivative.errors import ConfigError, DataError
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.store.asof import asof
from second_derivative.store.schema import worker_reader
from second_derivative.validation import scorecard as sc
from second_derivative.validation.international import IntlConfig, market_version
from second_derivative.validation.markets import MarketsConfig
from second_derivative.validation.simulated_null import SimulatedNull

log = structlog.get_logger(__name__)

LABEL_AS_OF = bl.LABEL_AS_OF
HURDLES = Path("config/hurdles.yaml")
NEAR_HIGH = -0.05  # early-warning weeks: S&P 500 within 5% of its 52-week high (§10c.2)
DEFAULT_FLAG_PCT = 80.0  # §10c.2
HORIZON = {"correction_risk": 12, "bear_risk": 12, "recession_risk": 12, "bottoming": 3,
           "rebound": 12}  # fmt: skip
DETECTION = "detection"  # the label coincident indicators are graded on, in `Common`
NOT_INGESTED = {
    "aaii": "AAII survey not ingested: aaii.com blocks automated downloads",
}
MARKET_LABELS = Path("config/market_labels.yaml")
CONTROL_SURROGATES_FROM = "A"  # tier N controls use tier A's surrogate count and hurdle
DETECTION_CONTROL = " (detection)"
CONTROL_STREAM = 6  # SeedSequence entropy word for the controls (M6)
# LOEO windows: every S&P 500 episode (10%+ from the high) on record that peaks before 2000. The
# check itself skips those that miss the tested weeks; that of 1929 recovered only in 1954.
WINDOW_FIRST = pd.Timestamp("1927-01-01")
WINDOW_LAST = pd.Timestamp("1999-12-31")


@dataclass(frozen=True)
class Common:
    """What every test shares: the grid, labels, early-warning weeks, recession weeks and the
    S&P 500 episode windows for leave-one-episode-out."""

    grid: list[date]
    labels: pd.DataFrame  # one column per score and `DETECTION`, on the grid
    calm: pd.DataFrame  # the same columns
    in_recession: np.ndarray
    recession_starts: np.ndarray
    windows: tuple[sc.Window, ...]
    month_ends: list[date]  # last grid date of each month
    us_crs_monthly: pd.Series  # Correction Risk label on those dates


def score_labels(con: duckdb.DuckDBPyConnection, window: Window = TRAINING) -> pd.DataFrame:
    """Return the labels of all five scores on the window's grid, from prices and NBER dates
    as known on its label date (NaN where a label is open or, for Bottoming and Rebound,
    outside a drawdown episode that has recovered by then)."""
    idx = pd.DatetimeIndex(bl.grid(window))
    labels = bl.weekly_labels(con, window)
    spx = asof(con, "yahoo:^GSPC:close", window.label_as_of)["value"]
    spx.index = pd.DatetimeIndex(spx.index)
    labels["bottoming"] = bottoming_label(spx).reindex(idx).to_numpy()
    labels["rebound"] = rebound_label(spx).reindex(idx).to_numpy()
    return labels


def common_inputs(
    con: duckdb.DuckDBPyConnection,
    window: Window = TRAINING,
    window_first: pd.Timestamp = WINDOW_FIRST,
    window_last: pd.Timestamp = WINDOW_LAST,
) -> Common:
    """Return the shared inputs on `window`'s grid (labels as known on its label date); LOEO
    windows of the S&P 500 declines of 10%+ peaking from `window_first` to `window_last` that
    have recovered by then."""
    grid = bl.grid(window)
    idx = pd.DatetimeIndex(grid)
    labels = score_labels(con, window)
    spx = asof(con, "yahoo:^GSPC:close", window.label_as_of)["value"]
    spx.index = pd.DatetimeIndex(spx.index)
    high = spx.rolling("365D").max()
    near = (spx / high - 1.0 >= NEAR_HIGH).reindex(idx).to_numpy()
    usrec = asof(con, "fred:USREC", window.label_as_of)["value"]
    usrec.index = pd.DatetimeIndex(usrec.index)
    month = idx.to_period("M").to_timestamp()
    rec = usrec.reindex(month).fillna(0.0).to_numpy() == 1.0
    starts = rec & ~np.r_[False, rec[:-1]]
    dated = pd.Timestamp(window.label_as_of) - pd.DateOffset(months=bl.NBER_DATING_LAG_MONTHS)
    labels[DETECTION] = detection_label(idx, usrec, dated)
    calm = pd.DataFrame(
        {"correction_risk": near, "bear_risk": near, "recession_risk": ~rec,
         "bottoming": np.ones(len(idx), bool), "rebound": np.ones(len(idx), bool),
         DETECTION: np.ones(len(idx), bool)},
        index=idx,
    )  # fmt: skip
    windows = tuple(
        sc.Window(f"{d.peak:%Y-%m}", d.peak - pd.Timedelta(weeks=104), d.recovery)
        for d in declines_from_highs(spx, min_depth=0.10)
        if d.recovery is not None and window_first <= d.peak <= window_last
    )  # fmt: skip
    ends = [d for i, d in enumerate(grid) if i + 1 == len(grid) or grid[i + 1].month != d.month]
    us = labels["correction_risk"].reindex(pd.DatetimeIndex(ends))
    return Common(grid, labels, calm, rec, starts, windows, ends, us)


def flag_from(spec: IndicatorSpec, sign: int, value: pd.Series, pct: pd.Series) -> np.ndarray:
    """Return the frozen warning flag: the YAML threshold when it points the same way as the
    score's sign (above <-> +1), else the oriented percentile >= 80 (§10c.2)."""
    oriented = pct if sign == 1 else 100.0 - pct
    for th in spec.thresholds:
        if th.above == (sign == 1):
            hit = (value >= th.value) if th.above else (value <= th.value)
            return np.where(value.isna() | pct.isna(), np.nan, hit.astype("float64"))
    return np.where(pct.isna(), np.nan, (oriented >= DEFAULT_FLAG_PCT).astype("float64"))


def not_tested(spec: IndicatorSpec) -> str | None:
    """Return why an MVP indicator cannot be tested yet, or None."""
    if spec.source.provider in NOT_INGESTED:
        return NOT_INGESTED[spec.source.provider]
    if spec.status == "paid":
        return "paid data: ICE spreads not licensed (CLAUDE.md §0 decision 2)"
    return None


def _market_thresholds() -> dict[str, float]:
    raw = yaml.safe_load(MARKET_LABELS.read_text(encoding="utf-8"))
    if not raw.get("frozen"):
        raise DataError(f"{MARKET_LABELS}: thresholds are not frozen")
    return {code: float(v["threshold"]) for code, v in raw["discovery"].items()}


def build_pool(
    con: duckdb.DuckDBPyConnection,
    common: Common,
    us_spec: IndicatorSpec,
    us_pct: pd.Series,
    intl: IntlConfig,
    markets: MarketsConfig,
) -> sc.Pool:
    """Return the pooled discovery samples of one indicator (Correction Risk, monthly)."""
    sign = us_spec.feeds["correction_risk"]
    thresholds = _market_thresholds()
    ends = pd.DatetimeIndex(common.month_ends)
    months = ends.to_period("M").to_timestamp()
    us_x = us_pct.reindex(ends).to_numpy()
    us_x = us_x if sign == 1 else 100.0 - us_x
    us_y = common.us_crs_monthly.to_numpy()
    cols_x, cols_y, masks, codes = (
        [us_x],
        [us_y],
        [~np.isnan(us_x) & ~np.isnan(us_y)],
        ["US"],
    )
    entry = intl.indicators[us_spec.id]
    for cc in entry.markets:
        spec = market_version(us_spec, entry, cc)
        f = weekly_feature(con, spec, common.month_ends)
        x = f.tested.to_numpy()
        x = x if sign == 1 else 100.0 - x
        levels = asof(con, f"fred:{markets.markets[cc].share.id}", LABEL_AS_OF)["value"]
        levels.index = pd.DatetimeIndex(levels.index)
        y = market_label(levels, thresholds[cc]).reindex(months).to_numpy()
        cols_x.append(x)
        cols_y.append(y)
        masks.append(~np.isnan(x) & ~np.isnan(y))
        codes.append(cc)
    return sc.Pool(tuple(codes), months, np.column_stack(cols_x), np.column_stack(cols_y),
                   np.column_stack(masks))  # fmt: skip


@dataclass(frozen=True)
class Prepared:
    """One indicator's inputs, ready for its tests."""

    spec: IndicatorSpec
    samples: dict[str, sc.UsSample]  # score -> sample
    pool: sc.Pool | None
    path: str  # how the weekly feature was computed ("once" or "live")
    value: np.ndarray | None = None  # the weekly value (simulated markets start from it)


def prepare(
    con: duckdb.DuckDBPyConnection,
    common: Common,
    spec: IndicatorSpec,
    intl: IntlConfig,
    markets: MarketsConfig,
    with_pool: bool = True,
) -> Prepared:
    """Return an indicator's US samples (one per score fed) and, with `with_pool`, its pool, if
    any (the holdout scores the US samples only; held-out markets are their own component)."""
    f = weekly_feature(con, spec, common.grid)
    tested = f.tested.to_numpy(dtype="float64")
    samples: dict[str, sc.UsSample] = {}
    for score, sign in spec.feeds.items():
        x = tested if sign == 1 else 100.0 - tested
        coincident = spec.timing == "coincident"
        if coincident and score != "recession_risk":
            raise ConfigError(f"{spec.id}: only recessions have a detection label, not {score}")
        graded_on = DETECTION if coincident else score
        samples[score] = sc.UsSample(
            dates=pd.DatetimeIndex(common.grid),
            x=x,
            y=common.labels[graded_on].to_numpy(dtype="float64"),
            calm=common.calm[graded_on].to_numpy(dtype=bool),
            flag=flag_from(spec, sign, f.value, f.pct),
            horizon_months=HORIZON[score],
            timing=spec.timing,
            in_event=common.in_recession if coincident else None,
            event_starts=common.recession_starts if coincident else None,
        )
    pool = None
    if with_pool and spec.id in intl.indicators and "correction_risk" in spec.feeds:
        pool = build_pool(con, common, spec, f.tested, intl, markets)
    return Prepared(spec, samples, pool, f.path, f.value.to_numpy(dtype="float64"))


def _prepare_one(
    args: tuple[str, IndicatorSpec, Common, IntlConfig, MarketsConfig, bool],
) -> Prepared | str:
    db, spec, common, intl, markets, with_pool = args
    try:
        return prepare(worker_reader(db), common, spec, intl, markets, with_pool)
    except DataError as exc:
        return f"no usable data before 2000 ({exc})"


def prepare_all(
    db: str,
    common: Common,
    specs: Sequence[IndicatorSpec],
    intl: IntlConfig,
    markets: MarketsConfig,
    workers: int,
    with_pool: bool = True,
) -> dict[str, Prepared | str]:
    """Return each indicator's inputs, or why it could not be built (in parallel)."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        args = [(db, s, common, intl, markets, with_pool) for s in specs]
        out = pool.map(_prepare_one, args)
        return {s.id: r for s, r in zip(specs, out, strict=True)}


@dataclass(frozen=True)
class Job:
    """One test: an indicator (or control) x score, with its sample and pool."""

    card: sc.Card
    sample: sc.UsSample
    pool: sc.Pool | None
    windows: tuple[sc.Window, ...]
    settings: sc.Settings
    seed: int
    sim: SimulatedNull | None = None  # for indicators made from the label's own prices


def _run_one(job: Job) -> sc.Card:
    """Run one test; a `DataError` (the sample cannot support a test) becomes that card's
    not-tested reason, listed in the report, instead of stopping every other test."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(job.seed)
    try:
        return sc.run_card(job.card, job.sample, job.pool, job.windows, job.settings, rng, job.sim)
    except DataError as exc:
        c = job.card  # a fresh card: nothing half-measured is kept
        return sc.Card(c.indicator, c.score, c.tier, c.primary, c.timing, c.lookahead_risk,
                       status=f"could not be scored: {exc}", control=c.control)  # fmt: skip


J = TypeVar("J")


def job_key(job: object) -> str:
    """Return a hash of everything a test's result depends on besides the code: the card,
    sample, pool, windows, Monte Carlo settings and seed. Equal bytes mean equal inputs."""
    return hashlib.sha256(pickle.dumps(job, protocol=5)).hexdigest()


def _load_saved(checkpoint: Path, job: object) -> sc.Card | None:
    path = checkpoint / f"{job_key(job)}.pkl"
    if not path.exists():
        return None
    # Our own file, written by `_save` below from this run's code (the folder is per commit).
    card = pickle.loads(path.read_bytes())  # noqa: S301
    if not isinstance(card, sc.Card):
        raise DataError(f"{path}: not a saved scorecard")
    return card


def _save(checkpoint: Path, job: object, card: sc.Card) -> None:
    path = checkpoint / f"{job_key(job)}.pkl"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(card, protocol=5))
    os.replace(tmp, path)  # a crash mid-write never leaves a half card


def run_jobs(
    jobs: Sequence[J],
    workers: int,
    checkpoint: Path | None = None,
    runner: Callable[[J], sc.Card] = _run_one,  # type: ignore[assignment]  # default for Job
) -> list[sc.Card]:
    """Return each job's card, in job order, from `runner` (a top-level function, so it can be
    sent to the worker processes). With `checkpoint` (a folder for one code version), each card
    is saved as soon as it is measured and a job whose inputs match a saved card is not run
    again, so an interrupted run resumes where it stopped with identical results. A job that
    raises does not stop the others: they finish and are saved, then the run fails with every
    error (a crash in one test must not discard days of work on the rest)."""
    out: list[sc.Card | None] = [None] * len(jobs)
    todo = list(range(len(jobs)))
    if checkpoint is not None:
        checkpoint.mkdir(parents=True, exist_ok=True)
        out = [_load_saved(checkpoint, j) for j in jobs]
        todo = [i for i, c in enumerate(out) if c is None]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(runner, jobs[i]): i for i in todo}
            failed: list[tuple[int, BaseException]] = []
            for fut in as_completed(futures):
                i = futures[fut]
                exc = fut.exception()
                if exc is not None:
                    failed.append((i, exc))
                    log.error("test_failed", job=i, error=repr(exc))
                    continue
                card = fut.result()
                out[i] = card
                if checkpoint is not None:
                    _save(checkpoint, jobs[i], card)
        if failed:
            failed.sort(key=lambda t: t[0])
            what = "; ".join(f"job {i}: {exc!r}" for i, exc in failed)
            raise DataError(f"{len(failed)} tests failed: {what}") from failed[0][1]
    done = [c for c in out if c is not None]
    if len(done) != len(jobs):
        raise DataError(f"{len(jobs) - len(done)} tests returned no card")
    return done


def frozen_settings(path: Path = HURDLES) -> tuple[sc.Settings, dict[str, int]]:
    """Return the Monte Carlo settings with the frozen bootstrap draws, and the frozen M3
    surrogate count per tier, from `config/hurdles.yaml` (set by the M7 study, §10c.5)."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw.get("frozen") is not True:
            raise ConfigError(f"{path}: hurdles are not frozen")
        by_tier = {str(k): int(v) for k, v in raw["surrogates"].items()}
        boot = int(raw["bootstrap_reps"])
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if not by_tier or min(by_tier.values()) < 1 or boot < 1:
        raise ConfigError(f"{path}: surrogate and bootstrap counts must be positive")
    return replace(sc.Settings(), boot_reps=boot), by_tier


def _own_settings(
    settings: sc.Settings, tier: str, ind: str, surrogates_by_tier: Mapping[str, int] | None
) -> sc.Settings:
    if surrogates_by_tier is None:
        return settings
    tier = CONTROL_SURROGATES_FROM if tier == "N" else tier
    if tier not in surrogates_by_tier:
        raise ConfigError(f"{ind}: no frozen surrogate count for tier {tier}")
    return replace(settings, surrogates=surrogates_by_tier[tier])


def control_jobs(
    prepared: Mapping[str, Prepared | str],
    common: Common,
    drawdown: np.ndarray,
    settings: sc.Settings,
    seed: int,
    surrogates_by_tier: Mapping[str, int] | None = None,
) -> list[Job]:
    """Return the generated controls (`backtest.controls`) as tier N jobs: the shuffled and
    lagged ones are drawn from the tested real indicators (not themselves controls). Their seeds
    come from their own SeedSequence, so adding an indicator does not change them. With a
    coincident indicator, a second set is made on the detection label, from those indicators
    alone and with seeds of its own (names end in `DETECTION_CONTROL`)."""
    real: dict[str, dict[str, np.ndarray]] = {}
    templates: dict[str, sc.UsSample] = {}
    detectors: dict[str, sc.UsSample] = {}
    for ind, p in sorted(prepared.items()):
        if not isinstance(p, Prepared) or p.spec.tier == "N":
            continue
        for score, sample in p.samples.items():
            real.setdefault(score, {})[ind] = sample.x
            if sample.timing == "coincident":  # another label: never the score's template
                detectors[ind] = sample
            else:
                templates.setdefault(score, sample)
    streams = np.random.SeedSequence([seed, CONTROL_STREAM]).spawn(4)
    made = ctl.build(templates, real, drawdown, np.random.default_rng(streams[0]))
    seeds = list(streams[1].generate_state(len(made), dtype=np.uint32))
    if detectors:
        score = "recession_risk"
        more = ctl.build(
            {score: next(iter(detectors.values()))},
            {score: {i: s.x for i, s in detectors.items()}},
            drawdown,
            np.random.default_rng(streams[2]),
        )
        made += [replace(c, name=c.name + DETECTION_CONTROL) for c in more]
        seeds += list(streams[3].generate_state(len(more), dtype=np.uint32))
    own = _own_settings(settings, "N", "controls", surrogates_by_tier)
    return [
        Job(sc.Card(c.name, c.score, "N", True, c.sample.timing, False, control=c.kind),
            c.sample, None, common.windows, own, int(sd))
        for c, sd in zip(made, seeds, strict=True)
    ]  # fmt: skip


def run_all(
    prepared: Mapping[str, Prepared | str],
    specs: Mapping[str, IndicatorSpec],
    common: Common,
    settings: sc.Settings,
    seed: int,
    workers: int,
    surrogates_by_tier: Mapping[str, int] | None = None,
    extra: Sequence[Job] = (),
    checkpoint: Path | None = None,
    nulls: Mapping[tuple[str, str], SimulatedNull] | None = None,
) -> list[sc.Card]:
    """Return one card per indicator x score fed: measured, or marked with why not, plus one per
    `extra` job (the controls). Seeds come from one SeedSequence over the sorted tests, so
    results do not depend on `workers`. With `surrogates_by_tier`, each test's M3 surrogate
    count is its tier's (a missing tier is an error; tier N uses tier A's). Indicators of tier
    N (negative controls with a YAML) are marked `control="negative"`. `checkpoint`: see
    `run_jobs`. `nulls`: simulated markets by (indicator, score) (`backtest.simulated_run`)."""
    tests = sorted((i, s) for i, spec in specs.items() for s in spec.feeds)
    seeds = np.random.SeedSequence(seed).generate_state(len(tests), dtype=np.uint32)
    jobs: list[Job] = list(extra)
    cards: list[sc.Card] = []
    for (ind, score), sd in zip(tests, seeds, strict=True):
        p = prepared[ind]
        spec = specs[ind]
        control = "negative" if spec.tier == "N" else ""
        card = sc.Card(ind, score, spec.tier, spec.primary_target.score == score, spec.timing,
                       spec.lookahead_risk, control=control)  # fmt: skip
        if isinstance(p, Prepared):
            own = _own_settings(settings, spec.tier, ind, surrogates_by_tier)
            pooled = p.pool if score == "correction_risk" else None
            sim = (nulls or {}).get((ind, score))
            jobs.append(Job(card, p.samples[score], pooled, common.windows, own, int(sd), sim))
        else:
            card.status = p
            cards.append(card)
    cards.extend(run_jobs(jobs, workers, checkpoint))
    return sorted(cards, key=lambda c: (c.control, c.indicator, c.score))


@dataclass(frozen=True)
class HoldoutJob:
    """One holdout test: its card, sample, LOEO windows, Monte Carlo settings and seed."""

    card: sc.HoldoutCard
    sample: sc.UsSample
    windows: tuple[sc.Window, ...]
    settings: sc.Settings
    seed: int
    sim: SimulatedNull | None = None  # for indicators made from the label's own prices


def training_hurdles(path: Path) -> dict[tuple[str, str], bool]:
    """Return {(indicator, score): passed its tier hurdle} for every tested training card in
    the scorecards CSV (`reports/scorecards_v2.csv`)."""
    frame = pd.read_csv(path)
    tested = frame[frame["status"] == "tested"]
    return {
        (str(i), str(s)): bool(h)
        for i, s, h in zip(tested["indicator"], tested["score"], tested["hurdle"], strict=True)
    }


def holdout_jobs(
    prepared: Mapping[str, Prepared | str],
    specs: Mapping[str, IndicatorSpec],
    common: Common,
    settings: sc.Settings,
    seed: int,
    surrogates_by_tier: Mapping[str, int],
    controls: Sequence[Job],
    hurdles: Mapping[tuple[str, str], bool],
    nulls: Mapping[tuple[str, str], SimulatedNull] | None = None,
    no_paths: Mapping[tuple[str, str], str] | None = None,
) -> tuple[list[HoldoutJob], list[sc.HoldoutCard]]:
    """Return the holdout jobs (indicators x scores fed, seeded as in `run_all`, then the
    controls with their own seeds) and the cards that cannot be run (with why). A test is
    measured in full when it passed its tier hurdle in training (`hurdles`). `nulls`: simulated
    markets by (indicator, score); `no_paths`: why a test that needs them has none."""
    tests = sorted((i, s) for i, spec in specs.items() for s in spec.feeds)
    seeds = np.random.SeedSequence(seed).generate_state(len(tests), dtype=np.uint32)
    jobs: list[HoldoutJob] = []
    idle: list[sc.HoldoutCard] = []
    for (ind, score), sd in zip(tests, seeds, strict=True):
        spec, p = specs[ind], prepared[ind]
        passed = hurdles.get((ind, score), False)
        card = sc.HoldoutCard(ind, score, spec.tier, spec.timing, spec.lookahead_risk, passed,
                              passed, control="negative" if spec.tier == "N" else "")  # fmt: skip
        if not isinstance(p, Prepared):
            card.status = p
            idle.append(card)
            continue
        own = _own_settings(settings, spec.tier, ind, surrogates_by_tier)
        card.no_paths = (no_paths or {}).get((ind, score), "")
        sim = (nulls or {}).get((ind, score))
        jobs.append(HoldoutJob(card, p.samples[score], common.windows, own, int(sd), sim))
    for j in controls:
        c = j.card
        passed = hurdles.get((c.indicator, c.score), False)
        card = sc.HoldoutCard(c.indicator, c.score, c.tier, c.timing, c.lookahead_risk, passed,
                              passed, control=c.control)  # fmt: skip
        jobs.append(HoldoutJob(card, j.sample, common.windows, j.settings, j.seed))
    return jobs, idle


def run_holdout_job(job: HoldoutJob, first_test_year: int) -> sc.HoldoutCard:
    """Run one holdout test; a `DataError` (the sample cannot support it) becomes its status."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(job.seed)
    card = replace(job.card)
    try:
        return sc.holdout_card(card, job.sample, job.windows, job.settings, rng, first_test_year,
                               job.sim)  # fmt: skip
    except DataError as exc:
        fresh = replace(job.card)  # nothing half-measured is kept
        fresh.status = f"could not be scored: {exc}"
        return fresh
