"""Run every price-based scorecard test on simulated markets (repair 2, spec/decisions.md
2026-12-23; on a holdout window, 2026-12-24) and return, per test, its AUC on each path and sample.

Path i is drawn from its own seed, so results do not depend on the number of workers, and tests
with fewer paths use the first ones of those with more.
"""

import hashlib
import pickle
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TypeVar, cast

import duckdb
import numpy as np
import pandas as pd
import structlog
from numpy.typing import NDArray

from second_derivative.backtest import scorecards as scs
from second_derivative.backtest import simulated as sm
from second_derivative.backtest.window import TRAINING, Window
from second_derivative.errors import DataError
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.validation.metrics import auc
from second_derivative.validation.pooled_study import event_count
from second_derivative.validation.scorecard import DISCOVERY_YEARS, MIN_EVENTS
from second_derivative.validation.simulated_null import (
    DISCOVERY,
    LOEO,
    NoiseDraw,
    SimulatedNull,
)

log = structlog.get_logger()

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]

GARCH_PATHS = 2000
DESCRIPTIVE_PATHS = 1000  # holdout tests that can earn no grade
CHUNK = 50
_KIND_SEED: dict[sm.Kind, int] = {"bootstrap": 0, "garch": 1}


@dataclass(frozen=True)
class SimTest:
    """One indicator x score to simulate."""

    indicator: str
    score: str
    sign: int
    paths: int
    garch: bool  # reads no industry data, so GARCH paths cover it
    noise: bool = True  # keeps its first paths for the noise line


@dataclass(frozen=True)
class Study:
    """Everything a worker needs. `samples`: name -> weeks of that sample. `skipped`: holdout
    indicators made from stock or option prices that have no paths, and why."""

    real: sm.RealMarket
    plans: Mapping[str, sm.FeaturePlan]
    tests: tuple[SimTest, ...]
    weeks: pd.DatetimeIndex
    samples: Mapping[str, Bools]
    noise_paths: int
    seed: int
    skipped: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """AUCs of paths start..stop: shape (paths, tests, samples), NaN = left out or not run."""

    aucs: Floats
    noise: dict[tuple[str, str], list[NoiseDraw]]


def study_samples(common: scs.Common, window: Window = TRAINING) -> dict[str, Bools]:
    """Return the weeks of discovery and discovery without each leave-one-out window that
    touches it: the samples `scorecard.run_card` tests. On a holdout window its scored weeks
    stand in for discovery, as in `scorecard.holdout_card`."""
    d = pd.DatetimeIndex(common.grid)
    if window.frozen_fit:
        disc = np.asarray(d.year >= window.first_test_year)
    else:
        first, last = DISCOVERY_YEARS
        disc = np.asarray((d.year >= first) & (d.year <= last))
    out = {DISCOVERY: disc}
    for w in common.windows:
        inside = np.asarray((d >= w.start) & (d <= w.end))
        if (inside & disc).any():
            out[LOEO + w.name] = disc & ~inside
    return out


def build_study(
    con: duckdb.DuckDBPyConnection,
    prepared: Mapping[str, scs.Prepared | str],
    common: scs.Common,
    paths_by_tier: Mapping[str, int],
    noise_paths: int,
    seed: int,
    window: Window = TRAINING,
    full: Collection[tuple[str, str]] | None = None,
) -> Study:
    """Return the study of every prepared indicator that reads a market price, for the scores
    labelled by prices and with enough real events to be tested. Negative controls (tier N) and
    indicators without paths (`simulated.no_paths`) keep the surrogate test alone. `full`
    (holdout only): the tests with a full card; the others get `DESCRIPTIVE_PATHS` and no noise
    line, and an indicator that cannot be simulated is named in `skipped` instead of stopping
    the run, which has been opened by then."""
    plans: dict[str, sm.FeaturePlan] = {}
    tests: list[SimTest] = []
    skipped: dict[str, str] = {}
    samples = study_samples(common, window)
    for ind, p in sorted(prepared.items()):
        if not isinstance(p, scs.Prepared) or p.spec.tier == "N":
            continue
        if (why := sm.no_paths(p.spec)) is not None:
            if full is not None:
                skipped[ind] = why
            continue
        if not sm.needs_simulation(p.spec):
            continue
        if p.value is None:
            raise DataError(f"{ind}: prepared without its weekly value")
        scores = [
            (s, int(sign))
            for s, sign in p.spec.feeds.items()
            if s in sm.PRICE_SCORES
            and (u := p.samples[s])
            and event_count(u.y, samples[DISCOVERY] & ~np.isnan(u.x) & ~np.isnan(u.y)) >= MIN_EVENTS
        ]
        if not scores:
            continue
        try:
            plans[ind] = sm.plan_feature(con, p.spec, p.value, window)
        except DataError as exc:
            if full is None:
                raise
            skipped[ind] = str(exc)
            continue
        spx_only = not any(sm.reads_industries(k) for k in plans[ind].keys)
        for s, sign in scores:
            whole = full is None or (ind, s) in full
            n = paths_by_tier[p.spec.tier]
            n = n if whole else min(n, DESCRIPTIVE_PATHS)
            tests.append(SimTest(ind, s, sign, n, spx_only, whole))
    return Study(sm.load_market(con, window), plans, tuple(tests), sm.training_weeks(window),
                 samples, noise_paths, seed, skipped)  # fmt: skip


def _path_aucs(x: Floats, y: Floats, samples: Mapping[str, Bools]) -> Floats:
    """Return the AUC on each sample, NaN where it cannot be scored."""
    has = ~np.isnan(x) & ~np.isnan(y)
    enough = event_count(y, samples[DISCOVERY] & has) >= MIN_EVENTS
    out = np.full(len(samples), np.nan)
    for j, (name, rows) in enumerate(samples.items()):
        if not enough and (name == DISCOVERY or name.startswith(LOEO)):
            continue
        yy = y[rows & has]
        if len(yy) and np.any(yy != yy[0]):
            out[j] = auc(yy, x[rows & has])
    return out


def run_paths(study: Study, kind: sm.Kind, start: int, stop: int) -> Chunk:
    """Return the AUCs of paths start..stop."""
    out = np.full((stop - start, len(study.tests), len(study.samples)), np.nan)
    noise: dict[tuple[str, str], list[NoiseDraw]] = {}
    for i in range(start, stop):
        active = [
            (t, test)
            for t, test in enumerate(study.tests)
            if (i < test.paths if kind == "bootstrap" else test.garch)
        ]
        if not active:
            continue
        rng = np.random.default_rng([study.seed, _KIND_SEED[kind], i])
        path = sm.draw_path(study.real, rng, kind)
        plans = {test.indicator: study.plans[test.indicator] for _, test in active}
        inputs = sm.path_inputs(path, list(plans.values()))
        feats = {k: sm.path_feature(path, p, inputs, study.weeks) for k, p in plans.items()}
        labels = sm.path_labels(path, study.weeks)
        near = sm.path_calm(path, study.weeks)
        for t, test in active:
            f = feats[test.indicator]
            x = f.tested if test.sign == 1 else 100.0 - f.tested
            y = labels[test.score]
            out[i - start, t] = _path_aucs(x, y, study.samples)
            if kind == "bootstrap" and i < study.noise_paths and test.noise:
                spec = plans[test.indicator].spec
                calm = near if test.score in ("correction_risk", "bear_risk") else near | True
                flag = scs.flag_from(spec, test.sign, pd.Series(f.value), pd.Series(f.pct))
                noise.setdefault((test.indicator, test.score), []).append(
                    NoiseDraw(i, x, y, calm, flag)
                )
    return Chunk(out, noise)


S = TypeVar("S")
J = TypeVar("J", bound=tuple[str | int, ...])
R = TypeVar("R")
_STUDY: object = None


def _start(blob: bytes) -> None:
    global _STUDY  # set once per worker: the study is too large to send with each job
    _STUDY = pickle.loads(blob)  # noqa: S301  # our own bytes, from the parent process


def _work(args: tuple[Callable[[S, J], R], J, str | None]) -> R:
    runner, job, folder = args
    if _STUDY is None:
        raise DataError("worker started without a study")
    file = None if folder is None else Path(folder) / ("_".join(map(str, job)) + ".pkl")
    if file is not None and file.exists():
        saved: R = pickle.loads(file.read_bytes())  # noqa: S301  # written below by this code version
        return saved
    out = runner(cast(S, _STUDY), job)
    if file is not None:
        part = file.with_suffix(".part")
        part.write_bytes(pickle.dumps(out, protocol=5))
        part.replace(file)
    return out


def map_jobs(
    study: S, jobs: Sequence[J], runner: Callable[[S, J], R], workers: int, folder: Path | None
) -> list[R]:
    """Return `runner(study, job)` for each job, in order, from worker processes that each get
    the study once. With `folder` (one per code version and study) every result is saved there
    under the job's name and read back instead of run again."""
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    where = None if folder is None else str(folder)
    blob = pickle.dumps(study, protocol=5)
    done: list[R] = []
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(blob,)) as pool:
        for k, r in enumerate(pool.map(_work, [(runner, j, where) for j in jobs])):
            done.append(r)
            if k % 20 == 0:
                log.info("simulated_paths", chunk=k + 1, of=len(jobs))
    return done


def _run_chunk(study: Study, job: tuple[sm.Kind, int, int]) -> Chunk:
    return run_paths(study, *job)


def _chunks(n: int) -> list[tuple[int, int]]:
    return [(a, min(a + CHUNK, n)) for a in range(0, n, CHUNK)]


def study_key(study: Study) -> str:
    """Return a hash of the study's inputs, equal in every process. (A pickled spec is not: it
    holds a set, whose order follows the process's string hashing.)"""
    plans = [
        (k, p.spec.model_dump_json(), p.keys, dict(p.fixed), p.lag_days, dict(p.late),
         p.real_value, p.real_full)
        for k, p in study.plans.items()
    ]  # fmt: skip
    rest = (study.tests, study.weeks, dict(study.samples), study.noise_paths, study.seed)
    return hashlib.sha256(pickle.dumps((study.real, plans, rest), protocol=5)).hexdigest()


def check_not_simulated(frame: pd.DataFrame, specs: Mapping[str, IndicatorSpec]) -> None:
    """Raise DataError if an indicator made from stock or option prices without simulated paths
    passes its hurdle (`frame`: `scorecard.finish` output): it would rest on the surrogate p
    alone. Negative controls (tier N) always do."""
    alone = {k for k, s in specs.items() if s.tier != "N" and sm.no_paths(s) is not None}
    passed = frame[frame.indicator.isin(alone) & frame.hurdle.astype(bool)]
    passed = passed[passed.score.isin(sm.PRICE_SCORES)]
    if not passed.empty:
        names = ", ".join(f"{r.indicator} x {r.score}" for _, r in passed.iterrows())
        raise DataError(f"passed on the surrogate p alone, needs simulated markets: {names}")


def run_study(
    study: Study, workers: int, checkpoint: Path | None = None, garch_paths: int = GARCH_PATHS
) -> dict[tuple[str, str], SimulatedNull]:
    """Return each test's simulated null. With `checkpoint` (a folder for one code version)
    finished chunks are saved and reused if the study's inputs are the same."""
    if not study.tests:
        return {}
    folder = None if checkpoint is None else checkpoint / study_key(study)[:16]
    n = max(t.paths for t in study.tests)
    jobs: list[tuple[sm.Kind, int, int]] = [
        *(("bootstrap", a, b) for a, b in _chunks(n)),
        *(("garch", a, b) for a, b in _chunks(garch_paths)),
    ]
    done = map_jobs(study, jobs, _run_chunk, workers, folder)
    boot = np.concatenate([c.aucs for c, j in zip(done, jobs, strict=True) if j[0] == "bootstrap"])
    garch = [c.aucs for c, j in zip(done, jobs, strict=True) if j[0] == "garch"]
    names = list(study.samples)
    out: dict[tuple[str, str], SimulatedNull] = {}
    for t, test in enumerate(study.tests):
        key = (test.indicator, test.score)
        null = SimulatedNull(
            {name: boot[: test.paths, t, j] for j, name in enumerate(names)},
            tuple(d for c in done for d in c.noise.get(key, [])),
        )
        if garch:
            null = replace(null, garch=np.concatenate(garch)[:, t, names.index(DISCOVERY)])
        out[key] = null
    return out
