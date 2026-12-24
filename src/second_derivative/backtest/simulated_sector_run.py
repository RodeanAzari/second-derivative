"""Run the sector scorecard tests on simulated markets (repair 2, spec/decisions.md 2026-12-24):
per test, its AUC on each path and sample, and the first paths scored in full for the noise line.

Path i is drawn from its own seed, so results do not depend on the number of workers.
"""

import hashlib
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from second_derivative.backtest import sector_scorecards as ss
from second_derivative.backtest import simulated as sm
from second_derivative.backtest import simulated_sectors as sx
from second_derivative.backtest.simulated import Floats, Ints
from second_derivative.backtest.simulated_run import CHUNK, map_jobs
from second_derivative.backtest.window import TRAINING, Window
from second_derivative.errors import DataError
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.sectors.registry import SectorConfig
from second_derivative.validation import panel as pn
from second_derivative.validation import scorecard as sc
from second_derivative.validation.metrics import auc
from second_derivative.validation.pooled_study import _spells
from second_derivative.validation.simulated_null import DISCOVERY, SimulatedNull

STREAM = 11  # seed word of the sector paths (the market cards' paths use 0 and 1)
NOISE_STREAM = 12
Key = tuple[str, str]  # (indicator, score) or (indicator, sector)
Feats = dict[Key, tuple[pd.Series, pd.Series, str] | str]


@dataclass(frozen=True)
class SectorTest:
    """One indicator x sector score to simulate, over the sectors of its real panel."""

    indicator: str
    score: str
    sectors: tuple[str, ...]
    paths: int


@dataclass(frozen=True)
class SectorStudy:
    """Everything a worker needs. `windows`: each sector's own real episode windows that touch
    discovery. `left_out`: names of the leave-one-out samples, in the order of the AUC arrays."""

    data: sx.SectorMarket
    sectors: tuple[SectorConfig, ...]
    thresholds: Mapping[str, float]
    readings: Mapping[Key, sx.Reading]
    tests: tuple[SectorTest, ...]
    dates: pd.DatetimeIndex
    windows: Mapping[str, tuple[sc.Window, ...]]
    settings: sc.Settings
    seed: int
    end: date

    @property
    def samples(self) -> tuple[str, ...]:
        loeo = [pn.window_name(s, w) for s, ws in self.windows.items() for w in ws]
        return (DISCOVERY, *pn.REDRAWN, *loeo)


@dataclass(frozen=True)
class SectorChunk:
    """`aucs`: (paths, tests, samples), NaN = left out or not run; `draws`: per test."""

    aucs: Floats
    draws: Mapping[Key, tuple[pn.ScoredDraw, ...]]


def discovery_windows(
    windows: Sequence[sc.Window], dates: pd.DatetimeIndex
) -> tuple[sc.Window, ...]:
    """Return the windows with a grid week in discovery."""
    disc = dates[pn._years(dates, *pn.DISCOVERY)]
    return tuple(w for w in windows if ((disc >= w.start) & (disc <= w.end)).any())


def build_study(
    con: duckdb.DuckDBPyConnection,
    panels: Mapping[Key, pn.Panel | str],
    specs: Mapping[str, IndicatorSpec],
    sectors: Sequence[SectorConfig],
    thresholds: Mapping[str, float],
    paths_by_tier: Mapping[str, int],
    settings: sc.Settings,
    seed: int,
    window: Window = TRAINING,
) -> SectorStudy:
    """Return the study of every panel whose indicator is built from the industry files and has
    enough real events to be tested."""
    tests: list[SectorTest] = []
    dates = pd.DatetimeIndex(ss.grid(window.grid_end))
    windows: dict[str, tuple[sc.Window, ...]] = {}
    for (ind, score), p in sorted(panels.items()):
        if isinstance(p, str) or not sx.reads_sector_prices(specs[ind]):
            continue
        if pn.spells(p, pn._years(p.dates, *pn.DISCOVERY)) < sc.MIN_EVENTS:
            continue
        tests.append(SectorTest(ind, score, p.codes, paths_by_tier[specs[ind].tier]))
        for code, ws in zip(p.codes, p.windows, strict=True):
            windows[code] = discovery_windows(ws, dates)
    data = sx.load_sector_market(con, sm.load_market(con, window), window)
    used = {(t.indicator, s) for t in tests for s in t.sectors}
    chosen = tuple(c for c in sectors if any(s == c.id for _, s in used))
    # Any path gives the dates every path has.
    path = sm.draw_path(data.market, np.random.default_rng([seed, STREAM, 0]))
    p0 = sx.draw_sectors(data, path)
    market, levels = sx.path_levels(p0, chosen)
    by_id = {c.id: c for c in chosen}
    grid = ss.grid(window.grid_end)
    seen: dict[object, Any] = {}
    readings = {
        (i, s): sx.plan_reading(con, specs[i], by_id[s], p0, levels[s], market, grid, seen)
        for i, s in sorted(used)
    }
    return SectorStudy(data, chosen, {c.id: thresholds[c.id] for c in chosen}, readings,
                       tuple(tests), dates, dict(sorted(windows.items())), settings, seed,
                       window.grid_end)  # fmt: skip


def path_panels(
    study: SectorStudy, p: sx.SectorPath, tests: Sequence[SectorTest], weeks: Ints
) -> dict[Key, pn.Panel]:
    """Return each test's panel on the path at the grid weeks `weeks`, built as the real one."""
    dates = study.dates[weeks]
    market, levels = sx.path_levels(p, study.sectors)
    inputs = {
        c.id: ss.sector_inputs(levels[c.id], market, study.thresholds[c.id], dates, study.end)
        for c in study.sectors
    }
    feats: Feats = {}
    for i, s in sorted({(t.indicator, s) for t in tests for s in t.sectors}):
        f = sx.read_path(study.readings[i, s], p, levels[s], market, weeks)
        feats[i, s] = (pd.Series(f.value, index=dates), pd.Series(f.pct, index=dates), "path")
    out: dict[Key, pn.Panel] = {}
    for t in tests:
        spec = study.readings[t.indicator, t.sectors[0]].spec
        panel = ss.build_panel(spec, t.score, feats, {s: inputs[s] for s in t.sectors}, dates)
        if isinstance(panel, str):
            raise DataError(f"{t.indicator} x {t.score}: {panel}")
        out[t.indicator, t.score] = panel
    return out


def _cell(p: pn.Panel, j: int, rows: np.ndarray) -> tuple[float, int]:
    """Return sector j's (AUC, events) on `rows`; events 0 = not both classes."""
    y = p.y[rows, j]
    if not sc._both(y):
        return 0.0, 0
    return auc(y, p.x[rows, j]), _spells(y)


def _mean(cells: Sequence[tuple[float, int]]) -> float:
    weight = sum(n for _, n in cells)
    return sum(a * n for a, n in cells) / weight if weight else float("nan")


def panel_aucs(p: pn.Panel, study: SectorStudy) -> Floats:
    """Return the event-weighted AUC of a month-end panel on every sample (`pooled_auc`), NaN
    where it cannot be scored; all of discovery is left out with fewer than 3 events there."""
    names = study.samples
    out = dict.fromkeys(names, float("nan"))
    has, m = pn._has(p), range(len(p.codes))
    for name, years in pn.REDRAWN.items():
        rows = pn._years(p.dates, *years)
        out[name] = _mean([_cell(p, j, rows & has[:, j]) for j in m])
    disc = pn._years(p.dates, *pn.DISCOVERY)
    cells = [_cell(p, j, disc & has[:, j]) for j in m]
    if pn.spells(p, disc) >= sc.MIN_EVENTS:
        out[DISCOVERY] = _mean(cells)
        for j, code in enumerate(p.codes):
            for w in study.windows[code]:
                keep = ~np.asarray((p.dates >= w.start) & (p.dates <= w.end))
                own = [*cells[:j], _cell(p, j, disc & has[:, j] & keep), *cells[j + 1 :]]
                out[pn.window_name(code, w)] = _mean(own)
    return np.array([out[n] for n in names])


def score_draw(
    p: pn.Panel, path: int, settings: sc.Settings, rng: np.random.Generator
) -> pn.ScoredDraw | None:
    """Return a path's panel scored as `panel.noise_line` scores a surrogate, None if it cannot
    be."""
    try:
        skill = pn.skill(p, settings.boot_reps, rng)
    except DataError:
        return None
    rep = pn.replication(p, replace(settings, surrogates=settings.noise_rep_surrogates), rng)
    return pn.ScoredDraw(path, skill, sc._stability(pn._stability_aucs(p)), rep)


def _draw(study: SectorStudy, i: int) -> sx.SectorPath:
    rng = np.random.default_rng([study.seed, STREAM, i])
    return sx.draw_sectors(study.data, sm.draw_path(study.data.market, rng))


def run_chunk(study: SectorStudy, job: tuple[str, int, int]) -> SectorChunk:
    """Run one job: ("aucs", start, stop) = the AUCs of those paths; ("noise", start, stop) =
    those paths scored in full."""
    kind, start, stop = job
    aucs = np.full((stop - start, len(study.tests), len(study.samples)), np.nan)
    draws: dict[Key, list[pn.ScoredDraw]] = {}
    every = np.arange(len(study.dates))
    weeks = every if kind == "noise" else np.flatnonzero(pn.month_ends(study.dates))
    for i in range(start, stop):
        active = [(k, t) for k, t in enumerate(study.tests) if i < t.paths]
        panels = path_panels(study, _draw(study, i), [t for _, t in active], weeks)
        for k, t in active:
            key = (t.indicator, t.score)
            if kind == "aucs":
                aucs[i - start, k] = panel_aucs(panels[key], study)
                continue
            rng = np.random.default_rng([study.seed, NOISE_STREAM, i, k])
            if (d := score_draw(panels[key], i, study.settings, rng)) is not None:
                draws.setdefault(key, []).append(d)
    return SectorChunk(aucs, {k: tuple(v) for k, v in draws.items()})


def study_key(study: SectorStudy) -> str:
    """Return a hash of the study's inputs, equal in every process."""
    readings = [
        (k, r.spec.model_dump_json(), r.sector.model_dump_json(), r.how, r.periods, r.at, r.gold_at)
        for k, r in study.readings.items()
    ]
    rest = (study.data, study.tests, study.dates, dict(study.windows), study.settings, study.seed,
            study.end, dict(study.thresholds))  # fmt: skip
    return hashlib.sha256(pickle.dumps((readings, rest), protocol=5)).hexdigest()


def run_study(
    study: SectorStudy, workers: int, checkpoint: Path | None = None
) -> dict[Key, pn.PanelNull]:
    """Return each test on simulated markets. With `checkpoint` (a folder for one code version)
    finished jobs are saved and reused if the study's inputs are the same."""
    if not study.tests:
        return {}
    n = max(t.paths for t in study.tests)
    jobs = [("noise", i, i + 1) for i in range(study.settings.noise_reps)]
    jobs += [("aucs", a, min(a + CHUNK, n)) for a in range(0, n, CHUNK)]
    folder = None if checkpoint is None else checkpoint / study_key(study)[:16]
    done = map_jobs(study, jobs, run_chunk, workers, folder)
    aucs = np.concatenate([c.aucs for c, j in zip(done, jobs, strict=True) if j[0] == "aucs"])
    out: dict[Key, pn.PanelNull] = {}
    for k, t in enumerate(study.tests):
        key = (t.indicator, t.score)
        own = {pn.window_name(s, w) for s in t.sectors for w in study.windows[s]}
        own |= {DISCOVERY, *pn.REDRAWN}
        mine = {name: aucs[: t.paths, k, j] for j, name in enumerate(study.samples) if name in own}
        draws = tuple(d for c in done for d in c.draws.get(key, ()))
        out[key] = pn.PanelNull(SimulatedNull(mine), draws)
    return out
