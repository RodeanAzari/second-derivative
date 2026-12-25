"""Simulated markets on a holdout window (repair 2, spec/decisions.md 2026-12-24), sector cards:
a path from the first scored year reads as the pipeline would read that market, the runner scores
the holdout cells, and the larger p enters the holdout card everywhere. All data are made up."""

from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import sector_scorecards as ss
from second_derivative.backtest import simulated as sm
from second_derivative.backtest import simulated_sector_run as sr
from second_derivative.backtest import simulated_sectors as sx
from second_derivative.backtest.sector_features import sector_feature
from second_derivative.backtest.window import Window
from second_derivative.errors import DataError
from second_derivative.sectors import inputs as si
from second_derivative.validation import panel as pn
from second_derivative.validation import scorecard as sc
from second_derivative.validation.simulated_null import DISCOVERY, SimulatedNull
from test_simulated_sectors import (
    CFGS,
    ENERGY,
    FAST,
    HEALTH,
    MINERS,
    MKT,
    RF,
    SKILL,
    T_S,
    TESTED,
    _spec,
    _write,
    made_up,  # noqa: F401  # fixture
    store,  # noqa: F401  # fixture
)

START = pd.Timestamp("1953-01-01")
HOLD = Window(
    name="made-up holdout", fit_start=date(1950, 1, 1), first_test_year=1953,
    grid_end=date(1956, 12, 28), label_as_of=date(1956, 12, 28), samples={}, frozen_fit=True,
)  # fmt: skip
END = pd.Timestamp(HOLD.grid_end)
GRID = ss.grid(HOLD.grid_end)
DATES = pd.DatetimeIndex(GRID)
EVERY = np.arange(len(GRID))
AFTER = np.asarray(DATES >= START)
READ = (
    ("sg__sector_drawdown_52_week_high", ENERGY),
    ("sg__relative_strength_12m", HEALTH),
    ("sg__relative_valuation_vs_market", ENERGY),
    ("sg__dividend_yield_vs_market", ENERGY),
    ("sg__net_issuance_12m", HEALTH),
    ("sg__explosive_price_test_sector_price", ENERGY),
    ("precious_miners__miners_gold_ratio", MINERS),
)


@pytest.fixture(scope="module", autouse=True)
def _made_up_years() -> Iterator[None]:
    """The frozen fit starts in the made-up market's first year. The training samples keep their
    real years, so a holdout study that used them would find no event."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sm, "OPEN_FROM", pd.Timestamp("1950-01-01"))
        m.setattr(sc, "FIT_FROM", 1948)
        yield


@pytest.fixture(scope="module")
def data(store: duckdb.DuckDBPyConnection) -> sx.SectorMarket:  # noqa: F811
    return sx.load_sector_market(store, sm.load_market(store, HOLD, ss.LABEL_DATE), HOLD)


@pytest.fixture(scope="module")
def drawn(data: sx.SectorMarket) -> sx.SectorPath:
    return sx.draw_sectors(data, sm.draw_path(data.market, np.random.default_rng(8)))


@pytest.fixture(scope="module")
def its_store(
    drawn: sx.SectorPath, tmp_path_factory: pytest.TempPathFactory
) -> duckdb.DuckDBPyConnection:
    """A store holding the path's market, with the real publication delays."""
    p = drawn
    s: dict[str, pd.Series] = {k: p.factors[k] for k in (MKT, RF)} | {"worldbank:gold": p.gold}
    for name, frame in ((si.DAILY, p.daily), (si.FIRMS, p.firms), (si.SIZE, p.size),
                        (si.BE_ME, p.be_me), (si.VW_MONTHLY, p.with_div),
                        (si.EX_DIV_MONTHLY, p.without_div)):  # fmt: skip
        s |= {f"{name}:{c}": frame[c] for c in frame}
    return _write(tmp_path_factory.mktemp("path") / "s.duckdb", s)


# --- A path -------------------------------------------------------------------------------------


def test_a_path_is_the_real_market_until_the_first_scored_year(
    data: sx.SectorMarket, drawn: sx.SectorPath
) -> None:
    for name in ("size", "be_me", "with_div", "without_div", "gold"):
        got, want = getattr(drawn, name), getattr(data, name)
        old = got.index < START
        assert old.sum() >= 5, name
        np.testing.assert_allclose(got[old], want[want.index < START], rtol=1e-9, err_msg=name)
        new = got[~old]
        assert not np.allclose(new, want.reindex(new.index), equal_nan=True), name
        assert got.index[-1] <= END
    days = drawn.daily.index
    old = days < START
    np.testing.assert_allclose(drawn.daily[old], data.market.panel.loc[days[old]], rtol=1e-12)
    # The labels use later data than the grid end, so the days drawn reach it.
    assert days[-1] == data.market.days[data.market.first + data.market.pool - 1] == END


def test_the_real_days_give_back_the_real_files(data: sx.SectorMarket) -> None:
    real = data.market
    same = np.arange(len(real.days) - real.first) % real.pool
    path = sm.build_path(real, same, real.r_spx[same], np.random.default_rng(0))
    p = sx.draw_sectors(data, path)
    for got, want in ((p.size, data.size), (p.be_me, data.be_me), (p.with_div, data.with_div),
                      (p.without_div, data.without_div), (p.firms, data.firms)):  # fmt: skip
        pd.testing.assert_frame_equal(got, want, rtol=1e-9)
    pd.testing.assert_series_equal(p.gold, data.gold, rtol=1e-9, check_names=False)
    pd.testing.assert_frame_equal(p.daily, real.panel, rtol=1e-9, check_index_type=False)


@pytest.mark.parametrize(("name", "cfg"), READ, ids=[r[0] for r in READ])
def test_a_path_reads_as_the_pipeline_reads_that_market(
    name: str, cfg: Any, store: duckdb.DuckDBPyConnection,  # noqa: F811
    drawn: sx.SectorPath, its_store: duckdb.DuckDBPyConnection,
) -> None:  # fmt: skip
    """Before the first redrawn day, where it is the real reading, as well as after it."""
    spec = _spec(name)
    market, levels = sx.path_levels(drawn, [cfg])
    plan = sx.plan_reading(store, spec, cfg, drawn, levels[cfg.id], market, GRID, {})
    got = sx.read_path(plan, drawn, levels[cfg.id], market, EVERY)
    want = sector_feature(its_store, spec, cfg, GRID, verify_weeks=1)
    for part in (AFTER, ~AFTER):
        assert np.isfinite(got.pct[part]).sum() > 50
    np.testing.assert_allclose(got.value, want.value.to_numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(got.pct, want.pct.to_numpy(), rtol=1e-9)
    real = sector_feature(store, spec, cfg, GRID, verify_weeks=1).value.to_numpy()
    np.testing.assert_allclose(got.value[~AFTER], real[~AFTER], rtol=1e-8, atol=1e-10)
    assert not np.allclose(got.value[AFTER], real[AFTER], equal_nan=True)


# --- The runner ---------------------------------------------------------------------------------

FULL = {("sg__sector_drawdown_52_week_high", "sector_correction_risk")}
RARE = ("sg__sector_drawdown_52_week_high", "sector_bottoming")  # too few events from 1953
SCORED = TESTED - {RARE}


def _panels(con: duckdb.DuckDBPyConnection) -> tuple[dict[str, Any], dict[sr.Key, Any]]:
    """The pipeline's own panels from a store, and the indicators used."""
    specs = {i: _spec(i) for i, _ in TESTED}
    inputs = ss.load_sector_inputs(con, CFGS, T_S, DATES, HOLD.grid_end)
    feats: sr.Feats = {}
    for i, spec in specs.items():
        for c in CFGS:
            f = sector_feature(con, spec, c, GRID, verify_weeks=1)
            feats[i, c.id] = (f.value, f.pct, f.path)
    return specs, {k: ss.build_panel(specs[k[0]], k[1], feats, inputs, DATES) for k in TESTED}


@pytest.fixture(scope="module")
def real_panels(
    store: duckdb.DuckDBPyConnection,  # noqa: F811
) -> tuple[dict[str, Any], dict[sr.Key, Any]]:
    return _panels(store)


@pytest.fixture(scope="module")
def study(
    store: duckdb.DuckDBPyConnection,  # noqa: F811
    real_panels: tuple[dict[str, Any], dict[sr.Key, Any]],
) -> sr.SectorStudy:
    specs, panels = real_panels
    tiers = {s.tier: 6000 for s in specs.values()}
    return sr.build_study(store, panels, specs, CFGS, T_S, tiers, FAST, 7, HOLD, FULL)


def test_full_tests_get_their_tiers_paths_and_the_others_a_thousand(
    study: sr.SectorStudy, real_panels: tuple[dict[str, Any], dict[sr.Key, Any]]
) -> None:
    assert {(t.indicator, t.score): (t.paths, t.noise) for t in study.tests} == {
        k: ((6000, True) if k in FULL else (1000, False)) for k in SCORED
    }
    rare = real_panels[1][RARE]  # the holdout years alone decide
    assert pn.spells(rare, AFTER) < sc.MIN_EVENTS <= pn.spells(rare, AFTER | True)
    assert study.main == (1953, 1956)
    assert study.first_test_year == 1953
    assert study.samples[0] == DISCOVERY
    assert all(n.startswith("loeo:") for n in study.samples[1:])  # no replication sample
    for ws in study.windows.values():
        assert all(w.end >= START for w in ws)
    assert any(study.windows.values())


def test_a_paths_panels_are_the_pipelines(
    study: sr.SectorStudy, drawn: sx.SectorPath, its_store: duckdb.DuckDBPyConnection
) -> None:
    _, want = _panels(its_store)
    got = sr.path_panels(study, drawn, study.tests, EVERY)
    assert set(got) == SCORED
    for k, g in got.items():
        w = want[k]
        assert g.codes == w.codes
        np.testing.assert_allclose(g.x, w.x, rtol=1e-9)
        for name in ("y", "calm", "flag"):
            np.testing.assert_array_equal(getattr(g, name), getattr(w, name))
        assert len(np.unique(g.y[AFTER & ~np.isnan(g.y).any(axis=1)])) == 2


def test_the_runner_scores_the_holdout_cells_as_the_card_would(study: sr.SectorStudy) -> None:
    """Each AUC against `pooled_m3` on the path's own holdout cells, leave-one-out included."""
    chunk = sr.run_chunk(study, ("aucs", 0, 3))
    names = study.samples
    one = replace(FAST, surrogates=1)
    rng = np.random.default_rng(0)
    compared = 0
    for i in range(3):
        panels = sr.path_panels(study, sr._draw(study, i), study.tests, EVERY)
        for k, t in enumerate(study.tests):
            p = panels[t.indicator, t.score]
            cells = pn._holdout_cells(p, 1953)
            masks = {DISCOVERY: cells}
            for j, code in enumerate(p.codes):
                for w in study.windows[code]:
                    m = cells.copy()
                    m[(p.dates >= w.start) & (p.dates <= w.end), j] = False
                    masks[pn.window_name(code, w)] = m
            for name, m in masks.items():
                got = chunk.aucs[i, k, names.index(name)]
                if np.isnan(got):
                    continue
                compared += 1
                assert got == pytest.approx(pn.pooled_m3(p, m, one, rng)[0], rel=1e-12), name
    assert compared > 12


def test_a_noise_path_is_scored_as_the_holdout_card_scores(study: sr.SectorStudy) -> None:
    """Frozen fit, holdout cells and years; only the full tests keep noise paths."""
    chunk = sr.run_chunk(study, ("noise", 1, 2))
    assert set(chunk.draws) == FULL
    ((key, (d,)),) = chunk.draws.items()
    k = [(t.indicator, t.score) for t in study.tests].index(key)
    p = sr.path_panels(study, sr._draw(study, 1), (study.tests[k],), EVERY)[key]
    rng = np.random.default_rng([study.seed, sr.NOISE_STREAM, 1, k])
    assert d.path == 1
    assert d.skill == pn.skill(p, FAST.boot_reps, rng, 1953)
    few = replace(FAST, surrogates=FAST.noise_rep_surrogates)
    assert d.replication == {DISCOVERY: pn.pooled_m3(p, pn._holdout_cells(p, 1953), few, rng)}
    last = int(p.dates[pn._holdout_cells(p, 1953).any(axis=1)].year.max())
    assert d.stability == sc._stability(pn._stability_aucs(p, (1953, last)))


def test_a_noise_path_with_two_holdout_events_is_left_out() -> None:
    p = _signal(1)
    assert sr.score_holdout_draw(p, 0, FAST_CARD, np.random.default_rng(0), FIRST) is not None
    y = p.y.copy()
    y[p.dates.year >= FIRST] = 0.0

    def scored(starts: tuple[str, ...]) -> bool:
        for start in map(pd.Timestamp, starts):
            y[(p.dates >= start) & (p.dates < start + pd.DateOffset(months=6))] = 1.0
        q = replace(p, y=y)
        rng = np.random.default_rng(0)
        return sr.score_holdout_draw(q, 0, FAST_CARD, rng, FIRST) is not None

    assert not scored(("2003-01-01", "2010-01-01"))
    assert scored(("2003-01-01", "2010-01-01", "2016-01-01"))


def test_a_study_without_full_tests_runs_no_noise_path(
    study: sr.SectorStudy, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, int, int]] = []

    def fake(s: sr.SectorStudy, jobs: list[tuple[str, int, int]], *_: object) -> list[Any]:
        asked.extend(jobs)
        shape = (len(s.tests), len(s.samples))
        return [sr.SectorChunk(np.full((b - a, *shape), 0.5), {}) for _, a, b in jobs]

    monkeypatch.setattr(sr, "map_jobs", fake)
    plain = tuple(replace(t, paths=100, noise=False) for t in study.tests)
    out = sr.run_study(replace(study, tests=plain), 1)
    assert {kind for kind, _, _ in asked} == {"aucs"}
    assert set(out) == SCORED
    asked.clear()
    sr.run_study(replace(study, tests=(replace(plain[0], noise=True), *plain[1:])), 1)
    assert [j for j in asked if j[0] == "noise"] == [("noise", 0, 1), ("noise", 1, 2)]


# --- The card -----------------------------------------------------------------------------------

FIRST = 2000
FAST_CARD = sc.Settings(surrogates=199, boot_reps=30, noise_reps=2, noise_rep_surrogates=9,
                        alarm_reps=99, iaaft_iter=10)  # fmt: skip
# Fair p values, no path near the signal, or most of them above it.
_FAIR = np.random.default_rng(0).permutation(np.linspace(0.0, 1.0, 400))
EASY, HARD = 0.3 + 0.3 * _FAIR, 0.99 + 0.01 * _FAIR


def _signal(m: int = 2) -> pn.Panel:
    """Sectors whose feature follows their own outcome, over the real grid years."""
    dates = pd.date_range("1960-01-01", "2026-06-26", freq="W-FRI")
    rng = np.random.default_rng(0)
    n = len(dates)
    x, y = np.empty((n, m)), np.empty((n, m))
    for j in range(m):
        state = np.zeros(n)
        e = 0.31 * rng.normal(size=n)
        for t in range(1, n):
            state[t] = 0.95 * state[t - 1] + e[t]
        y[:, j] = state > 0.5
        x[:, j] = 100 * pd.Series(state + 0.3 * rng.normal(size=n)).rank(pct=True)
    w = (sc.Window("1980-01", pd.Timestamp("1978-01-01"), pd.Timestamp("1981-12-31")),
         sc.Window("2008-01", pd.Timestamp("2006-01-01"), pd.Timestamp("2010-12-31")))  # fmt: skip
    return pn.Panel(tuple(f"s{j}" for j in range(m)), dates, x, y, np.ones((n, m), bool),
                    (x >= 80).astype(float), 12, (w,) * m)  # fmt: skip


def _null(**other: np.ndarray) -> pn.PanelNull:
    names = {"main": DISCOVERY, "s0": "loeo:s0 2008-01", "s1": "loeo:s1 2008-01"}
    draws = tuple(pn.ScoredDraw(i, SKILL, 0.5, {DISCOVERY: (0.6, 0.01)}) for i in range(3))
    return pn.PanelNull(SimulatedNull({v: other.get(k, EASY) for k, v in names.items()}), draws)


def _blank(full: bool = True) -> sc.HoldoutCard:
    return sc.HoldoutCard("x", "sector_correction_risk", "A", "leading", False, full, full)


@pytest.fixture
def _fit_from_1970(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc, "FIT_FROM", 1970)


def _run(sim: pn.PanelNull | None, full: bool = True) -> sc.HoldoutCard:
    return pn.holdout_panel_card(_blank(full), _signal(), FAST_CARD, np.random.default_rng(1),
                                 FIRST, sim)  # fmt: skip


@pytest.mark.usefixtures("_fit_from_1970")
def test_a_holdout_card_takes_the_larger_p_everywhere() -> None:
    plain, passed = _run(None), _run(_null(main=np.r_[EASY, np.nan]))
    assert plain.p == plain.p_surrogate < 0.01
    assert np.isnan(plain.p_sim)
    assert passed.p_sim == pytest.approx(1 / 401)
    assert (passed.sim_paths, passed.sim_left_out) == (400, 1)
    assert passed.p == max(passed.p_sim, passed.p_surrogate)
    assert passed.replication == 1.0
    assert passed.loeo_run
    assert not passed.rests_on_one_episode
    assert passed.noise_line == pn.simulated_holdout_noise_line(_null())
    failed = _run(_null(main=HARD))
    assert failed.p_surrogate == plain.p_surrogate
    assert failed.p == failed.p_sim > 0.5
    assert failed.replication == 0.0
    assert not failed.loeo_run
    alone = _run(_null(s1=HARD))
    assert alone.rests_on_one_episode
    assert alone.loeo_worst == "s1 2008-01"
    unfair = _run(_null(main=np.sort(EASY)))
    row = sc.finish_holdout([unfair]).iloc[0]
    assert (row["grade"], row["gates"]) == ("U", "simulated p off on held-back paths (100.0%)")


@pytest.mark.usefixtures("_fit_from_1970")
def test_a_descriptive_card_shows_its_simulated_p_only() -> None:
    card = _run(_null(main=HARD), full=False)
    assert card.p == card.p_sim > 0.5
    assert np.isnan(card.noise_line)
    assert card.sim_fault == ""


def test_the_noise_line_ranks_each_path_among_the_others() -> None:
    def line(first: float, surrogate_p: float = 0.01) -> float:
        aucs = np.r_[first, np.full(40, 0.5)]
        draw = pn.ScoredDraw(0, SKILL, 0.5, {DISCOVERY: (0.7, surrogate_p)})
        null = SimulatedNull({DISCOVERY: aucs})
        return pn.simulated_holdout_noise_line(pn.PanelNull(null, (draw,)))

    top = line(0.9)  # beats every other path, so it replicates
    assert top == pytest.approx(sc.raw_score(SKILL, 0.5, 1.0))
    assert line(0.4) == line(0.9, 0.2) == sc.raw_score(SKILL, 0.5, 0.0) < top
    with pytest.raises(DataError, match="no noise draw"):  # no rank: left out
        line(np.nan)


def test_each_holdout_job_keeps_its_own_simulated_markets() -> None:
    p, null = _signal(1), _null()
    a, b = (sc.Card(i, "sector_bottoming", "A", True, "leading", False) for i in ("a", "b"))
    jobs = [ss.PanelJob(a, p, FAST, 11, null), ss.PanelJob(b, p, FAST, 12)]
    out, _ = ss.holdout_jobs([], jobs, {("a", "sector_bottoming"): True})
    assert [(j.card.indicator, j.sim) for j in out] == [("a", null), ("b", None)]
    hard = replace(out[0], panel=_signal(), settings=FAST_CARD, sim=_null(main=HARD))
    card = ss.run_holdout_job(hard, FIRST)
    assert card.p == card.p_sim > 0.5
