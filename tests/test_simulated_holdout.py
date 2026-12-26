"""Simulated markets on a holdout window (repair 2, spec/decisions.md 2026-12-24), market cards:
the real data run to the first scored year, a path from there reads as the pipeline would read
that market, and the larger p enters the holdout card everywhere. All data are made up."""

from collections.abc import Iterator
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import features as ft
from second_derivative.backtest import holdout_run as hr
from second_derivative.backtest import scorecards as scs
from second_derivative.backtest import simulated as sm
from second_derivative.backtest import simulated_run as sr
from second_derivative.backtest.window import Window, holdout
from second_derivative.errors import DataError
from second_derivative.indicators.registry import load_indicators
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.validation import scorecard as sc
from second_derivative.validation.pooled_study import event_count
from second_derivative.validation.simulated_null import (
    DISCOVERY,
    LOEO,
    NoiseDraw,
    SimulatedNull,
)
from test_simulated_markets import (
    IND,
    NAMES,
    READ,
    _spec,
    _write,
    made_up,  # noqa: F401  # fixture
    store,  # noqa: F401  # fixture
)

START = pd.Timestamp("1953-01-01")
HOLD = Window(
    name="made-up holdout", fit_start=date(1950, 1, 1), first_test_year=1953,
    grid_end=date(1957, 1, 25), label_as_of=date(1957, 1, 25), samples={}, frozen_fit=True,
)  # fmt: skip
END = pd.Timestamp(HOLD.grid_end)
LAST_INDUSTRY = END - pd.Timedelta(days=75)  # the French files come out 75 days late


@pytest.fixture(scope="module", autouse=True)
def _opens_from_1952() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sm, "OPEN_FROM", pd.Timestamp("1952-01-01"))
        yield


@pytest.fixture(scope="module")
def real(store: duckdb.DuckDBPyConnection) -> sm.RealMarket:  # noqa: F811
    return sm.load_market(store, HOLD)


@pytest.fixture(scope="module")
def redrawn(
    real: sm.RealMarket, made_up: dict[str, pd.Series],  # noqa: F811
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[sm.MarketPath, duckdb.DuckDBPyConnection]:  # fmt: skip
    """A path, and a store holding that market with the real publication delays."""
    p = sm.draw_path(real, np.random.default_rng(4))
    panel, factors = sm.industries(p)
    s = dict(made_up)
    s |= {"yahoo:^GSPC:close": p.spx, "yahoo:^GSPC:open": p.open_, "yahoo:^GSPC:volume": p.volume}
    s["yahoo:^IXIC:close"] = p.nasdaq
    s |= {f"{IND}:{c}": panel[c] for c in panel} | {k: factors[k] for k in (sm.MKT, sm.RF)}
    s |= {k: sm._scaled(p, k, made_up[k].loc[:END]) for k in sm.SCALED}
    return p, _write(tmp_path_factory.mktemp("path") / "s.duckdb", s)


# --- Which days are real, and which can be drawn ------------------------------------------------


def test_a_path_is_the_real_market_until_the_first_scored_year(
    redrawn: tuple[sm.MarketPath, duckdb.DuckDBPyConnection],
    made_up: dict[str, pd.Series],  # noqa: F811
) -> None:
    p, _ = redrawn
    panel, factors = sm.industries(p)
    pairs = [(p.spx, "yahoo:^GSPC:close"), (p.open_, "yahoo:^GSPC:open"),
             (p.volume, "yahoo:^GSPC:volume"), (p.nasdaq, "yahoo:^IXIC:close"),
             (factors[sm.MKT], sm.MKT),
             *((panel[c].dropna(), f"{IND}:{c}") for c in NAMES)]  # fmt: skip
    for got, sid in pairs:
        want = made_up[sid]
        before = got[got.index < START]
        assert len(before) > 200, sid
        np.testing.assert_allclose(before, want[want.index < START], rtol=1e-12, err_msg=sid)
        after = got[got.index >= START]
        assert not np.allclose(after, want.reindex(after.index)), sid
    assert p.spx.index[-1] == p.nasdaq.index[-1] == END  # prices run on to the label date
    assert LAST_INDUSTRY - pd.Timedelta(days=5) < panel.index[-1] <= LAST_INDUSTRY


def test_the_first_redrawn_day_moves_from_the_last_real_close(
    redrawn: tuple[sm.MarketPath, duckdb.DuckDBPyConnection],
    made_up: dict[str, pd.Series],  # noqa: F811
) -> None:
    """Every redrawn return is that of the day drawn, the first one included."""
    p, _ = redrawn
    for got, sid in ((p.spx, "yahoo:^GSPC:close"), (p.nasdaq, "yahoo:^IXIC:close")):
        steps = np.log(made_up[sid]).diff()
        steps = steps[(steps.index >= START) & (steps.index <= LAST_INDUSTRY)]
        drawn = np.log(got).diff()
        drawn = drawn[drawn.index >= START]
        np.testing.assert_allclose(drawn, steps.to_numpy()[p.drawn], rtol=1e-7, atol=1e-12)


def test_the_real_days_give_back_the_real_market(
    real: sm.RealMarket,
    made_up: dict[str, pd.Series],  # noqa: F811
) -> None:
    n = len(real.days) - real.first
    same = np.arange(n) % real.pool
    p = sm.build_path(real, same, real.r_spx[same], np.random.default_rng(0))
    pairs = [(p.spx, "yahoo:^GSPC:close"), (p.open_, "yahoo:^GSPC:open"),
             (p.volume, "yahoo:^GSPC:volume"), (p.nasdaq, "yahoo:^IXIC:close")]  # fmt: skip
    for got, sid in pairs:
        got_ = got.loc["1952":LAST_INDUSTRY]
        np.testing.assert_allclose(got_, made_up[sid].reindex(got_.index), rtol=1e-9)
    panel, _ = sm.industries(p)
    for c in NAMES:
        got_ = panel[c].dropna()
        np.testing.assert_allclose(got_, made_up[f"{IND}:{c}"].reindex(got_.index), rtol=1e-9)


def test_a_day_without_volume_stays_without_it_on_a_path(
    made_up: dict[str, pd.Series],  # noqa: F811
    tmp_path: Path,
) -> None:
    """As in the store: no row for that day, and the next day's change is over both. The real
    days still give back the real market."""
    sid = "yahoo:^GSPC:volume"
    volume = made_up[sid]
    gone = volume.loc["1954-05-03":].index[:2].union(volume.loc["1955-03-01":].index[:1])
    con = _write(tmp_path / "gap.duckdb", made_up | {sid: volume.drop(gone)})
    real = sm.load_market(con, HOLD)
    n = len(real.days) - real.first
    same = np.arange(n) % real.pool
    p = sm.build_path(real, same, real.r_spx[same], np.random.default_rng(0))
    got = p.volume.loc[:LAST_INDUSTRY]
    want = volume.drop(gone).loc[:LAST_INDUSTRY].iloc[: len(got)]
    assert list(got.index) == list(want.index)
    np.testing.assert_allclose(got, want, rtol=1e-9)
    # A redrawn path loses the volume of exactly the days on which a gap was drawn.
    q = sm.draw_path(real, np.random.default_rng(4))
    days = real.days[real.first :]
    lost = np.isin(real.days[real.first + q.drawn], gone)
    assert lost.sum() >= 1
    assert not q.volume.isna().any()
    assert list(q.volume.loc[START:].index) == list(days[~lost])


@pytest.mark.parametrize("field", ["volume", "open"])
def test_a_market_that_cannot_be_drawn_from_is_refused(
    made_up: dict[str, pd.Series],  # noqa: F811
    tmp_path: Path,
    field: str,
) -> None:
    """The first redrawn day needs a volume to start from, every day an open."""
    sid = f"yahoo:^GSPC:{field}"
    first = made_up[sid].loc[START:].index[0]
    con = _write(tmp_path / "bad.duckdb", made_up | {sid: made_up[sid].drop(first)})
    with pytest.raises(DataError, match="has no open"):
        sm.load_market(con, HOLD)


def test_only_days_of_the_window_with_known_industries_are_drawn(
    real: sm.RealMarket,
    made_up: dict[str, pd.Series],  # noqa: F811
    tmp_path: Path,
) -> None:
    """Prices before the window, or after the last industry return known, move no redrawn day."""
    can = pd.DatetimeIndex(real.days[real.first : real.first + real.pool])
    assert can[0] >= START
    assert can[0] - START < pd.Timedelta(days=5)
    assert LAST_INDUSTRY - pd.Timedelta(days=5) < can[-1] <= LAST_INDUSTRY
    changed = dict(made_up)
    for sid in ("yahoo:^GSPC:close", "yahoo:^IXIC:close", "yahoo:^GSPC:open"):
        s = made_up[sid].copy()
        s[s.index > can[-1]] *= 7.0
        s[s.index < pd.Timestamp("1952-12-01")] *= 3.0
        changed[sid] = s
    other = sm.load_market(_write(tmp_path / "c.duckdb", changed), HOLD)
    a = sm.draw_path(real, np.random.default_rng(3))
    b = sm.draw_path(other, np.random.default_rng(3))
    for x, y in ((a.spx, b.spx), (a.nasdaq, b.nasdaq), (a.open_, b.open_)):
        pd.testing.assert_series_equal(x[x.index >= START], y[y.index >= START])


def test_a_later_reading_of_the_industries_adds_days(
    store: duckdb.DuckDBPyConnection,  # noqa: F811
    real: sm.RealMarket,
) -> None:
    """The sector labels come from later data than the grid end: so do the days drawn."""
    later = sm.load_market(store, HOLD, date(1957, 6, 28))
    assert real.days[real.first + real.pool - 1] <= LAST_INDUSTRY
    assert later.days[later.first + later.pool - 1] == END
    assert later.panel.index[-1] == END  # and nothing after it


def test_a_window_without_a_known_industry_day_is_refused(
    store: duckdb.DuckDBPyConnection,  # noqa: F811
) -> None:
    short = replace(HOLD, grid_end=date(1953, 2, 27), label_as_of=date(1953, 2, 27))
    with pytest.raises(DataError, match="no industry return from 1953-01-01"):
        sm.load_market(store, short)


# --- Reading a path as the pipeline reads a store ----------------------------------------------


@pytest.mark.parametrize("name", READ)
def test_a_path_reads_as_the_pipeline_reads_that_market(
    name: str, store: duckdb.DuckDBPyConnection,  # noqa: F811
    redrawn: tuple[sm.MarketPath, duckdb.DuckDBPyConnection],
) -> None:  # fmt: skip
    """Before the first redrawn day as well as after it."""
    path, its_store = redrawn
    spec = _spec(name)
    weeks = sm.training_weeks(HOLD)
    grid = [d.date() for d in weeks]
    on_real = ft.weekly_feature(store, spec, grid, verify_weeks=1)
    want = ft.weekly_feature(its_store, spec, grid, verify_weeks=1)
    plan = sm.plan_feature(store, spec, on_real.value.to_numpy(), HOLD)
    got = sm.path_feature(path, plan, sm.path_inputs(path, [plan]), weeks)
    after = np.asarray(weeks >= START)
    for part in (after, ~after):
        assert np.isfinite(got.tested[part]).sum() > 50
    np.testing.assert_allclose(got.value, want.value.to_numpy(), rtol=1e-9, atol=1e-12)
    # As in training: the percentile's history may hold a few newest periods whose inputs were
    # published since.
    slack = {"sum_of_parts": 100.0 * 6 / 360, "industry_runup": 100.0 * 2 / 250}.get(name, 0.0)
    np.testing.assert_allclose(got.pct, want.pct.to_numpy(), atol=slack + 1e-9)
    np.testing.assert_allclose(got.tested, want.tested.to_numpy(), atol=slack + 1e-9)
    # The weeks before the window are the real ones: the frozen fit does not change.
    np.testing.assert_allclose(
        got.value[~after], on_real.value.to_numpy()[~after], rtol=1e-9, atol=1e-12
    )
    assert not np.allclose(got.value[after], on_real.value.to_numpy()[after], equal_nan=True)


def test_labels_and_early_warning_weeks_are_the_pipelines(
    redrawn: tuple[sm.MarketPath, duckdb.DuckDBPyConnection],
) -> None:
    path, its_store = redrawn
    weeks = sm.training_weeks(HOLD)
    want = scs.common_inputs(its_store, HOLD)
    got = sm.path_labels(path, weeks)
    after = np.asarray(weeks >= START)
    for score, y in got.items():
        np.testing.assert_array_equal(y, want.labels[score].to_numpy(dtype="float64"))
        assert len(np.unique(y[after & ~np.isnan(y)])) == 2, score
    assert np.isnan(got["bear_risk"][-1])  # the last weeks are still open
    np.testing.assert_array_equal(sm.path_calm(path, weeks), want.calm["correction_risk"])


# --- The study ----------------------------------------------------------------------------------


def test_samples_are_the_scored_weeks_and_leave_whole_episodes_out() -> None:
    w = holdout(date(2026, 12, 18))
    weeks = sm.training_weeks(w)
    windows = (
        sc.Window("2000-03", pd.Timestamp("1998-03-01"), pd.Timestamp("2006-10-31")),
        sc.Window("1990-07", pd.Timestamp("1988-07-01"), pd.Timestamp("1991-02-28")),
    )
    common = scs.Common([d.date() for d in weeks], pd.DataFrame(), pd.DataFrame(), np.empty(0),
                        np.empty(0), windows, [], pd.Series(dtype="float64"))  # fmt: skip
    got = {k: list(weeks[v]) for k, v in sr.study_samples(common, w).items()}
    assert set(got) == {DISCOVERY, LOEO + "2000-03"}  # no replication sample, no 1990 episode
    assert got[DISCOVERY] == [d for d in weeks if d.year >= 2000]
    assert got[LOEO + "2000-03"] == [d for d in weeks if d > windows[0].end]


def _ready(names: tuple[str, ...], y: np.ndarray) -> dict[str, scs.Prepared | str]:
    weeks = sm.training_weeks(HOLD)
    n = len(weeks)
    out: dict[str, scs.Prepared | str] = {}
    for name in names:
        spec = _spec(name)
        u = sc.UsSample(weeks, np.arange(n, dtype="float64"), y, np.ones(n, bool), y, 12)
        out[name] = scs.Prepared(spec, dict.fromkeys(spec.feeds, u), None, "once", np.zeros(n))
    return out


def _common() -> scs.Common:
    weeks = sm.training_weeks(HOLD)
    return scs.Common([d.date() for d in weeks], pd.DataFrame(), pd.DataFrame(), np.empty(0),
                      np.empty(0), (), [], pd.Series(dtype="float64"))  # fmt: skip


def test_full_tests_get_their_tiers_paths_and_the_others_a_thousand(
    store: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:  # fmt: skip
    n = len(sm.training_weeks(HOLD))
    y = np.where(np.arange(n) % 40 < 10, 1.0, 0.0)
    ready = _ready(("spx_drawdown", "cape", "mood_vix_gap", "curve_10y3m"), y)
    plan_feature = sm.plan_feature

    def plan(con: object, spec: IndicatorSpec, *a: object) -> sm.FeaturePlan:
        if spec.id == "cape":
            raise DataError("cape: published after different delays")
        return plan_feature(con, spec, *a)  # type: ignore[arg-type]  # passed through

    monkeypatch.setattr(sm, "plan_feature", plan)
    tiers = dict.fromkeys("ABC", 5000)
    full = {("spx_drawdown", "bottoming"), ("cape", "bear_risk")}
    study = sr.build_study(store, ready, _common(), tiers, 2, 1, HOLD, full)
    feeds = {s for s in _spec("spx_drawdown").feeds if s in sm.PRICE_SCORES}
    assert "bottoming" in feeds
    assert {(t.indicator, t.score): (t.paths, t.noise) for t in study.tests} == {
        ("spx_drawdown", s): ((5000, True) if s == "bottoming" else (1000, False)) for s in feeds
    }
    # A holdout already opened goes on without the others, and says why.
    assert study.skipped == {
        "cape": "cape: published after different delays",
        "mood_vix_gap": "a real option price does not fit a simulated market",
    }
    # In training the same fault stops the run.
    monkeypatch.setattr(sr, "study_samples", lambda *_: {DISCOVERY: np.ones(n, dtype=bool)})
    with pytest.raises(DataError, match="different delays"):
        sr.build_study(store, {"cape": ready["cape"]}, _common(), tiers, 2, 1, HOLD)


def test_only_scored_weeks_decide_whether_a_test_has_enough_events(
    store: duckdb.DuckDBPyConnection,  # noqa: F811
) -> None:
    weeks = sm.training_weeks(HOLD)
    y = np.where((np.arange(len(weeks)) % 20 < 5) & (weeks < START), 1.0, 0.0)
    assert event_count(y, np.ones(len(y), dtype=bool)) > 5
    study = sr.build_study(store, _ready(("spx_drawdown",), y), _common(),
                           dict.fromkeys("ABC", 10), 2, 1, HOLD, set())  # fmt: skip
    assert study.tests == ()
    assert sr.run_study(study, 1) == {}


def test_a_descriptive_test_keeps_no_noise_path(
    store: duckdb.DuckDBPyConnection,  # noqa: F811
    real: sm.RealMarket,
) -> None:
    weeks = sm.training_weeks(HOLD)
    spec = _spec("spx_drawdown")
    w = ft.weekly_feature(store, spec, [d.date() for d in weeks], verify_weeks=1)
    plans = {spec.id: sm.plan_feature(store, spec, w.value.to_numpy(), HOLD)}
    tests = (sr.SimTest(spec.id, "bottoming", 1, 3, True),
             sr.SimTest(spec.id, "correction_risk", -1, 3, True, noise=False))  # fmt: skip
    study = sr.Study(real, plans, tests, weeks, sr.study_samples(_common(), HOLD), 2, 7)
    out = sr.run_study(study, 1, garch_paths=0)
    assert [d.path for d in out[spec.id, "bottoming"].noise] == [0, 1]
    assert out[spec.id, "correction_risk"].noise == ()
    assert len(out[spec.id, "correction_risk"].garch) == 0


# --- The card -----------------------------------------------------------------------------------

DATES = pd.date_range("1950-01-06", "2026-06-26", freq="W-FRI")
FIRST = 2000
FAST = sc.Settings(surrogates=199, boot_reps=40, noise_reps=3, noise_rep_surrogates=19,
                   alarm_reps=99, iaaft_iter=20)  # fmt: skip
WINDOWS = (
    sc.Window("2007-10", pd.Timestamp("2005-10-01"), pd.Timestamp("2013-03-31")),
    sc.Window("2020-02", pd.Timestamp("2018-02-01"), pd.Timestamp("2020-08-31")),
)
# Fair p values (4.5% of the held-back half below 0.05) with no path near the signal, or most
# of them above it.
_FAIR = np.random.default_rng(0).permutation(np.linspace(0.0, 1.0, 400))
EASY, HARD = 0.3 + 0.3 * _FAIR, 0.97 + 0.03 * _FAIR
P_EASY = 1 / 401


def _signal() -> sc.UsSample:
    rng = np.random.default_rng(2)
    n = len(DATES)
    state = np.zeros(n + 4)
    e = np.sqrt(1 - 0.95**2) * rng.normal(size=n + 4)
    for t in range(1, n + 4):
        state[t] = 0.95 * state[t - 1] + e[t]
    y = (state[4:] > 0.5).astype(float)
    pct = pd.Series(state[:-4] + 0.25 * rng.normal(size=n)).rank(pct=True)
    x = np.asarray(100.0 * pct.to_numpy(), dtype="float64")
    return sc.UsSample(DATES, x, y, np.ones(n, dtype=bool), (x >= 80).astype(float), 12)


def _null(**other: np.ndarray) -> SimulatedNull:
    s = _signal()
    names = {"main": DISCOVERY, "loeo_2007": LOEO + "2007-10", "loeo_2020": LOEO + "2020-02"}
    draws = tuple(NoiseDraw(i, s.x[::-1].copy(), s.y, s.calm, s.flag[::-1].copy())
                  for i in range(3))  # fmt: skip
    return SimulatedNull({v: other.get(k, EASY) for k, v in names.items()}, draws)


def _blank(full: bool = True, **kw: object) -> sc.HoldoutCard:
    base: dict[str, object] = {
        "indicator": "x", "score": "correction_risk", "tier": "A", "timing": "leading",
        "lookahead_risk": False, "hurdle_passed": full, "full": full,
    }  # fmt: skip
    return sc.HoldoutCard(**(base | kw))  # type: ignore[arg-type]  # test helper


def _run(sim: SimulatedNull | None, full: bool = True, **kw: object) -> sc.HoldoutCard:
    return sc.holdout_card(_blank(full, **kw), _signal(), WINDOWS, FAST, np.random.default_rng(1),
                           FIRST, sim)  # fmt: skip


def _grade(c: sc.HoldoutCard) -> tuple[str, str]:
    row = sc.finish_holdout([c]).iloc[0]
    return str(row["grade"]), str(row["gates"])


def test_a_holdout_card_takes_the_larger_p_everywhere() -> None:
    plain, passed = _run(None), _run(_null(main=np.r_[EASY, np.nan]))
    assert plain.p == plain.p_surrogate < 0.01
    assert np.isnan(plain.p_sim)
    assert passed.p_sim == pytest.approx(P_EASY)
    assert (passed.sim_paths, passed.sim_left_out) == (400, 1)
    assert passed.p == max(passed.p_sim, passed.p_surrogate)
    assert passed.replication == 1.0
    assert passed.loeo_run
    assert not passed.rests_on_one_episode
    assert _grade(passed)[0] in {"A", "B"}
    failed = _run(_null(main=HARD))
    assert failed.p_surrogate == plain.p_surrogate
    assert failed.p == failed.p_sim > 0.1
    assert failed.replication == 0.0
    assert not failed.loeo_run  # the check starts from the larger p too
    assert _grade(failed)[0] not in {"A", "B"}
    alone = _run(_null(loeo_2020=HARD))
    assert alone.rests_on_one_episode
    assert alone.loeo_worst == "2020-02"
    assert alone.p == passed.p


def test_a_simulated_p_below_the_surrogate_one_changes_nothing() -> None:
    card = _blank()
    card.auc, card.p_surrogate = 0.8, 0.2
    sc.set_holdout_p(card, _null())
    assert card.p == 0.2
    assert card.p_sim == pytest.approx(P_EASY)


def test_the_noise_line_scores_each_path_on_its_own_label_and_rank() -> None:
    s = _signal()
    roll = 20 * 52
    own = NoiseDraw(1, np.roll(s.x, roll), np.roll(s.y, roll), s.calm, np.roll(s.flag, roll))

    def line(draw: NoiseDraw, aucs: np.ndarray) -> float:
        sim = SimulatedNull({DISCOVERY: aucs}, (draw,))
        return sc.holdout_noise_line(s, FIRST, 2026, FAST, np.random.default_rng(2), sim)

    others = np.full(30, 0.5)
    top = line(own, np.r_[0.5, 0.9, others])  # path 1 beats every other path
    assert top > line(own, np.r_[0.9, 0.5, others]) + 5.0  # path 1 is like the others
    assert top > line(replace(own, y=s.y), np.r_[0.5, 0.9, others]) + 5.0
    with pytest.raises(DataError, match="no noise draw"):  # too few events on it: left out
        line(own, np.r_[0.5, np.nan, others])


def test_a_full_card_with_unfair_or_missing_paths_gets_no_grade() -> None:
    off = _run(_null(main=np.sort(EASY)))  # later paths score higher
    assert off.p < 0.01
    assert _grade(off) == ("U", "simulated p off on held-back paths (100.0%)")
    none = _run(None, no_paths="one path takes 40 s")
    assert none.p < 0.01
    assert _grade(none) == ("U", "no simulated markets: one path takes 40 s")
    assert _grade(_run(None))[0] != "U"  # an indicator that needs no paths keeps its grade


def test_a_descriptive_card_shows_its_simulated_p_and_no_fault() -> None:
    card = _run(_null(main=np.sort(EASY)), full=False)
    assert card.p_sim == pytest.approx(P_EASY)
    assert card.sim_fault == ""
    assert _grade(card) == ("U", "capped by training")
    assert _run(None, full=False, no_paths="no option prices").sim_fault == ""


def test_each_holdout_job_gets_its_own_paths_or_the_reason_for_none() -> None:
    spec = load_indicators()["cape"]
    assert {"bear_risk", "correction_risk"} <= set(spec.feeds)
    ready = scs.Prepared(spec, dict.fromkeys(spec.feeds, _signal()), None, "once")
    common = scs.Common([], pd.DataFrame(), pd.DataFrame(), np.empty(0), np.empty(0), WINDOWS, [],
                        pd.Series(dtype="float64"))  # fmt: skip
    null = _null(main=HARD)
    jobs, idle = scs.holdout_jobs(
        {"cape": ready}, {"cape": spec}, common, FAST, 1, {spec.tier: 199}, [],
        {("cape", "bear_risk"): True}, {("cape", "bear_risk"): null},
        {("cape", "correction_risk"): "why"},
    )  # fmt: skip
    assert idle == []
    by_score = {j.card.score: j for j in jobs}
    assert by_score["bear_risk"].sim is null
    assert by_score["bear_risk"].card.no_paths == ""
    assert by_score["correction_risk"].sim is None
    assert by_score["correction_risk"].card.no_paths == "why"
    card = scs.run_holdout_job(by_score["bear_risk"], FIRST)
    assert card.full
    assert card.p == card.p_sim > 0.1


def test_the_report_shows_both_p_values_and_what_was_not_simulated() -> None:
    done: dict[str, Any] = {
        "n_events": 9, "auc": 0.7, "auc_lo": 0.6, "auc_hi": 0.8, "auc10": 0.65, "bss10": 0.05,
        "j10": 0.2, "stability": 1.0, "replication": 0.0, "noise_line": 20.0,
    }  # fmt: skip
    cards = [
        _blank(indicator="a", p=0.214, p_surrogate=0.002, p_sim=0.214, sim_paths=7500,
               sim_left_out=2500, **done),
        _blank(False, indicator="b", p=0.031, p_surrogate=0.031, p_sim=0.012, sim_paths=990,
               sim_left_out=10, **done),
        _blank(False, indicator="c", p=0.02, p_surrogate=0.02, no_paths="option prices", **done),
    ]  # fmt: skip
    window = holdout(date(2026, 12, 18))

    def report(chosen: list[sc.HoldoutCard]) -> str:
        result = hr.Scorecards(window, sc.finish_holdout(chosen), {"A": 10000}, 2000)
        return hr.scorecards_report(result, datetime(2026, 12, 25), "snap", "cmd")

    text = report(cards)
    assert "| `a` | correction_risk | 9 | 0.700 (0.600 - 0.800) | 0.214 | 0.214 | 0.650 |" in text
    assert "| `b` | correction_risk | 9 | 0.700 (0.600 - 0.800) | 0.031 | 0.012 | - |" in text
    assert "real data to 1999, then days redrawn from the window" in text
    assert "- `c` (correction_risk): option prices" in text
    assert "left out: at most 2500 of 10000 (`a`, correction_risk)" in text
    clean = report([_blank(False, indicator="d", p=0.02, p_surrogate=0.02, **done)])
    assert "without simulated markets" not in clean
    assert "left out" not in clean
