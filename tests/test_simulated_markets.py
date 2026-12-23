"""Simulated markets (repair 2, spec/decisions.md 2026-12-23): how paths are drawn, that an
indicator on a path reads exactly as the pipeline would read that market, and how the counted p
enters a scorecard. All data are made up."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import features as ft
from second_derivative.backtest import scorecards as scs
from second_derivative.backtest import simulated as sm
from second_derivative.backtest import simulated_run as sr
from second_derivative.backtest.labels import _range_min
from second_derivative.backtest.window import Window
from second_derivative.conventions.calendar import asof_cutoff, trading_days
from second_derivative.errors import DataError
from second_derivative.indicators.registry import load_indicators
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.validation import scorecard as sc
from second_derivative.validation.simulated_null import (
    DISCOVERY,
    LOEO,
    NoiseDraw,
    SimulatedNull,
    simulated_p,
)

SMALL = Window(
    name="small", fit_start=date(1950, 1, 1), first_test_year=1952, grid_end=date(1955, 12, 30),
    label_as_of=date(1957, 1, 31), samples={},
)  # fmt: skip
IND = "french:49_Industry_Portfolios_daily"
FIRMS = "french:49_Industry_Portfolios"
NAMES = [f"I{k:02d}" for k in range(20)]
LATE = "I02"
LATE_START = pd.Timestamp("1952-03-03")  # industry LATE exists from here
NASDAQ_START = pd.Timestamp("1951-02-05")
# One of each way of reading late inputs, plus plain, volume, panel and Shiller indicators.
READ = ("spx_drawdown", "follow_through_day", "mood_safe_haven", "sum_of_parts", "cape",
        "return_dispersion", "industry_runup")  # fmt: skip


def _walk(n: int, vol: float, rng: np.random.Generator) -> np.ndarray:
    return np.asarray(np.exp(np.cumsum(rng.normal(0.0003, vol, n))))


def _rows(sid: str, s: pd.Series, lag: int) -> pd.DataFrame:
    s = s.dropna()
    return pd.DataFrame({
        "series_id": sid, "period_date": pd.DatetimeIndex(s.index),
        "available_at": [pd.Timestamp(asof_cutoff((d + timedelta(days=lag)).date()))
                         for d in pd.DatetimeIndex(s.index)],
        "value": s.to_numpy(dtype="float64"), "vintage": pd.NaT, "source": sid.split(":")[0],
    })  # fmt: skip


LAGS = {IND: 75, FIRMS: 80, "french:F-F_Research_Data_Factors_daily": 75, "shiller:cape": 153,
        "shiller:price": 35, "shiller:dividend": 153, "shiller:earnings": 153, "shiller:cpi": 50,
        "fred:DGS10": 1}  # fmt: skip


def _lag(sid: str) -> int:
    return LAGS.get(sid, LAGS.get(sid.rsplit(":", 1)[0], 0))


def _write(path: Path, series: dict[str, pd.Series]) -> duckdb.DuckDBPyConnection:
    con = connect(path)
    for sid, s in series.items():
        write_observations(con, _rows(sid, s, _lag(sid)), datetime(2026, 1, 1, tzinfo=UTC))
    return con


@pytest.fixture(scope="module")
def made_up() -> dict[str, pd.Series]:
    rng = np.random.default_rng(5)
    days = pd.DatetimeIndex(trading_days(date(1944, 1, 3), date(1957, 1, 31)))
    n = len(days)
    close = pd.Series(20.0 * _walk(n, 0.012, rng), index=days)
    out = {
        "yahoo:^GSPC:close": close,
        "yahoo:^GSPC:open": close.shift(1).fillna(20.0) * np.exp(rng.normal(0, 0.004, n)),
        "yahoo:^GSPC:volume": pd.Series(1e6 * np.exp(rng.normal(0, 0.3, n)), index=days)
        .loc["1950":],
        "yahoo:^IXIC:close": pd.Series(100 * _walk(n, 0.015, rng), index=days).loc[NASDAQ_START:],
        "fred:DGS10": pd.Series(4 + np.cumsum(rng.normal(0, 0.03, n)) / 5, index=days),
        "french:F-F_Research_Data_Factors_daily:Mkt-RF": pd.Series(
            rng.normal(0.03, 1.1, n), index=days),
        "french:F-F_Research_Data_Factors_daily:RF": pd.Series(np.full(n, 0.01), index=days),
    }  # fmt: skip
    months = pd.date_range("1920-01-01", "1957-01-01", freq="MS")
    for j, c in enumerate(NAMES):
        r = pd.Series(rng.normal(0.08, 1.5 + 0.1 * j, n), index=days)
        out[f"{IND}:{c}"] = r.loc[LATE_START:] if c == LATE else r
        out[f"{FIRMS}:{c}"] = pd.Series(5.0 + rng.integers(0, 12, len(months)), index=months)
    m = len(months)
    for name, vol in (("price", 0.04), ("dividend", 0.01), ("earnings", 0.03), ("cpi", 0.005)):
        out[f"shiller:{name}"] = pd.Series(10.0 * _walk(m, vol, rng), index=months)
    out["shiller:cape"] = out["shiller:price"] * 1.3
    return out


@pytest.fixture(scope="module")
def store(
    made_up: dict[str, pd.Series], tmp_path_factory: pytest.TempPathFactory
) -> duckdb.DuckDBPyConnection:
    return _write(tmp_path_factory.mktemp("real") / "s.duckdb", made_up)


@pytest.fixture(scope="module")
def real(store: duckdb.DuckDBPyConnection) -> sm.RealMarket:
    return sm.load_market(store, SMALL)


def _spec(name: str) -> IndicatorSpec:
    s = load_indicators()[name]
    return s.model_copy(update={"min_history_months": 12})


# --- Drawing --------------------------------------------------------------------------------------


def test_blocks_are_consecutive_days_of_the_stated_mean_length() -> None:
    d = sm.bootstrap_days(200_000, 5000, 21, np.random.default_rng(1))
    assert ((d >= 0) & (d < 5000)).all()
    breaks = np.sum((d[1:] - d[:-1]) % 5000 != 1)
    assert 200_000 / (breaks + 1) == pytest.approx(21, rel=0.03)
    assert np.bincount(d, minlength=5000).std() / 40 < 0.5  # every day about equally often


def test_the_real_days_give_back_the_real_market(
    real: sm.RealMarket, made_up: dict[str, pd.Series]
) -> None:
    n = len(real.days) - real.first
    same = np.arange(n) % real.pool
    p = sm.build_path(real, same, real.r_spx[same], np.random.default_rng(0))
    for got, sid in ((p.spx, "close"), (p.open_, "open"), (p.volume, "volume")):
        want = made_up[f"yahoo:^GSPC:{sid}"].loc["1950":"1955"]
        np.testing.assert_allclose(got.loc["1950":"1955"], want, rtol=1e-9)
    want = made_up["yahoo:^IXIC:close"].loc[:"1955"]
    np.testing.assert_allclose(p.nasdaq.loc[:"1955"], want, rtol=1e-9)
    panel, factors = sm.industries(p)
    for c in NAMES:
        got = panel[c].dropna()
        np.testing.assert_allclose(got, made_up[f"{IND}:{c}"].reindex(got.index), rtol=1e-9)
    assert not factors.isna().any().any()


def test_no_price_after_the_grid_end_is_ever_drawn(
    made_up: dict[str, pd.Series], real: sm.RealMarket, tmp_path: Path
) -> None:
    """Paths run on to the label date, but only on days drawn from before the grid end."""
    changed = {
        k: s.where(pd.DatetimeIndex(s.index) <= pd.Timestamp(SMALL.grid_end), s * 7.0)
        for k, s in made_up.items()
    }
    other = sm.load_market(_write(tmp_path / "c.duckdb", changed), SMALL)
    a = sm.draw_path(real, np.random.default_rng(3))
    b = sm.draw_path(other, np.random.default_rng(3))
    assert a.spx.index[-1] == pd.Timestamp("1957-01-31")
    pd.testing.assert_series_equal(a.spx, b.spx)
    pd.testing.assert_series_equal(a.nasdaq, b.nasdaq)
    pd.testing.assert_frame_equal(sm.industries(a)[0], sm.industries(b)[0])


def test_a_young_industry_starts_on_its_real_day_and_is_then_never_missing(
    real: sm.RealMarket,
) -> None:
    panel, _ = sm.industries(sm.draw_path(real, np.random.default_rng(4)))
    assert panel[LATE].first_valid_index() == LATE_START
    assert panel.loc[LATE_START:].notna().all().all()


def test_filled_days_follow_the_market_of_their_day() -> None:
    """A day older than the industry: that day's market return plus an own residual."""
    days = pd.DatetimeIndex(trading_days(date(1950, 1, 3), date(1950, 3, 1)))
    n = len(days)
    mkt = np.linspace(-3, 3, n)
    ind = np.where(np.arange(n) < n // 2, np.nan, mkt + 0.5)[:, None]
    panel = pd.DataFrame(ind, index=days, columns=["X"])
    panel.iloc[0] = 0.0  # starts on day one, so nothing is masked again
    ind[0] = 0.0 + mkt[0] + 0.5
    zero = np.zeros(n)
    r = sm.RealMarket(
        days=days, first=0, pool=n, close=np.ones(n), open_=np.ones(n), volume_first=1.0,
        nasdaq_days=days, nasdaq_first=1.0, r_spx=zero, r_ndx=zero, r_open=zero, r_volume=zero,
        r_ind=ind, r_mkt=mkt, r_rf=zero, panel=panel, factors=pd.DataFrame(
            {sm.MKT: mkt, sm.RF: zero}, index=days),
        month_mean=pd.Series(dtype="float64"), feature_end=days[-1],
    )  # fmt: skip
    s = pd.Series(np.ones(n), index=days)
    p = sm.MarketPath(r, s, s, s, s, np.arange(n), 1)
    got = sm.industries(p)[0]["X"].to_numpy()
    np.testing.assert_allclose(got, mkt + 0.5)


# --- Reading a path as the pipeline reads a store ----------------------------------------------


@pytest.fixture(scope="module")
def redrawn(
    real: sm.RealMarket, made_up: dict[str, pd.Series], tmp_path_factory: pytest.TempPathFactory
) -> tuple[sm.MarketPath, duckdb.DuckDBPyConnection]:
    """A path, and a store holding that market with the real publication delays."""
    p = sm.draw_path(real, np.random.default_rng(8))
    panel, factors = sm.industries(p)
    s = dict(made_up)
    s |= {"yahoo:^GSPC:close": p.spx, "yahoo:^GSPC:open": p.open_, "yahoo:^GSPC:volume": p.volume}
    s |= {f"{IND}:{c}": panel[c] for c in panel} | {k: factors[k] for k in (sm.MKT, sm.RF)}
    end = str(SMALL.grid_end)
    s |= {k: sm._shiller(p, made_up[k].loc[:end]) for k in sm.SHILLER}
    return p, _write(tmp_path_factory.mktemp("path") / "s.duckdb", s)


@pytest.mark.parametrize("name", READ)
def test_a_path_reads_as_the_pipeline_reads_that_market(
    name: str, store: duckdb.DuckDBPyConnection,
    redrawn: tuple[sm.MarketPath, duckdb.DuckDBPyConnection],
) -> None:  # fmt: skip
    path, its_store = redrawn
    spec = _spec(name)
    weeks = sm.training_weeks(SMALL)
    grid = [d.date() for d in weeks]
    on_real = ft.weekly_feature(store, spec, grid, verify_weeks=1)
    want = ft.weekly_feature(its_store, spec, grid, verify_weeks=1)
    plan = sm.plan_feature(store, spec, on_real.value.to_numpy(), SMALL)
    got = sm.path_feature(path, plan, sm.path_inputs(path, [plan]), weeks)
    assert np.isfinite(got.tested).sum() > 100
    np.testing.assert_allclose(got.value, want.value.to_numpy(), rtol=1e-9, atol=1e-12)
    # The percentile's history may hold a few newest periods with inputs published since: up to 6
    # months of at least 360, or 2 days of the 250 the shortest history here has.
    slack = {"sum_of_parts": 100.0 * 6 / 360, "industry_runup": 100.0 * 2 / 250}.get(name, 0.0)
    np.testing.assert_allclose(got.pct, want.pct.to_numpy(), atol=slack + 1e-9)


def test_later_prices_change_no_earlier_reading(
    store: duckdb.DuckDBPyConnection, real: sm.RealMarket
) -> None:
    weeks = sm.training_weeks(SMALL)
    cut = pd.Timestamp("1953-06-30")
    p = sm.draw_path(real, np.random.default_rng(9))
    late = np.asarray(real.days > cut)
    r = real.r_spx[p.drawn] - 0.05 * late[real.first :]
    q = sm.build_path(real, p.drawn, r, np.random.default_rng(0))
    assert not np.allclose(p.spx[late], q.spx[late])
    for name in ("spx_drawdown", "mood_safe_haven", "sum_of_parts"):
        spec = _spec(name)
        w = ft.weekly_feature(store, spec, [d.date() for d in weeks], verify_weeks=1)
        plan = sm.plan_feature(store, spec, w.value.to_numpy(), SMALL)
        a, b = (sm.path_feature(x, plan, sm.path_inputs(x, [plan]), weeks) for x in (p, q))
        early = np.asarray(weeks <= cut)
        np.testing.assert_allclose(a.tested[early], b.tested[early], rtol=1e-9)


def test_an_indicator_with_a_new_late_input_is_refused(store: duckdb.DuckDBPyConnection) -> None:
    spec = _spec("mood_safe_haven")
    other = spec.model_copy(
        update={"transform": spec.transform.model_copy(update={"function": "something_else"})}
    )
    with pytest.raises(DataError, match="no rule for its later inputs"):
        sm.plan_feature(store, other, np.zeros(1), SMALL)


def test_range_minimum_equals_a_plain_loop() -> None:
    rng = np.random.default_rng(2)
    v = rng.normal(size=300)
    start = rng.integers(0, 299, 500)
    stop = np.minimum(start + rng.integers(1, 280, 500), 300)
    want = [np.min(v[a:b]) for a, b in zip(start, stop, strict=True)]
    np.testing.assert_array_equal(_range_min(v, start, stop), want)


# --- The counted p ------------------------------------------------------------------------------


def test_simulated_p_counts_ties_against_and_leaves_missing_paths_out() -> None:
    aucs = np.array([0.5, 0.6, 0.7, 0.8, np.nan])
    assert simulated_p(0.7, aucs) == pytest.approx(3 / 5)  # 0.7 and 0.8 reach it, of 4 paths
    assert simulated_p(0.9, aucs) == pytest.approx(1 / 5)  # never 0
    with pytest.raises(DataError):
        simulated_p(0.7, np.array([np.nan]))
    null = SimulatedNull({DISCOVERY: aucs})
    assert null.used(DISCOVERY) == 4
    assert null.p_of_path(DISCOVERY, 3) == pytest.approx(1 / 4)  # the best of four, itself aside


DATES = pd.date_range("1950-01-06", "1999-12-31", freq="W-FRI")
FAST = sc.Settings(surrogates=199, boot_reps=40, noise_reps=6, noise_rep_surrogates=19,
                   alarm_reps=99, iaaft_iter=20)  # fmt: skip
WINDOWS = (sc.Window("1973-01", pd.Timestamp("1972-01-01"), pd.Timestamp("1975-12-31")),)


def _signal() -> sc.UsSample:
    rng = np.random.default_rng(0)
    n = len(DATES)
    state = np.empty(n)
    state[0] = 0.0
    for t in range(1, n):
        state[t] = 0.95 * state[t - 1] + 0.31 * rng.normal()
    y = (state > 0.5).astype(float)
    rank = pd.Series(state + 0.3 * rng.normal(size=n)).rank(pct=True)
    x = np.asarray(100.0 * rank.to_numpy(), dtype="float64")
    return sc.UsSample(DATES, x, y, np.ones(n, dtype=bool), (x >= 80).astype(float), 12)


def _run(sim: SimulatedNull | None) -> sc.Card:
    card = sc.Card("x", "correction_risk", "A", True, "leading", False)
    return sc.run_card(card, _signal(), None, WINDOWS, FAST, np.random.default_rng(1), sim)


def test_a_card_takes_the_larger_p_everywhere() -> None:
    """A signal the surrogates call certain fails once simulated markets score as high."""
    s = _signal()
    easy = np.linspace(0.3, 0.6, 99)  # no path comes near the signal
    hard = np.linspace(0.97, 1.0, 99)  # most paths beat it
    names = (DISCOVERY, "1990s", "pre1970", LOEO + "1973-01")
    noise = tuple(
        NoiseDraw(i, s.x[::-1].copy(), s.y, s.calm, s.flag[::-1].copy()) for i in range(3)
    )
    plain = _run(None)
    passed = _run(SimulatedNull(dict.fromkeys(names, easy), noise))
    failed = _run(SimulatedNull(dict.fromkeys(names, hard), noise))
    assert plain.p_hurdle < 0.01
    assert np.isnan(plain.p_sim)
    assert passed.p_sim == passed.p_hurdle == pytest.approx(0.01)
    assert passed.sim_paths == 99
    assert failed.p_disc_us == plain.p_disc_us
    assert failed.p_hurdle == failed.p_sim > 0.3
    assert failed.replication == 0.0 < passed.replication
    one = _run(SimulatedNull({**dict.fromkeys(names, easy), names[3]: hard}, noise))
    assert one.rests_on_one_episode  # only the leave-one-out paths are hard
    assert one.p_hurdle == passed.p_hurdle


def test_simulated_markets_and_a_pool_do_not_mix() -> None:
    s = _signal()
    pool = sc.Pool(("US",), DATES[:1], s.x[:1, None], s.y[:1, None], np.ones((1, 1), dtype=bool))
    card = sc.Card("x", "correction_risk", "A", True, "leading", False)
    with pytest.raises(DataError, match="pooled"):
        sc.run_card(card, s, pool, (), FAST, np.random.default_rng(1), SimulatedNull({}))


# --- The runner ---------------------------------------------------------------------------------


def _study(store: duckdb.DuckDBPyConnection, real: sm.RealMarket) -> sr.Study:
    weeks = sm.training_weeks(SMALL)
    plans = {}
    for name in ("spx_drawdown", "mood_safe_haven"):
        w = ft.weekly_feature(store, _spec(name), [d.date() for d in weeks], verify_weeks=1)
        plans[name] = sm.plan_feature(store, _spec(name), w.value.to_numpy(), SMALL)
    early = np.asarray(weeks.year <= 1953)
    tests = (sr.SimTest("spx_drawdown", "bottoming", 1, 6, True),
             sr.SimTest("spx_drawdown", "correction_risk", -1, 6, True),
             sr.SimTest("mood_safe_haven", "correction_risk", -1, 4, True))  # fmt: skip
    return sr.Study(real, plans, tests, weeks, {DISCOVERY: early, "1990s": ~early}, 2, 7)


def test_paths_do_not_depend_on_chunks_workers_or_saved_files(
    store: duckdb.DuckDBPyConnection, real: sm.RealMarket, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    study = _study(store, real)
    whole = sr.run_paths(study, "bootstrap", 0, 6).aucs
    parts = [sr.run_paths(study, "bootstrap", a, b).aucs for a, b in ((0, 2), (2, 6))]
    np.testing.assert_array_equal(whole, np.concatenate(parts))
    assert np.isnan(whole[4:, 2]).all()  # this test asked for 4 paths only
    assert not np.isnan(whole[:, 1]).all()
    monkeypatch.setattr(sr, "CHUNK", 2)
    first = sr.run_study(study, 2, tmp_path, garch_paths=2)
    again = sr.run_study(study, 1, tmp_path, garch_paths=2)
    for key, null in first.items():
        t = [(x.indicator, x.score) for x in study.tests].index(key)
        np.testing.assert_array_equal(null.aucs[DISCOVERY], whole[: study.tests[t].paths, t, 0])
        np.testing.assert_array_equal(null.garch, again[key].garch)
        assert len(null.garch) == 2
        assert [d.path for d in null.noise] == [0, 1]


def test_only_price_based_tests_with_enough_events_are_simulated(
    store: duckdb.DuckDBPyConnection,
) -> None:
    weeks = sm.training_weeks(SMALL)
    n = len(weeks)
    y = np.where(np.arange(n) % 40 < 10, 1.0, 0.0)
    rare = np.where(np.arange(n) == 5, 1.0, 0.0)

    def prepared(name: str, label: np.ndarray) -> scs.Prepared:
        spec = _spec(name)
        x = np.arange(n, dtype="float64")
        u = sc.UsSample(weeks, x, label, np.ones(n, bool), rare, 12)
        return scs.Prepared(spec, dict.fromkeys(spec.feeds, u), None, "once", np.zeros(n))

    common = scs.Common([d.date() for d in weeks], pd.DataFrame(), pd.DataFrame(), rare, rare, (),
                        [], pd.Series(dtype="float64"))  # fmt: skip
    ready: dict[str, scs.Prepared | str] = {
        "spx_drawdown": prepared("spx_drawdown", y), "cape": prepared("cape", rare),
        "curve_10y3m": prepared("curve_10y3m", y), "vrp": "no usable data",
    }  # fmt: skip
    # SMALL has no 1970-1989 weeks: take the whole window as discovery.
    study_samples = sr.study_samples
    sr.study_samples = lambda _: {DISCOVERY: np.ones(n, dtype=bool)}  # type: ignore[assignment]
    try:
        study = sr.build_study(store, ready, common, {"A": 10}, 2, 1, SMALL)
    finally:
        sr.study_samples = study_samples
    assert [(t.indicator, t.score, t.paths) for t in study.tests] == [
        ("spx_drawdown", "bottoming", 10)
    ]
