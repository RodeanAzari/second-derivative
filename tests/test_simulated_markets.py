"""Simulated markets (repair 2, spec/decisions.md 2026-12-23): how paths are drawn, that an
indicator on a path reads exactly as the pipeline would read that market, and how the counted p
enters a scorecard. All data are made up."""

import os
import pickle
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu

from second_derivative.analog.events import declines_from_highs
from second_derivative.backtest import features as ft
from second_derivative.backtest import scorecards as scs
from second_derivative.backtest import simulated as sm
from second_derivative.backtest import simulated_run as sr
from second_derivative.backtest.labels import _range_min, detection_label
from second_derivative.backtest.scorecards_report import simulated_section
from second_derivative.backtest.window import Window
from second_derivative.conventions.calendar import asof_cutoff, trading_days
from second_derivative.errors import DataError
from second_derivative.indicators.compute import input_refs
from second_derivative.indicators.registry import load_indicators, series_key
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.store.asof import asof, write_observations
from second_derivative.store.schema import connect
from second_derivative.validation import scorecard as sc
from second_derivative.validation.simulated_null import (
    DISCOVERY,
    LOEO,
    NoiseDraw,
    SimulatedNull,
    check_sizes,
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
        "margin_excess", "margin_surge", "return_dispersion", "industry_runup")  # fmt: skip
OPEN_FROM = pd.Timestamp("1952-01-01")  # the made-up opens count as real from here


@pytest.fixture(scope="module", autouse=True)
def _opens_from_1952() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sm, "OPEN_FROM", OPEN_FROM)
        yield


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
        "fred:DGS10": 1, "finra:margin_debt": 55}  # fmt: skip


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
    out["finra:margin_debt"] = pd.Series(3000.0 * _walk(m, 0.03, rng), index=months)
    out["fred:USREC"] = pd.Series(0.0, index=pd.date_range("1940-01-01", "1957-01-01", freq="MS"))
    out["fred:USREC"].loc["1953-08-01":"1954-05-01"] = 1.0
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
    for got, sid, since in ((p.spx, "close", "1950"), (p.open_, "open", "1952"),
                            (p.volume, "volume", "1950")):  # fmt: skip
        want = made_up[f"yahoo:^GSPC:{sid}"].loc[since:"1955"]
        np.testing.assert_allclose(got.loc[since:"1955"], want, rtol=1e-9)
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


def test_filled_days_follow_the_market_of_the_day_drawn() -> None:
    """A drawn day older than the industry: that day's market return (Mkt-RF + RF) plus an own
    residual, here always 0.5."""
    days = pd.DatetimeIndex(trading_days(date(1950, 1, 3), date(1950, 3, 1)))
    n = len(days)
    excess, rf = np.linspace(-3, 3, n), np.linspace(0.1, 0.9, n)
    mkt = excess + rf
    ind = np.where(np.arange(n) < n // 2, np.nan, mkt + 0.5)[:, None]
    panel = pd.DataFrame(ind, index=days, columns=["X"])
    panel.iloc[0] = 0.0  # starts on day one, so nothing is masked again
    zero = np.zeros(n)
    r = sm.RealMarket(
        days=days, first=0, pool=n, close=np.ones(n), open_=np.ones(n),
        volume_before=pd.Series(dtype="float64"), volume_first=1.0,
        nasdaq_before=pd.Series(dtype="float64"), nasdaq_days=days, nasdaq_first=1.0,
        r_spx=zero, r_ndx=zero, r_open=zero, r_volume=zero,
        r_ind=ind, r_mkt=excess, r_rf=rf, panel=panel, factors=pd.DataFrame(
            {sm.MKT: excess, sm.RF: rf}, index=days),
        month_mean=pd.Series(dtype="float64"), month_last=pd.Series(dtype="float64"),
        feature_end=days[-1],
    )  # fmt: skip
    s = pd.Series(np.ones(n), index=days)
    drawn = np.random.default_rng(3).permutation(n)
    got = sm.industries(sm.MarketPath(r, s, s, s, s, drawn, 1))[0]["X"].to_numpy()
    np.testing.assert_allclose(got, mkt[drawn] + 0.5)


def test_nasdaq_days_before_it_existed_follow_the_sp500_plus_an_own_residual(
    real: sm.RealMarket,
) -> None:
    gap = real.r_ndx - real.r_spx
    old = np.flatnonzero(np.isnan(gap))
    n = len(real.days) - real.first
    drawn = np.full(n, old[3])  # every day drawn from before the Nasdaq
    r = np.linspace(-0.02, 0.02, n)
    p = sm.build_path(real, drawn, r, np.random.default_rng(0))
    extra = np.diff(np.log(p.nasdaq.to_numpy())) - r[n - len(p.nasdaq) + 1 :]
    known = np.sort(gap[~np.isnan(gap)])
    near = known[np.clip(np.searchsorted(known, extra - 1e-9), 0, len(known) - 1)]
    np.testing.assert_allclose(extra, near, atol=1e-8)
    assert len(np.unique(near)) > 100


def test_days_only_the_industries_traded_are_compounded_into_the_next() -> None:
    days = pd.DatetimeIndex(["1950-01-06", "1950-01-09", "1950-01-10"])
    x = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0], "b": [np.nan, np.nan, np.nan, 5.0]},
        index=pd.DatetimeIndex(["1950-01-06", "1950-01-07", "1950-01-09", "1950-01-10"]),
    )
    got = sm._onto_days(x, days)
    np.testing.assert_allclose(got[:, 0], [1.0, 100 * (1.02 * 1.03 - 1), 4.0])
    np.testing.assert_allclose(got[:, 1], [np.nan, np.nan, 5.0])


def test_garch_keeps_mean_and_variance_and_falls_raise_volatility() -> None:
    rng = np.random.default_rng(6)
    r = 0.01 * rng.standard_normal(5000) + 0.002
    out, day = sm._garch_returns(r, 300_000, rng)
    assert ((day >= 0) & (day < 5000)).all()
    assert out.mean() == pytest.approx(r.mean(), abs=0.0003)
    assert out.std() == pytest.approx(r.std(), rel=0.1)
    shock = out - r.mean()
    after_fall, after_rise = (np.abs(shock[1:][m]).mean() for m in (shock[:-1] < 0, shock[:-1] > 0))
    assert after_fall > 1.02 * after_rise


def test_shiller_prices_move_with_the_months_average_price(
    real: sm.RealMarket, made_up: dict[str, pd.Series]
) -> None:
    p = sm.draw_path(real, np.random.default_rng(2))
    own = made_up["shiller:cape"].loc[:"1955"]
    got = sm._scaled(p, "shiller:cape", own)
    close = made_up["yahoo:^GSPC:close"]
    for month in ("1950-01", "1953-07", "1955-11"):
        want = own.loc[month].iloc[0] * p.spx.loc[month].mean() / close.loc[month].mean()
        assert got.loc[month].iloc[0] == pytest.approx(want)
    pd.testing.assert_series_equal(got.loc[:"1949"], own.loc[:"1949"])


def test_margin_debt_moves_with_the_months_last_price(
    real: sm.RealMarket, made_up: dict[str, pd.Series]
) -> None:
    p = sm.draw_path(real, np.random.default_rng(2))
    own = made_up["finra:margin_debt"].loc[:"1955"]
    got = sm._scaled(p, "finra:margin_debt", own)
    close = made_up["yahoo:^GSPC:close"]
    for month in ("1950-01", "1955-11"):
        want = own.loc[month].iloc[0] * p.spx.loc[month].iloc[-1] / close.loc[month].iloc[-1]
        assert got.loc[month].iloc[0] == pytest.approx(want)
    pd.testing.assert_series_equal(got.loc[:"1949"], own.loc[:"1949"])


def test_a_day_without_a_real_open_takes_that_of_the_closest_day_that_has_one() -> None:
    r_spx = np.array([0.011, -0.5, 0.9, 0.029, 0.01, 0.03, -0.02])
    r_open = np.array([9.0, 9.0, 9.0, 9.0, 0.1, 0.3, 0.2])  # 9: not a real open
    real_open = np.array([False, False, False, False, True, True, True])
    got = sm._real_opens(r_open, r_spx, real_open)
    np.testing.assert_array_equal(got, [0.1, 0.2, 0.3, 0.3, 0.1, 0.3, 0.2])
    with pytest.raises(DataError, match="no day with a real"):
        sm._real_opens(r_open, r_spx, np.zeros(7, dtype=bool))


def test_the_market_uses_no_open_from_before_they_are_real(
    real: sm.RealMarket, made_up: dict[str, pd.Series], tmp_path: Path
) -> None:
    bad = dict(made_up)
    o = made_up["yahoo:^GSPC:open"]
    bad["yahoo:^GSPC:open"] = o.where(pd.DatetimeIndex(o.index) >= OPEN_FROM, o * 3.0)
    other = sm.load_market(_write(tmp_path / "o.duckdb", bad), SMALL)
    np.testing.assert_array_equal(other.r_open, real.r_open)


def test_every_indicator_made_from_stock_prices_is_simulated_or_named() -> None:
    """A new indicator on such a source must be simulated or listed with the reason."""
    specs = load_indicators()
    overnight = getattr(specs["overnight_vs_intraday_returns"].transform, "params", {})
    assert overnight["start"] == "1972-01-01"  # where `simulated.OPEN_FROM` comes from
    made_of_prices = ("prices:", "french:", "shiller:price", "shiller:cape", "finra:",
                      "goyal:kmz", "goyal:cay")  # fmt: skip
    missed = {
        k for k, s in specs.items()
        if s.status in ("mvp", "phase2") and not sm.needs_simulation(s)
        and sm.PRICE_SCORES & set(s.feeds)
        and any(series_key(r).startswith(made_of_prices) for r in input_refs(s))
    }  # fmt: skip
    assert missed == set(sm.NOT_SIMULATED)


def test_an_unsimulated_indicator_may_not_pass_its_hurdle() -> None:
    specs = load_indicators()
    names = ["complexity_timing", "cay", "curve_10y3m", "vix_level", "vol_touch_prob"]
    frame = pd.DataFrame({
        "indicator": names,
        "score": ["correction_risk", "recession_risk", "correction_risk", "bottoming",
                  "correction_risk"],
        "hurdle": [False, True, True, False, True],
    })  # fmt: skip
    sr.check_not_simulated(frame, specs)  # only a price-based score counts, and only without paths
    for row, message in ((0, "complexity_timing x correction_risk"), (3, "vix_level x bottoming")):
        one = frame.copy()
        one.loc[row, "hurdle"] = True
        with pytest.raises(DataError, match=message):
            sr.check_not_simulated(one, specs)


def test_readers_of_option_prices_have_no_paths() -> None:
    """Owner's log, 2026-12-29: since the 1990s are tested they have events before 2000; two of
    them stopped the regrade while it set up its paths."""
    specs = load_indicators()
    why = {k: sm.no_paths(s) for k, s in specs.items()}
    options = {k for k, w in why.items() if w is not None} - set(sm.NOT_SIMULATED)
    assert {"market_mood", "vrp", "mood_vix_gap", "vix_level", "mood_put_call"} <= options
    assert why["vol_touch_prob"] is None
    for k in options:
        keys = {series_key(r) for r in input_refs(specs[k])}
        assert any(x == sm.VIX or x.startswith("cboe:") for x in keys), k


def test_no_input_reaches_past_the_feature_end(real: sm.RealMarket) -> None:
    p = sm.draw_path(real, np.random.default_rng(2))
    for x in sm.path_inputs(p, []).values():
        assert x.index[-1] == pd.Timestamp(SMALL.grid_end)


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
    s["yahoo:^IXIC:close"] = p.nasdaq
    s |= {f"{IND}:{c}": panel[c] for c in panel} | {k: factors[k] for k in (sm.MKT, sm.RF)}
    end = str(SMALL.grid_end)
    s |= {k: sm._scaled(p, k, made_up[k].loc[:end]) for k in sm.SCALED}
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
    np.testing.assert_allclose(got.tested, want.tested.to_numpy(), atol=slack + 1e-9)


def test_a_path_goes_stale_when_the_pipeline_does(
    store: duckdb.DuckDBPyConnection,
    redrawn: tuple[sm.MarketPath, duckdb.DuckDBPyConnection],
) -> None:
    path, its_store = redrawn
    spec = _spec("cape").model_copy(update={"max_staleness_days": 14})  # monthly data
    weeks = sm.training_weeks(SMALL)
    grid = [d.date() for d in weeks]
    want = ft.weekly_feature(its_store, spec, grid, verify_weeks=1).value.to_numpy()
    plan = sm.plan_feature(store, spec, np.zeros(len(weeks)), SMALL)
    got = sm.path_feature(path, plan, sm.path_inputs(path, [plan]), weeks).value
    assert 0.3 < np.isnan(got).mean() < 0.7
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_labels_and_early_warning_weeks_are_the_pipelines(
    redrawn: tuple[sm.MarketPath, duckdb.DuckDBPyConnection],
) -> None:
    path, its_store = redrawn
    weeks = sm.training_weeks(SMALL)
    want = scs.common_inputs(its_store, SMALL)
    got = sm.path_labels(path, weeks)
    assert set(got) == sm.PRICE_SCORES
    for score, y in got.items():
        np.testing.assert_array_equal(y, want.labels[score].to_numpy(dtype="float64"))
        assert len(np.unique(y[~np.isnan(y)])) == 2, score
    assert not np.array_equal(got["correction_risk"], got["bear_risk"])
    np.testing.assert_array_equal(sm.path_calm(path, weeks), want.calm["correction_risk"])
    # Repair 5: coincident indicators get the detection label, judged on every labelled week.
    usrec = asof(its_store, "fred:USREC", SMALL.label_as_of)["value"]
    usrec.index = pd.DatetimeIndex(usrec.index)
    dated = pd.Timestamp(SMALL.label_as_of) - pd.DateOffset(months=21)
    detection = detection_label(weeks, usrec, dated)
    np.testing.assert_array_equal(want.labels[scs.DETECTION], detection)
    assert (detection == 1).any()
    assert want.calm[scs.DETECTION].all()
    # Repair 4: the pool's months and the episodes left out reach back to the first tested week.
    spx = asof(its_store, "yahoo:^GSPC:close", SMALL.label_as_of)["value"]
    spx.index = pd.DatetimeIndex(spx.index)
    assert want.month_ends[0].year == weeks[0].year == 1950
    peaks = [w.start + pd.Timedelta(weeks=104) for w in want.windows]
    early = [d for d in declines_from_highs(spx, min_depth=0.10)
             if d.recovery is not None and d.peak <= scs.WINDOW_LAST]  # fmt: skip
    assert peaks == [d.peak for d in early]
    assert min(peaks) < pd.Timestamp("1950-01-01")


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


def test_the_counted_p_rejects_five_percent_of_held_back_paths() -> None:
    rng = np.random.default_rng(4)
    aucs = np.where(rng.random(12_000) < 0.1, np.nan, rng.normal(0.6, 0.1, 12_000))
    fair = SimulatedNull({DISCOVERY: aucs})
    assert fair.size() == pytest.approx(0.05, abs=0.015)
    held = aucs[~np.isnan(aucs)]
    ref, late = held[: len(held) // 2], held[len(held) // 2 :][:50]
    few = SimulatedNull({DISCOVERY: np.r_[ref[:50], late]})
    assert few.size() == pytest.approx(np.mean([simulated_p(a, ref[:50]) < 0.05 for a in late]))
    # By hand, 39 reference paths: only a path above them all gets p = 1/40; a tie with the best
    # gets 2/40, which is not below 0.05.
    steps = np.arange(39) / 100
    by_hand = SimulatedNull({DISCOVERY: np.r_[steps, 0.9, 0.38, np.zeros(37)]})
    assert by_hand.size() == pytest.approx(1 / 39)
    drift = SimulatedNull({DISCOVERY: np.r_[ref, ref + 0.05]})  # later paths score higher
    assert drift.size() > 0.07
    check_sizes({("a", "rebound"): fair})
    with pytest.raises(DataError, match="b x bottoming") as e:
        check_sizes({("a", "rebound"): fair, ("b", "bottoming"): drift})
    assert "a x rebound" not in str(e.value)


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


def _noise() -> tuple[NoiseDraw, ...]:
    s = _signal()
    return tuple(NoiseDraw(i, s.x[::-1].copy(), s.y, s.calm, s.flag[::-1].copy()) for i in range(3))


def test_a_card_takes_the_larger_p_everywhere() -> None:
    """A signal the surrogates call certain fails once simulated markets score as high."""
    easy = np.linspace(0.3, 0.6, 99)  # no path comes near the signal
    missing = np.r_[easy, np.nan]  # one more path had too few events
    hard = np.linspace(0.97, 1.0, 99)  # most paths beat it
    names = (DISCOVERY, LOEO + "1973-01")
    noise = _noise()
    plain = _run(None)
    passed = _run(SimulatedNull({**dict.fromkeys(names, easy), DISCOVERY: missing}, noise))
    failed = _run(SimulatedNull(dict.fromkeys(names, hard), noise))
    assert plain.p_hurdle < 0.01
    assert np.isnan(plain.p_sim)
    assert passed.p_sim == passed.p_hurdle == pytest.approx(0.01)
    assert passed.sim_paths == 99
    assert passed.sim_left_out == 1
    assert failed.p_disc_us == plain.p_disc_us
    assert failed.p_hurdle == failed.p_sim > 0.3
    one = _run(SimulatedNull({**dict.fromkeys(names, easy), names[1]: hard}, noise))
    assert one.rests_on_one_episode  # only the leave-one-out paths are hard
    assert one.p_hurdle == passed.p_hurdle


def test_the_garch_p_is_shown_and_never_used() -> None:
    names = (DISCOVERY, LOEO + "1973-01")
    low, high = np.linspace(0.3, 0.6, 99), np.linspace(0.97, 1.0, 99)
    card = _run(SimulatedNull(dict.fromkeys(names, low), _noise(), high))
    assert card.p_hurdle == card.p_sim == pytest.approx(0.01)
    assert card.p_sim_garch > 0.3


def test_the_noise_line_scores_each_path_on_its_own_label() -> None:
    """One path whose feature follows its own label, not the real one."""
    s = _signal()
    train = np.asarray((DATES.year >= 1970) & (DATES.year <= 1999))
    roll = len(DATES) // 2
    own = NoiseDraw(1, np.roll(s.x, roll), np.roll(s.y, roll), s.calm, np.roll(s.flag, roll))

    def line(draw: NoiseDraw) -> float:
        sim = SimulatedNull({}, (draw,))
        return sc.noise_line(s, train, None, FAST, np.random.default_rng(2), sim)

    unrelated = NoiseDraw(1, own.x, s.y, s.calm, own.flag)
    assert line(own) > line(unrelated) + 5.0


def test_run_all_hands_each_card_its_own_simulated_markets() -> None:
    spec = load_indicators()["cape"]
    ready = scs.Prepared(spec, dict.fromkeys(spec.feeds, _signal()), None, "once")
    common = scs.Common([], pd.DataFrame(), pd.DataFrame(), np.empty(0), np.empty(0), (), [],
                        pd.Series(dtype="float64"))  # fmt: skip
    null = SimulatedNull({DISCOVERY: np.linspace(0.97, 1.0, 99)}, _noise())
    cards = scs.run_all({"cape": ready}, {"cape": spec}, common, FAST, 1, 1,
                        nulls={("cape", "bear_risk"): null})  # fmt: skip
    by_score = {c.score: c for c in cards}
    assert by_score["bear_risk"].p_hurdle == by_score["bear_risk"].p_sim > 0.3
    assert np.isnan(by_score["correction_risk"].p_sim)


def test_the_report_shows_both_p_values_and_the_paths_left_out() -> None:
    card = sc.Card("cape", "bear_risk", "A", True, "leading", False)
    card.auc_disc, card.p_disc_us, card.p_sim, card.p_hurdle = 0.71, 0.002, 0.214, 0.214
    card.sim_paths, card.sim_left_out, card.sim_size, card.p_sim_garch = 7500, 2500, 0.051, 0.3
    other = sc.Card("curve_10y3m", "bear_risk", "A", True, "leading", False)
    text = "\n".join(simulated_section(pd.DataFrame([vars(card), vars(other)])))
    row = "| cape | Bear Risk | 0.71 | 0.002 | 0.214 | 0.214 | 7500 | 25.0% | 5.1% | 0.300 |"
    assert row in text
    assert "curve_10y3m" not in text
    assert simulated_section(pd.DataFrame([vars(other)])) == []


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
    return sr.Study(real, plans, tests, weeks, {DISCOVERY: early, "late": ~early}, 2, 7)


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


def test_saved_chunks_are_found_again_by_another_process(
    store: duckdb.DuckDBPyConnection, real: sm.RealMarket, tmp_path: Path
) -> None:
    study = _study(store, real)
    file = tmp_path / "study.pkl"
    file.write_bytes(pickle.dumps(study))
    code = (
        "import pickle, sys; from second_derivative.backtest.simulated_run import study_key; "
        "print(study_key(pickle.load(open(sys.argv[1], 'rb'))))"
    )
    keys = {
        subprocess.run(  # noqa: S603  # our own code
            [sys.executable, "-c", code, str(file)], capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2", "3")
    }  # fmt: skip
    assert len(keys) == 1
    assert sr.study_key(replace(study, seed=8)) != sr.study_key(study)
    plan = study.plans["spx_drawdown"]
    other = replace(plan, spec=plan.spec.model_copy(update={"max_staleness_days": 9}))
    changed = replace(study, plans={**study.plans, "spx_drawdown": other})
    assert sr.study_key(changed) != sr.study_key(study)


def test_samples_are_the_scorecards_years_and_leave_whole_episodes_out() -> None:
    weeks = pd.date_range("1950-01-06", "1999-12-31", freq="W-FRI")
    windows = (
        sc.Window("1973-01", pd.Timestamp("1971-01-08"), pd.Timestamp("1976-01-30")),
        sc.Window("1929-09", pd.Timestamp("1927-09-01"), pd.Timestamp("1954-11-23")),
        sc.Window("1937-03", pd.Timestamp("1935-03-01"), pd.Timestamp("1945-12-31")),
    )
    common = scs.Common([d.date() for d in weeks], pd.DataFrame(), pd.DataFrame(), np.empty(0),
                        np.empty(0), windows, [], pd.Series(dtype="float64"))  # fmt: skip
    got = {k: weeks[v] for k, v in sr.study_samples(common).items()}
    assert set(got) == {DISCOVERY, LOEO + "1973-01", LOEO + "1929-09"}  # 1937 is outside
    assert list(got[DISCOVERY]) == list(weeks)
    for w in windows[:2]:
        assert list(got[LOEO + w.name]) == [d for d in weeks if not w.start <= d <= w.end]


def test_a_path_with_two_events_is_left_out() -> None:
    n = 400
    disc = np.arange(n) < 200
    samples = {DISCOVERY: disc, LOEO + "a": disc & (np.arange(n) > 50)}
    y = np.zeros(n)
    y[60:70] = y[120:130] = y[300:310] = 1.0
    x = np.arange(n, dtype="float64")
    assert np.isnan(sr._path_aucs(x, y, samples)).all()
    y[160:165] = 1.0
    assert np.isfinite(sr._path_aucs(x, y, samples)).all()
    x[160:165] = np.nan  # the third event has no reading
    assert np.isnan(sr._path_aucs(x, y, samples)).all()


def test_the_runner_scores_what_the_scorecard_would(
    store: duckdb.DuckDBPyConnection, real: sm.RealMarket
) -> None:
    """Sign, early-warning weeks and warning flag of one path, against the path itself."""
    weeks = sm.training_weeks(SMALL)
    spec = _spec("follow_through_day")
    w = ft.weekly_feature(store, spec, [d.date() for d in weeks], verify_weeks=1)
    plan = sm.plan_feature(store, spec, w.value.to_numpy(), SMALL)
    signs = {"rebound": 1, "correction_risk": 1, "bear_risk": -1}
    tests = tuple(sr.SimTest(spec.id, s, k, 1, True) for s, k in signs.items())
    whole = np.ones(len(weeks), dtype=bool)
    samples = {DISCOVERY: whole}
    study = sr.Study(real, {spec.id: plan}, tests, weeks, samples, 1, 7)
    chunk = sr.run_paths(study, "bootstrap", 0, 1)
    path = sm.draw_path(real, np.random.default_rng([7, 0, 0]))
    f = sm.path_feature(path, plan, sm.path_inputs(path, [plan]), weeks)
    labels = sm.path_labels(path, weeks)
    near = sm.path_calm(path, weeks)
    assert 0 < near.sum() < len(weeks)
    compared = 0
    for t, test in enumerate(tests):
        (draw,) = chunk.noise[spec.id, test.score]
        y = labels[test.score]
        x = f.tested if test.sign == 1 else 100.0 - f.tested
        has = ~np.isnan(x) & ~np.isnan(y)
        np.testing.assert_array_equal(draw.x, x)
        np.testing.assert_array_equal(draw.y, y)
        event, calm = x[has & (y == 1)], x[has & (y == 0)]
        want = mannwhitneyu(event, calm).statistic / (len(event) * len(calm))
        if np.isfinite(chunk.aucs[0, t, 0]):  # else too few events
            compared += 1
            assert chunk.aucs[0, t, 0] == pytest.approx(want)
        np.testing.assert_array_equal(draw.calm, whole if test.score == "rebound" else near)
    assert compared > 0
    flag = chunk.noise[spec.id, "rebound"][0].flag  # its YAML threshold: value of 1 or more
    known = ~np.isnan(f.value) & ~np.isnan(f.pct)
    np.testing.assert_array_equal(flag[known], f.value[known] >= 1.0)
    assert 0 < flag[known].sum() < known.sum()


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
    control = prepared("spx_drawdown", y)
    ready: dict[str, scs.Prepared | str] = {
        "spx_drawdown": prepared("spx_drawdown", y), "cape": prepared("cape", rare),
        "curve_10y3m": prepared("curve_10y3m", y), "ebp": "no usable data",
        # They read option prices: enough events, but no paths, and no stop.
        "vrp": prepared("vrp", y), "market_mood": prepared("market_mood", y),
        "ma200": replace(control, spec=control.spec.model_copy(update={"tier": "N"})),
    }  # fmt: skip
    # Take the whole small window as discovery.
    study_samples = sr.study_samples
    sr.study_samples = lambda *_: {DISCOVERY: np.ones(n, dtype=bool)}
    try:
        study = sr.build_study(store, ready, common, {"A": 10}, 2, 1, SMALL)
    finally:
        sr.study_samples = study_samples
    assert [(t.indicator, t.score, t.paths) for t in study.tests] == [
        ("spx_drawdown", "bottoming", 10)
    ]
