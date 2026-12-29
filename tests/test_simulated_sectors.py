"""The sector indicators on simulated markets (repair 2 for the sector cards,
spec/decisions.md 2026-12-24): what a path does to the industry files, that an indicator on a
path reads exactly as the pipeline would read that market, the runner, and how the counted p enters
a sector scorecard. All data are made up."""

import argparse
import os
import pickle
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative import cli
from second_derivative.backtest import family
from second_derivative.backtest import sector_scorecards as ss
from second_derivative.backtest import simulated as sm
from second_derivative.backtest import simulated_run as mr
from second_derivative.backtest import simulated_sector_run as sr
from second_derivative.backtest import simulated_sectors as sx
from second_derivative.backtest.sector_features import sector_feature
from second_derivative.backtest.sector_scorecards_report import simulated_section
from second_derivative.backtest.window import Window
from second_derivative.conventions.calendar import asof_cutoff, trading_days
from second_derivative.errors import DataError
from second_derivative.indicators import registry
from second_derivative.indicators.compute import input_refs
from second_derivative.indicators.custom import bsadf_stats
from second_derivative.indicators.registry import SECTOR, load_indicators, series_key
from second_derivative.indicators.schema import IndicatorSpec, WindowSpec
from second_derivative.provenance import code_key
from second_derivative.sectors import inputs as si
from second_derivative.sectors import registry as sector_registry
from second_derivative.sectors.registry import FRENCH_49, SectorConfig
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.validation import panel as pn
from second_derivative.validation import scorecard as sc
from second_derivative.validation.pooled_study import pooled_auc
from second_derivative.validation.simulated_null import DISCOVERY, SimulatedNull

SMALL = Window(
    name="small", fit_start=date(1950, 1, 1), first_test_year=1952, grid_end=date(1956, 12, 28),
    label_as_of=date(1957, 6, 28), samples={},  # the late files are out by then
)  # fmt: skip
END = pd.Timestamp(SMALL.grid_end)
LATE, LATE_START = "Hlth", pd.Timestamp("1952-03-03")  # this industry exists from here
CFGS = (
    SectorConfig(id="energy", name="Energy", industries=("Oil", "Coal"), live="XLE",
                 experimental=False),
    SectorConfig(id="healthcare", name="Healthcare", industries=("Drugs", "Hlth"), live="XLV",
                 experimental=False),
    SectorConfig(id="precious_miners", name="Miners", industries=("Gold",), live="GDX",
                 experimental=False),
)  # fmt: skip
ENERGY, HEALTH, MINERS = CFGS
T_S = {"energy": 0.10, "healthcare": 0.12, "precious_miners": 0.15}
MKT, RF = f"{si.FACTORS}:Mkt-RF", f"{si.FACTORS}:RF"
FAST = sc.Settings(surrogates=99, boot_reps=20, noise_reps=2, noise_rep_surrogates=9,
                   alarm_reps=99, iaaft_iter=10)  # fmt: skip


def _frames(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Store rows, with French's real delays: prices 75-80 days late, gold 35."""
    lags = {si.DAILY: 75, si.FACTORS: 75, si.FIRMS: 80, si.SIZE: 80, si.VW_MONTHLY: 80,
            si.EX_DIV_MONTHLY: 80, si.BE_ME: 181, "worldbank": 35}  # fmt: skip
    out = []
    for sid, raw in series.items():
        s = raw.dropna()
        days = pd.DatetimeIndex(s.index)
        lag = pd.Timedelta(days=lags.get(sid.rsplit(":", 1)[0], 0))
        known = {d: pd.Timestamp(asof_cutoff((d + lag).date())) for d in days.unique()}
        out.append(pd.DataFrame({
            "series_id": sid, "period_date": days, "available_at": [known[d] for d in days],
            "value": s.to_numpy(dtype="float64"), "vintage": pd.NaT, "source": "made up",
        }))  # fmt: skip
    return pd.concat(out, ignore_index=True)


def _write(path: Path, series: dict[str, pd.Series]) -> duckdb.DuckDBPyConnection:
    con = connect(path)
    write_observations(con, _frames(series), datetime(2026, 1, 1, tzinfo=UTC))
    return con


@pytest.fixture(scope="module")
def made_up() -> dict[str, pd.Series]:
    rng = np.random.default_rng(5)
    days = pd.DatetimeIndex(trading_days(date(1946, 1, 2), date(1957, 1, 31)))
    months = pd.date_range("1946-01-01", "1957-01-01", freq="MS")
    n, m = len(days), len(months)
    market = rng.normal(0.03, 0.9, n)
    close = pd.Series(20 * np.exp(np.cumsum(market / 100)), index=days)
    out = {
        "yahoo:^GSPC:close": close, "yahoo:^GSPC:open": close * 1.001,
        "yahoo:^GSPC:volume": pd.Series(1e6, index=days), "yahoo:^IXIC:close": close.loc["1951":],
        MKT: pd.Series(market, index=days), RF: pd.Series(0.01, index=days),
        "worldbank:gold": pd.Series(35 * np.exp(np.cumsum(rng.normal(0, 0.03, m))), index=months),
    }  # fmt: skip
    years = pd.date_range("1946-01-01", "1957-01-01", freq="YS")
    for ind in FRENCH_49:
        keep = LATE_START if ind == LATE else days[0]
        month0 = keep.to_period("M").to_timestamp()
        out[f"{si.DAILY}:{ind}"] = pd.Series(
            0.8 * market + rng.normal(0.01, 1.0, n), index=days
        ).loc[keep:]
        out[f"{si.FIRMS}:{ind}"] = pd.Series(12.0 + rng.integers(0, 9, m), index=months).loc[
            month0:
        ]
        out[f"{si.SIZE}:{ind}"] = pd.Series(rng.uniform(50, 150, m), index=months).loc[month0:]
        ex = pd.Series(rng.normal(0.5, 4.0, m), index=months).loc[month0:]
        out[f"{si.EX_DIV_MONTHLY}:{ind}"] = ex
        out[f"{si.VW_MONTHLY}:{ind}"] = ex + rng.uniform(0.1, 0.9, len(ex))
        out[f"{si.BE_ME}:{ind}"] = pd.Series(rng.uniform(0.3, 1.5, len(years)), index=years).loc[
            keep:
        ]
    return out  # fmt: skip


@pytest.fixture(scope="module")
def store(
    made_up: dict[str, pd.Series], tmp_path_factory: pytest.TempPathFactory
) -> duckdb.DuckDBPyConnection:
    return _write(tmp_path_factory.mktemp("real") / "s.duckdb", made_up)


@pytest.fixture(scope="module")
def data(store: duckdb.DuckDBPyConnection) -> sx.SectorMarket:
    return sx.load_sector_market(store, sm.load_market(store, SMALL), SMALL)


@pytest.fixture(scope="module")
def drawn(data: sx.SectorMarket) -> tuple[sm.MarketPath, sx.SectorPath]:
    path = sm.draw_path(data.market, np.random.default_rng(8))
    return path, sx.draw_sectors(data, path)


@pytest.fixture(scope="module")
def its_store(
    drawn: tuple[sm.MarketPath, sx.SectorPath], tmp_path_factory: pytest.TempPathFactory
) -> duckdb.DuckDBPyConnection:
    """A store holding the path's market, with the real publication delays."""
    p = drawn[1]
    s: dict[str, pd.Series] = {k: p.factors[k] for k in (MKT, RF)} | {"worldbank:gold": p.gold}
    for name, frame in ((si.DAILY, p.daily), (si.FIRMS, p.firms), (si.SIZE, p.size),
                        (si.BE_ME, p.be_me), (si.VW_MONTHLY, p.with_div),
                        (si.EX_DIV_MONTHLY, p.without_div)):  # fmt: skip
        s |= {f"{name}:{c}": frame[c] for c in frame}
    return _write(tmp_path_factory.mktemp("path") / "s.duckdb", s)


def _spec(name: str) -> IndicatorSpec:
    """The indicator with windows short enough for eleven years of data."""
    spec = load_indicators(scopes=SECTOR)[name]
    t: Any = spec.transform
    if getattr(t, "function", "") == "bsadf":
        t = t.model_copy(update={"params": {"min_months": 12, "max_months": 24}})
    elif name == "sg__market_value_share_z10y":
        t = t.model_copy(update={"window": WindowSpec(periods=12)})
    return spec.model_copy(update={"min_history_months": 12, "transform": t})


def _identity(data: sx.SectorMarket) -> sx.SectorPath:
    """The path that draws every real day in order."""
    real = data.market
    n = len(real.days) - real.first
    same = np.arange(n) % real.pool
    path = sm.build_path(real, same, real.r_spx[same], np.random.default_rng(0))
    return sx.draw_sectors(data, path)


# --- What a path does to the industry files -----------------------------------------------------


def test_the_real_days_give_back_the_real_files(data: sx.SectorMarket) -> None:
    p = _identity(data)
    for got, want in ((p.size, data.size), (p.be_me, data.be_me), (p.with_div, data.with_div),
                      (p.without_div, data.without_div), (p.firms, data.firms)):  # fmt: skip
        pd.testing.assert_frame_equal(got, want, rtol=1e-9)
    pd.testing.assert_series_equal(p.gold, data.gold, rtol=1e-9, check_names=False)
    pd.testing.assert_frame_equal(p.daily, data.market.panel, rtol=1e-9, check_index_type=False)


def test_nothing_after_the_grid_end_is_kept(
    data: sx.SectorMarket, drawn: tuple[sm.MarketPath, sx.SectorPath]
) -> None:
    for x in (data, drawn[1]):
        for name in ("firms", "size", "be_me", "with_div", "without_div", "gold"):
            assert getattr(x, name).index[-1] <= END, name


def test_firm_size_and_valuation_follow_the_paths_price_and_dollars_stay_real(
    data: sx.SectorMarket, drawn: tuple[sm.MarketPath, sx.SectorPath], made_up: dict[str, pd.Series]
) -> None:
    """One industry worked out day by day from the drawn days."""
    path, p = drawn
    days = data.market.days[data.market.first :][: data.market.pool]
    total = made_up[f"{si.DAILY}:Oil"].reindex(days) / 100
    ex, vw = made_up[f"{si.EX_DIV_MONTHLY}:Oil"] / 100, made_up[f"{si.VW_MONTHLY}:Oil"] / 100
    month = days.to_period("M").to_timestamp()
    in_month = pd.Series(1, index=days).groupby(month).size()
    dividend = {d: (vw - ex)[m] / in_month[m] for d, m in zip(days, month, strict=True)}
    real_price, its_price = 1.0, 1.0
    scale = {}  # simulated over real price at the end of each month
    for k, d in enumerate(days):
        source = days[path.drawn[k]]
        real_price *= 1 + total[d] - dividend[d]
        its_price *= 1 + total[source] - dividend[source]
        scale[month[k]] = its_price / real_price
    assert max(scale.values()) / min(scale.values()) > 1.5  # the path did wander off
    for m in (pd.Timestamp("1950-01-01"), pd.Timestamp("1952-07-01"), pd.Timestamp("1956-12-01")):
        start = scale.get(m - pd.DateOffset(months=1), 1.0)
        assert p.size["Oil"][m] == pytest.approx(made_up[f"{si.SIZE}:Oil"][m] * start)
        move = (1 + ex[m]) * scale[m] / start - 1
        assert p.without_div["Oil"][m] == pytest.approx(100 * move)
        # The same dollars paid on a price `start` times the real one.
        assert p.with_div["Oil"][m] == pytest.approx(100 * (move + (vw - ex)[m] / start))
    y = pd.Timestamp("1955-01-01")
    assert p.be_me["Oil"][y] == pytest.approx(
        made_up[f"{si.BE_ME}:Oil"][y] / scale[pd.Timestamp("1954-12-01")]
    )
    early = slice(None, "1949-12-01")
    pd.testing.assert_frame_equal(p.size.loc[early], data.size.loc[early])
    pd.testing.assert_frame_equal(p.firms, data.firms)


def test_a_filled_day_brings_the_dividends_of_the_day_its_residual_came_from(
    data: sx.SectorMarket, drawn: tuple[sm.MarketPath, sx.SectorPath]
) -> None:
    out, source = sm.industry_draws(drawn[0])
    j = list(data.size.columns).index(LATE)
    exists = ~np.isnan(data.market.r_ind[:, j])
    lost = ~exists[drawn[0].drawn[: data.market.pool]]
    assert 0.2 < lost.mean() < 0.6
    assert exists[source[:, j]].all()  # never a day without this industry
    known = ~np.isnan(out[:, j])
    kept = known & ~lost
    np.testing.assert_array_equal(source[kept, j], drawn[0].drawn[: data.market.pool][kept])
    whole = data.market.r_mkt + data.market.r_rf
    d, s = drawn[0].drawn[: data.market.pool][known & lost], source[known & lost, j]
    np.testing.assert_allclose(
        out[known & lost, j], whole[d] + data.market.r_ind[s, j] - whole[s], rtol=1e-12
    )
    assert np.nanmin(data.paid[exists, j]) > 0
    # Its price, and so its firm size, loses the dividends of those same days.
    its = np.where(known, np.log1p(out[:, j] / 100 - data.paid[source[:, j], j]), 0.0)
    real = np.where(exists, np.log1p(data.market.r_ind[:, j] / 100 - data.paid[:, j]), 0.0)
    month = data.months[data.month_of_day]
    gap = pd.Series(np.cumsum(its) - np.cumsum(real), index=month).groupby(level=0).last()
    ratio = (drawn[1].size[LATE] / data.size[LATE]).loc["1952-04-01":]
    np.testing.assert_allclose(ratio, np.exp(gap.shift(1).loc["1952-04-01":]), rtol=1e-9)


def test_gold_moves_with_the_days_drawn_and_not_before_1950(
    data: sx.SectorMarket, drawn: tuple[sm.MarketPath, sx.SectorPath], made_up: dict[str, pd.Series]
) -> None:
    path, p = drawn
    gold = made_up["worldbank:gold"].loc[:END]
    np.testing.assert_array_equal(p.gold.loc[:"1949"], gold.loc[:"1949"])
    days = data.market.days[data.market.first :][: data.market.pool]
    mid = pd.DatetimeIndex(gold.index) + pd.Timedelta(days=15)
    line = np.interp(days.to_julian_date(), mid.to_julian_date(), np.log(gold))
    step = np.r_[0.0, np.diff(line)]
    month = days.to_period("M").to_timestamp()

    def monthly(steps: np.ndarray) -> pd.Series:
        return pd.Series(np.exp(np.cumsum(steps)), index=days).groupby(month).mean()

    want = gold.loc["1950":] * monthly(step[path.drawn[: len(days)]]) / monthly(step)
    np.testing.assert_allclose(p.gold.loc["1950":], want, rtol=1e-9)
    assert (p.gold / gold).std() > 0.02


# --- Reading a path as the pipeline reads a store ----------------------------------------------

GRID = ss.grid(SMALL.grid_end)
DATES = pd.DatetimeIndex(GRID)
EVERY = np.arange(len(GRID))
READ = (
    ("sg__sector_drawdown_52_week_high", ENERGY, "by_period"),
    ("sg__sector_200_day_average_days_below", HEALTH, "by_period"),
    ("sg__relative_strength_12m", HEALTH, "by_period"),  # sector and market
    ("sg__relative_valuation_vs_market", ENERGY, "by_period"),  # yearly
    ("sg__dividend_yield_vs_market", ENERGY, "by_period"),
    ("sg__net_issuance_12m", HEALTH, "by_period"),
    ("sg__firm_share_growth_3y", ENERGY, "by_period"),
    ("sg__market_value_share_z10y", HEALTH, "by_period"),
    ("sg__explosive_price_test_sector_price", ENERGY, "month_in_progress"),
    ("precious_miners__miners_gold_ratio", MINERS, "gold"),
    ("sg__sector_days_below_200_day", ENERGY, "by_period"),  # rests at 0
)


@pytest.mark.parametrize(("name", "cfg", "how"), READ, ids=[r[0] for r in READ])
def test_a_path_reads_as_the_pipeline_reads_that_market(
    name: str, cfg: SectorConfig, how: str, store: duckdb.DuckDBPyConnection,
    drawn: tuple[sm.MarketPath, sx.SectorPath], its_store: duckdb.DuckDBPyConnection,
) -> None:  # fmt: skip
    p = drawn[1]
    spec = _spec(name)
    market, levels = sx.path_levels(p, [cfg])
    plan = sx.plan_reading(store, spec, cfg, p, levels[cfg.id], market, GRID, {})
    assert plan.how == how
    got = sx.read_path(plan, p, levels[cfg.id], market, EVERY)
    want = sector_feature(its_store, spec, cfg, GRID, verify_weeks=1)
    assert np.isfinite(got.pct).sum() > 100
    np.testing.assert_allclose(got.value, want.value.to_numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(got.pct, want.pct.to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(got.tested, want.tested.to_numpy(), rtol=1e-9)
    some = EVERY[::4]  # a study reads month ends only
    few = sx.read_path(plan, p, levels[cfg.id], market, some)
    np.testing.assert_array_equal(few.pct, got.pct[some])
    np.testing.assert_array_equal(few.tested, got.tested[some])


def test_later_days_change_no_earlier_reading(
    store: duckdb.DuckDBPyConnection, data: sx.SectorMarket
) -> None:
    real = data.market
    cut = pd.Timestamp("1954-06-30")
    path = sm.draw_path(real, np.random.default_rng(9))
    late = np.asarray(real.days[real.first :] > cut)
    other = np.where(late, (path.drawn + 400) % real.pool, path.drawn)
    changed = sm.build_path(real, other, real.r_spx[other], np.random.default_rng(0))
    # The same random fills of the young industry on both, or they would differ from its start.
    changed = replace(changed, industry_seed=path.industry_seed)
    p, q = sx.draw_sectors(data, path), sx.draw_sectors(data, changed)
    early = np.asarray(cut >= DATES)
    for name, cfg, _ in READ:
        spec = _spec(name)
        read = []
        for x in (p, q):
            market, levels = sx.path_levels(x, [cfg])
            plan = sx.plan_reading(store, spec, cfg, x, levels[cfg.id], market, GRID, {})
            read.append(sx.read_path(plan, x, levels[cfg.id], market, EVERY).pct)
        np.testing.assert_allclose(read[0][early], read[1][early], rtol=1e-9, err_msg=name)
        if name != "sg__firm_share_growth_3y":  # firm counts stay real
            assert not np.allclose(read[0], read[1], equal_nan=True), name


def test_a_path_with_other_dates_than_planned_is_refused(
    store: duckdb.DuckDBPyConnection, drawn: tuple[sm.MarketPath, sx.SectorPath]
) -> None:
    p = drawn[1]
    for name, cfg in ((READ[0][0], ENERGY), (READ[8][0], ENERGY), (READ[9][0], MINERS)):
        market, levels = sx.path_levels(p, [cfg])
        level = levels[cfg.id]
        plan = sx.plan_reading(store, _spec(name), cfg, p, level, market, GRID, {})
        with pytest.raises(DataError, match="other dates than planned"):
            sx.read_path(plan, p, level.drop(level.index[900]), market, EVERY)


def test_an_indicator_with_a_new_kind_of_input_is_refused(
    store: duckdb.DuckDBPyConnection, drawn: tuple[sm.MarketPath, sx.SectorPath]
) -> None:
    spec = _spec("precious_miners__miners_gold_ratio")
    t = spec.transform.model_copy(update={"function": "something_else"})
    p = drawn[1]
    market, levels = sx.path_levels(p, [MINERS])
    with pytest.raises(DataError, match="no rule for its other inputs"):
        sx.plan_reading(store, spec.model_copy(update={"transform": t}), MINERS, p,
                        levels["precious_miners"], market, GRID, {})  # fmt: skip
    with pytest.raises(DataError, match="no path for it"):
        sx.sector_input(p, "short_interest", MINERS)


def test_every_sector_indicator_made_from_stock_prices_is_simulated() -> None:
    made_of_prices = ("sector", "prices:", "french:", "shiller:", "finra:", "goyal:")
    for k, spec in load_indicators(scopes=SECTOR).items():
        if any(series_key(r).startswith(made_of_prices) for r in input_refs(spec)):
            assert sx.reads_sector_prices(spec), k


def test_the_last_explosive_price_statistic_equals_the_whole_series_one() -> None:
    rng = np.random.default_rng(3)
    z = np.cumsum(rng.normal(size=(6, 41)), axis=1)
    want = [bsadf_stats(row, 12, 40)[-1] for row in z]
    np.testing.assert_allclose(sx._last_bsadf(z, 12), want, rtol=1e-9)


REAL_DISCOVERY = pn.DISCOVERY  # read before `_years` moves it


# --- The runner ---------------------------------------------------------------------------------

TESTED = {
    ("sg__sector_drawdown_52_week_high", "sector_correction_risk"),
    ("sg__sector_drawdown_52_week_high", "sector_bottoming"),
    ("sg__relative_strength_12m", "sector_relative_risk"),
    ("sg__sector_days_below_200_day", "sector_correction_risk"),  # rests at 0
}


@pytest.fixture(scope="module", autouse=True)
def _years() -> Iterator[None]:
    """The made-up market lives in 1950-1956: move the samples there."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sm, "OPEN_FROM", pd.Timestamp("1950-01-01"))  # the made-up opens are real
        m.setattr(pn, "DISCOVERY", (1951, 1954))
        m.setattr(pn, "TRAINING", (1951, 1956))
        yield


def _panels(con: duckdb.DuckDBPyConnection) -> tuple[dict[str, Any], dict[sr.Key, Any]]:
    """The pipeline's own panels from a store, and the indicators used."""
    specs = {i: _spec(i) for i, _ in TESTED}
    inputs = ss.load_sector_inputs(con, CFGS, T_S, DATES, SMALL.grid_end)
    feats: sr.Feats = {}
    for i, spec in specs.items():
        for c in CFGS:
            f = sector_feature(con, spec, c, GRID, verify_weeks=1)
            feats[i, c.id] = (f.value, f.pct, f.path)
    return specs, {k: ss.build_panel(specs[k[0]], k[1], feats, inputs, DATES) for k in TESTED}


@pytest.fixture(scope="module")
def real_panels(store: duckdb.DuckDBPyConnection) -> tuple[dict[str, Any], dict[sr.Key, Any]]:
    return _panels(store)


@pytest.fixture(scope="module")
def study(
    store: duckdb.DuckDBPyConnection, real_panels: tuple[dict[str, Any], dict[sr.Key, Any]]
) -> sr.SectorStudy:
    specs, panels = real_panels
    tiers = {s.tier: 6 for s in specs.values()}
    return sr.build_study(store, panels, specs, CFGS, T_S, tiers, FAST, 7, SMALL)


def test_a_paths_panels_are_the_pipelines(
    study: sr.SectorStudy, drawn: tuple[sm.MarketPath, sx.SectorPath],
    its_store: duckdb.DuckDBPyConnection,
) -> None:  # fmt: skip
    """Signs, labels, early-warning weeks, flags and the sectors of each test."""
    _, want = _panels(its_store)
    got = sr.path_panels(study, drawn[1], study.tests, EVERY)
    assert set(got) == TESTED
    for k, g in got.items():
        w = want[k]
        assert g.codes == w.codes
        assert g.horizon_months == w.horizon_months
        np.testing.assert_allclose(g.x, w.x, rtol=1e-9)
        for name in ("y", "calm", "flag"):
            np.testing.assert_array_equal(getattr(g, name), getattr(w, name))
        assert len(np.unique(g.y[~np.isnan(g.y)])) == 2


def test_the_runner_scores_each_sample_as_the_scorecard_would(study: sr.SectorStudy) -> None:
    """Each AUC against `pooled_m3` on the path's own panel, leave-one-out windows included."""
    chunk = sr.run_chunk(study, ("aucs", 0, 2))
    names = study.samples
    assert names[0] == DISCOVERY
    assert len(names) > 3
    rng = np.random.default_rng(0)
    one = replace(FAST, surrogates=1)
    compared = 0
    for i in range(2):
        panels = sr.path_panels(study, sr._draw(study, i), study.tests, EVERY)
        for k, t in enumerate(study.tests):
            p = panels[t.indicator, t.score]
            disc = pn._rows(p, *pn.DISCOVERY)
            masks = {DISCOVERY: disc}
            for j, code in enumerate(p.codes):
                for w in study.windows[code]:
                    m = disc.copy()
                    m[(p.dates >= w.start) & (p.dates <= w.end), j] = False
                    masks[pn.window_name(code, w)] = m
            for name, m in masks.items():
                got = chunk.aucs[i, k, names.index(name)]
                if np.isnan(got):
                    continue
                compared += 1
                assert got == pytest.approx(pn.pooled_m3(p, m, one, rng)[0], rel=1e-12), name
    assert compared > 12


def test_a_path_with_two_events_is_left_out(study: sr.SectorStudy) -> None:
    month = np.flatnonzero(pn.month_ends(DATES))
    d = DATES[month]
    n = len(d)
    y = np.zeros((n, 1))
    for start in ("1951-03", "1953-02", "1955-06"):
        y[int(d.searchsorted(pd.Timestamp(start))), 0] = 1.0
    x = np.linspace(0, 100, n)[:, None]
    p = pn.Panel(("energy",), d, x, y, np.ones((n, 1), bool), np.zeros((n, 1)), 12,
                 (study.windows["energy"],))  # fmt: skip
    names = study.samples
    assert np.isnan(sr.panel_aucs(p, study)).all()  # its third event is after the tested years
    y[int(d.searchsorted(pd.Timestamp("1954-05"))), 0] = 1.0
    three = dict(zip(names, sr.panel_aucs(replace(p, y=y), study), strict=True))
    assert np.isfinite(three[DISCOVERY])


def test_only_price_based_tests_with_enough_events_are_simulated(
    store: duckdb.DuckDBPyConnection, study: sr.SectorStudy,
    real_panels: tuple[dict[str, Any], dict[sr.Key, Any]],
) -> None:  # fmt: skip
    specs, panels = dict(real_panels[0]), real_panels[1]
    few, name = dict(panels), "sg__relative_strength_12m"
    p = few[name, "sector_relative_risk"]
    few[name, "sector_relative_risk"] = replace(p, y=np.where(p.y == 1, 0.0, p.y))
    few["sg__sector_drawdown_52_week_high", "sector_bottoming"] = "no feature"
    rate = load_indicators(scopes=SECTOR)["staples__10_year_yield"]
    few[rate.id, "sector_correction_risk"] = p
    specs[rate.id] = rate
    tiers = {s.tier: 6 for s in specs.values()}
    got = sr.build_study(store, few, specs, CFGS, T_S, tiers, FAST, 7, SMALL)
    assert [(t.indicator, t.score) for t in got.tests] == [
        ("sg__sector_days_below_200_day", "sector_correction_risk"),
        ("sg__sector_drawdown_52_week_high", "sector_correction_risk"),
    ]
    assert {t.paths for t in study.tests} == {6}


def test_paths_do_not_depend_on_chunks_workers_or_saved_files(
    study: sr.SectorStudy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fewer = replace(study.tests[-1], paths=4)
    s = replace(study, tests=(*study.tests[:-1], fewer))
    whole = sr.run_chunk(s, ("aucs", 0, 6)).aucs
    assert np.isnan(whole[4:, -1]).all()
    assert not np.array_equal(whole[0], whole[1], equal_nan=True)
    monkeypatch.setattr(sr, "CHUNK", 2)
    monkeypatch.setattr(mr, "CHUNK", 2)
    first = sr.run_study(s, 3, tmp_path)
    (folder,) = tmp_path.iterdir()
    assert len(list(folder.iterdir())) == 2 + 3  # two noise paths, three chunks
    again = sr.run_study(s, 1, tmp_path)
    scored = 0
    for k, t in enumerate(s.tests):
        null = first[t.indicator, t.score]
        got = null.aucs.aucs
        np.testing.assert_array_equal(got[DISCOVERY], whole[: t.paths, k, 0])
        own = {pn.window_name(c, w) for c in t.sectors for w in s.windows[c]}
        assert set(got) == {DISCOVERY} | own
        noise = [sr.run_chunk(s, ("noise", i, i + 1)).draws for i in range(2)]
        assert null.draws == tuple(d for n in noise for d in n.get((t.indicator, t.score), ()))
        scored += len(null.draws)
        assert again[t.indicator, t.score].draws == null.draws
    assert scored > 0
    assert sr.run_study(replace(s, tests=()), 1) == {}


def test_a_noise_path_is_scored_on_its_own_labels(study: sr.SectorStudy) -> None:
    t = study.tests[0]
    chunk = sr.run_chunk(replace(study, tests=(t,)), ("noise", 1, 2))
    (d,) = chunk.draws[t.indicator, t.score]
    p = sr.path_panels(study, sr._draw(study, 1), (t,), EVERY)[t.indicator, t.score]
    rng = np.random.default_rng([study.seed, sr.NOISE_STREAM, 1, 0])
    assert d.path == 1
    assert d.skill == pn.skill(p, FAST.boot_reps, rng)
    assert d.replication is None  # only a holdout draw has one
    assert d.stability == sc._stability(pn._stability_aucs(p))


def test_a_saved_study_is_found_again_by_another_process(
    study: sr.SectorStudy, tmp_path: Path
) -> None:
    file = tmp_path / "study.pkl"
    file.write_bytes(pickle.dumps(study))
    code = (
        "import pickle, sys; from second_derivative.backtest import simulated_sector_run as sr; "
        "print(sr.study_key(pickle.load(open(sys.argv[1], 'rb'))))"
    )
    keys = {
        subprocess.run(  # noqa: S603  # our own code
            [sys.executable, "-c", code, str(file)], capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2")
    }  # fmt: skip
    assert len(keys) == 1
    key = sr.study_key(study)
    assert sr.study_key(replace(study, seed=8)) != key
    r = study.readings["sg__relative_strength_12m", "energy"]
    longer = r.spec.model_copy(update={"min_history_months": 13})
    for other in (replace(r, at=r.at - 1), replace(r, spec=longer)):
        readings = {**study.readings, ("sg__relative_strength_12m", "energy"): other}
        assert sr.study_key(replace(study, readings=readings)) != key


# --- The scorecard ------------------------------------------------------------------------------


def _signal(m: int = 2) -> pn.Panel:
    """Sectors whose feature follows their own outcome, over the real grid years."""
    dates = pd.date_range("1930-01-03", "1999-12-31", freq="W-FRI")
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
    w = (sc.Window("1980-01", pd.Timestamp("1978-01-01"), pd.Timestamp("1981-12-31")),)
    return pn.Panel(tuple(f"s{j}" for j in range(m)), dates, x, y, np.ones((n, m), bool),
                    (x >= 80).astype(float), 12, (w,) * m)  # fmt: skip


@pytest.fixture
def _real_years(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pn, "DISCOVERY", REAL_DISCOVERY)
    monkeypatch.setattr(pn, "TRAINING", (1970, 1999))


NAMES = (DISCOVERY, "loeo:s0 1980-01", "loeo:s1 1980-01")
EASY, HARD = np.linspace(0.3, 0.6, 99), np.linspace(0.99, 1.0, 99)
SKILL = sc.Skill(0.7, 0.1, 0.3, (0.6, 0.8), 0.1, 0.4, 0.5, 0.6, 0.2)


def _null(**hard: np.ndarray) -> pn.PanelNull:
    draws = tuple(pn.ScoredDraw(i, SKILL, 0.5) for i in range(3))
    return pn.PanelNull(SimulatedNull({n: hard.get(n, EASY) for n in NAMES}), draws)


def _card(sim: pn.PanelNull | None, p: pn.Panel | None = None) -> sc.Card:
    card = sc.Card("x", "sector_correction_risk", "A", True, "leading", False)
    return pn.run_panel_card(card, p or _signal(), FAST, np.random.default_rng(1), sim)


@pytest.mark.usefixtures("_real_years")
def test_a_card_takes_the_larger_p_everywhere() -> None:
    plain = _card(None)
    passed = _card(_null(discovery=np.r_[EASY, np.nan]))
    assert plain.p_hurdle == plain.p_disc_us < 0.02
    assert np.isnan(plain.p_sim)
    assert passed.p_sim == pytest.approx(0.01)
    assert (passed.sim_paths, passed.sim_left_out) == (99, 1)
    assert passed.p_hurdle == max(passed.p_sim, passed.p_disc_us)
    assert (passed.replication, passed.confirm_p) == (0.0, 1.0)
    assert not passed.rests_on_one_episode
    failed = _card(_null(discovery=HARD))
    assert failed.p_disc_us == plain.p_disc_us
    assert failed.p_hurdle == failed.p_sim > 0.5
    alone = _card(_null(**{"loeo:s1 1980-01": HARD}))
    assert alone.rests_on_one_episode
    assert alone.loeo_worst == "s1 1980-01"


@pytest.mark.usefixtures("_real_years")
def test_both_p_values_rest_on_the_same_weeks_from_1950() -> None:
    """Before 1950 every path holds the real data, so those years must not enter either p."""
    p = _signal()
    y = p.y.copy()
    old = np.asarray(p.dates.year < 1950)
    y[old] = 1.0 - y[old]  # the reverse of the signal, before the paths start
    sim = _null()
    plain, other = _card(sim, p), _card(sim, replace(p, y=y))
    rows = np.asarray(p.dates.year >= 1950)[:, None] & pn.month_ends(p.dates)[:, None]
    assert other.auc_disc == pytest.approx(pooled_auc(p.x, p.y, np.repeat(rows, 2, axis=1)))
    assert (other.auc_disc, other.p_disc_us, other.p_sim) == (
        plain.auc_disc, plain.p_disc_us, plain.p_sim)  # fmt: skip


def test_the_noise_line_comes_from_the_paths_scores() -> None:
    draws = tuple(pn.ScoredDraw(i, replace(SKILL, auc10=0.5 + i / 100), 0.5) for i in range(21))
    line = pn.simulated_noise_line(pn.PanelNull(SimulatedNull({}), draws))
    assert line == pytest.approx(sc.raw_score(draws[19].skill, 0.5, 0.0))  # 19 of 20 steps up
    with pytest.raises(DataError, match="no noise draw"):
        pn.simulated_noise_line(pn.PanelNull(SimulatedNull({}), ()))


@pytest.mark.usefixtures("_real_years")
def test_each_job_gets_its_own_simulated_markets_and_controls_none() -> None:
    spec = load_indicators(scopes=SECTOR)["sg__relative_strength_12m"]
    p = _signal()
    inputs = {
        c: ss.SectorInputs(dict.fromkeys(ss.HORIZON, p.y[:, j]),
                           dict.fromkeys(ss.HORIZON, p.calm[:, j]), p.windows[j], p.x[:, j])
        for j, c in enumerate(p.codes)
    }  # fmt: skip
    a, b = (spec.id, "sector_relative_risk"), (spec.id, "sector_relative_opportunity")
    null = _null(discovery=HARD)
    _, jobs = ss.panel_jobs({a: p, b: p}, {spec.id: spec}, inputs, p.dates, FAST,
                            {"A": 9, "B": 9}, 1, nulls={a: null})  # fmt: skip
    got = {(j.card.indicator, j.card.score): j.sim for j in jobs if not j.card.control}
    assert got[a] is null
    assert got[b] is None
    controls = [j for j in jobs if j.card.control]
    assert controls
    assert all(j.sim is None for j in controls)
    mine = next(j for j in jobs if j.sim is not None)
    card = ss.run_one(mine)
    assert card.p_hurdle == card.p_sim > 0.5


def test_the_report_shows_both_p_values() -> None:
    card = sc.Card("sg__x", "sector_bottoming", "A", True, "leading", False)
    card.auc_disc, card.p_disc_us, card.p_sim, card.p_hurdle = 0.71, 0.002, 0.214, 0.214
    card.sim_paths, card.sim_left_out, card.sim_size = 7500, 2500, 0.051
    other = sc.Card("rate", "sector_bottoming", "B", True, "leading", False)
    text = "\n".join(simulated_section(pd.DataFrame([vars(card), vars(other)])))
    assert (
        "| sg__x | Sector Bottoming | 0.71 | 0.002 | 0.214 | 0.214 | 7500 | 25.0% | 5.1% |" in text
    )
    assert "GARCH" not in text
    assert "| rate |" not in text
    assert simulated_section(pd.DataFrame([vars(other)])) == []


def _git(repo: Path, *args: str) -> None:
    who = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    subprocess.run(["git", *who, *args], cwd=repo, check=True, capture_output=True)  # noqa: S603, S607


def test_saved_work_is_named_by_the_committed_code_alone(tmp_path: Path) -> None:
    assert code_key(tmp_path) is None  # no checkout
    for name in ("src/a.py", "config/b.yaml", "uv.lock", "reports/r.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("1")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "one")
    keys = [code_key(tmp_path)]
    assert keys[0] is not None
    (tmp_path / "reports/r.md").write_text("2")
    assert code_key(tmp_path) == keys[0]
    _git(tmp_path, "commit", "-qam", "a new report")
    assert code_key(tmp_path) == keys[0]
    for name in ("src/a.py", "config/b.yaml", "uv.lock", "src/new.py"):
        (tmp_path / name).write_text("2")
        assert code_key(tmp_path) is None, name
        assert code_key(tmp_path / "src") is None, name  # also from a folder inside it
        _git(tmp_path, "add", ".")
        _git(tmp_path, "commit", "-q", "-m", name)
        keys.append(code_key(tmp_path))
    assert None not in keys
    assert len(set(keys)) == 5


# --- The command --------------------------------------------------------------------------------


@pytest.mark.parametrize("fair", [True, False])
def test_the_command_checks_the_paths_before_any_card_is_compared(
    fair: bool, made_up: dict[str, pd.Series], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sd sector-scorecards` on the made-up market, with stand-ins for the paths and the cards:
    both batches ask for the same paths in the same folder, each card is handed its own, and a
    simulated p that is off on held-back paths stops the run before any card."""
    _write(tmp_path / "second_derivative.duckdb", made_up).close()
    out = tmp_path / "repo" / "reports"
    monkeypatch.setattr(cli, "SECTOR_SCORECARDS_REPORT", out / "v{batch}.md")
    monkeypatch.setattr(cli, "SECTOR_SCORECARDS_CSV", out / "v{batch}.csv")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    specs = {i: _spec(i) for i, _ in TESTED}
    monkeypatch.setattr(registry, "load_indicators", lambda **_: specs)
    monkeypatch.setattr(sector_registry, "load_sectors", lambda: list(CFGS))
    monkeypatch.setattr(sector_registry, "load_thresholds", lambda: T_S)
    # A checkout that tracks the reports: batch 1 rewrites its own, and batch 2 must still find
    # the saved paths.
    repo = tmp_path / "repo"
    for name in ("src/a.py", "config/b.yaml", "uv.lock", "reports/v1.md", "reports/v1.csv"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("before")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "x")
    monkeypatch.setattr(cli, "code_key", lambda: code_key(repo))
    key = code_key(repo)
    assert key is not None
    rng = np.random.default_rng(1)
    asked: list[tuple[str, Path | None, set[sr.Key]]] = []
    handed: list[tuple[set[sr.Key], set[sr.Key]]] = []

    def run_study(
        study: sr.SectorStudy, workers: int, checkpoint: Path | None
    ) -> dict[sr.Key, pn.PanelNull]:
        keys = {(t.indicator, t.score) for t in study.tests}
        asked.append((sr.study_key(study), checkpoint, keys))
        aucs = rng.normal(0.5, 0.1, 10_000)
        if not fair:
            aucs[5_000:] += 0.1
        return {k: pn.PanelNull(SimulatedNull({DISCOVERY: aucs}), ()) for k in keys}

    def run_all(panels: dict[sr.Key, Any], *args: Any) -> list[sc.Card]:
        handed.append((set(panels), set(args[-1])))
        return [sc.Card(i, s, "B", True, "leading", False, status="stand-in") for i, s in panels]

    monkeypatch.setattr(sr, "run_study", run_study)
    monkeypatch.setattr(ss, "run_all", run_all)
    where = family.folder(tmp_path, key)
    if fair:
        # One family over three runs: the first ones save their p values and write no report.
        for batch in (1, 2):
            with pytest.raises(DataError, match=r"no report written.*`sd scorecards`"):
                cli._sector_scorecards(argparse.Namespace(batch=batch, workers=2, seed=1))
        assert (out / "v1.md").read_text() == "before"
        assert not (out / "v2.md").exists()
        assert {f.stem for f in where.iterdir()} == {"sectors-1", "sectors-2"}
        family.save(where, "market", [])
        asked.clear()
        handed.clear()
    for batch in (1, 2):
        args = argparse.Namespace(batch=batch, workers=2, seed=1)
        if not fair:
            with pytest.raises(DataError, match="check 2"):
                cli._sector_scorecards(args)
            break
        assert cli._sector_scorecards(args) == 0
        assert (out / f"v{batch}.md").exists()
    if not fair:
        assert handed == []
        assert {f.read_text() for f in out.iterdir()} == {"before"}
        return
    assert asked[0] == asked[1]
    assert asked[0][1] == tmp_path / "checkpoints" / "simulated_sectors" / key
    first, second = (panels for panels, _ in handed)
    assert first
    assert second
    assert not first & second
    assert all(keys == asked[0][2] for _, keys in handed)
    assert asked[0][2] <= first | second
