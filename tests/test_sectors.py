"""Sector configs, history and labels (spec/09b, phase 3b step 1)."""

import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import sectors_report as sr
from second_derivative.backtest.labels import bottoming_label, drawdown_episodes
from second_derivative.errors import ConfigError, DataError
from second_derivative.sectors import history as h
from second_derivative.sectors import labels as lb
from second_derivative.sectors.registry import SectorConfig, load_sectors, load_thresholds

# --- configs ----------------------------------------------------------------------------------


def test_real_sector_configs_load() -> None:
    sectors = load_sectors()
    ids = {s.id for s in sectors}
    assert len(sectors) == 15
    assert {"semis", "energy", "staples", "ai_infra"} <= ids
    # the two loose proxies are listed but not tested (phase 3b plan)
    assert {s.id for s in sectors if s.experimental} == {"ai_infra", "big_tech"}


def test_real_market_exposures_follow_the_preregistered_rules() -> None:
    # Owner, 2026-12-08 (spec/decisions.md): a market sell-off raises every sector's Correction
    # Risk (monetary left out for energy and gold miners); Bottoming and Rebound follow the
    # market's; Opportunity is the mirror of Relative Risk at both horizons; defensives trail the
    # market less when credit is stressed.
    for c in (s for s in load_sectors() if not s.experimental):
        e = c.market_exposures
        corr = e["sector_correction_risk"]
        assert corr.pop("monetary") == (0 if c.id in ("energy", "precious_miners") else 1)
        assert set(corr.values()) == {1}
        assert set(e["sector_bottoming"].values()) == set(e["sector_rebound"].values()) == {1}
        rel = e["sector_relative_risk"]
        for opp in ("sector_relative_opportunity", "sector_long_run_opportunity"):
            assert e[opp] == {k: -v for k, v in rel.items()}
        if c.id in ("staples", "healthcare", "utilities", "precious_miners"):
            assert rel["credit"] == -1
        if c.id in ("semis", "software"):
            assert set(rel.values()) == {1}


@pytest.mark.parametrize(
    ("exposures", "match"),
    [
        ("{}", "market_exposures missing"),
        ("{sector_rebound: {credit: 2}}", "market_exposures"),
        ("{sector_rebound: {weather: 1}}", "market_exposures"),
        ("{sector_rebound: {credit: 0}}", "every sign is 0"),
    ],
)
def test_config_rejects_bad_market_exposures(tmp_path: Path, exposures: str, match: str) -> None:
    (tmp_path / "x.yaml").write_text(
        "id: x\nname: X\nindustries: [Oil]\nlive: XLE\nexperimental: false\n"
        f"market_exposures: {exposures}\n"
    )
    with pytest.raises(ConfigError, match=match):
        load_sectors(tmp_path)


def test_experimental_sector_takes_no_market_exposures(tmp_path: Path) -> None:
    (tmp_path / "x.yaml").write_text(
        "id: x\nname: X\nindustries: [Oil]\nlive: XLE\nexperimental: true\n"
        "market_exposures: {sector_rebound: {credit: 1}}\n"
    )
    with pytest.raises(ConfigError, match="experimental"):
        load_sectors(tmp_path)


def test_config_rejects_unknown_industry_and_wrong_id(tmp_path: Path) -> None:
    (tmp_path / "x.yaml").write_text(
        "id: x\nname: X\nindustries: [Chipz]\nlive: none\nexperimental: false\n"
    )
    with pytest.raises(ConfigError, match="Chipz"):
        load_sectors(tmp_path)
    (tmp_path / "x.yaml").write_text(
        "id: y\nname: X\nindustries: [Chips]\nlive: none\nexperimental: false\n"
    )
    with pytest.raises(ConfigError, match="file name"):
        load_sectors(tmp_path)


# --- history ----------------------------------------------------------------------------------

MONTHS = pd.DatetimeIndex(["2000-01-01", "2000-02-01", "2000-03-01"])


def test_weights_follow_market_cap_and_the_ten_firm_entry_rule() -> None:
    firms = pd.DataFrame({"A": [20.0, 20.0, 20.0], "B": [5.0, 10.0, 8.0]}, index=MONTHS)
    size = pd.DataFrame({"A": [3.0, 3.0, 3.0], "B": [1.0, 4.0, 5.0]}, index=MONTHS)
    w = h.monthly_weights(firms, size)
    # Jan: B has 5 firms, not in yet. Feb: caps 60 and 40. Mar: B dipped to 8 but stays in.
    assert w.loc[pd.Timestamp("2000-01-01")].to_numpy().tolist() == pytest.approx([1.0, 0.0])
    assert w.loc[pd.Timestamp("2000-02-01")].to_numpy().tolist() == pytest.approx([0.6, 0.4])
    assert w.loc[pd.Timestamp("2000-03-01")].to_numpy().tolist() == pytest.approx([0.6, 0.4])


def test_weights_missing_size_is_an_error_and_empty_month_is_nan() -> None:
    firms = pd.DataFrame({"A": [5.0, 20.0, 20.0]}, index=MONTHS)
    size = pd.DataFrame({"A": [1.0, 2.0, np.nan]}, index=MONTHS)
    with pytest.raises(DataError, match="2000-03"):
        h.monthly_weights(firms, size)
    w = h.monthly_weights(firms, size.fillna(2.0))
    assert np.isnan(w.loc["2000-01-01", "A"])


def test_sector_return_is_buy_and_hold_within_the_month() -> None:
    days = pd.DatetimeIndex(["2000-01-03", "2000-01-04"])
    daily = pd.DataFrame({"A": [10.0, 0.0], "B": [0.0, 10.0]}, index=days)
    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=MONTHS[:1])
    r = h.sector_returns(daily, weights)
    # day 2 holds 0.55 of A and 0.5 of B, so B's 10% is worth 0.05 / 1.05
    assert r.tolist() == pytest.approx([0.05, 0.05 / 1.05])
    # the month compounds to the start-weighted mix of the industries' monthly returns
    assert float(np.prod(1 + r.to_numpy())) - 1 == pytest.approx(0.5 * 0.1 + 0.5 * 0.1)


def test_sector_return_ignores_industries_without_weight_but_fails_on_missing_held_ones() -> None:
    days = pd.DatetimeIndex(["2000-01-03", "2000-02-01"])
    daily = pd.DataFrame({"A": [1.0, 2.0], "B": [np.nan, np.nan]}, index=days)
    weights = pd.DataFrame({"A": [1.0, 0.5], "B": [0.0, 0.5]}, index=MONTHS[:2])
    with pytest.raises(DataError, match="2000-02-01"):
        h.sector_returns(daily, weights)
    assert h.sector_returns(daily.iloc[:1], weights).tolist() == pytest.approx([0.01])


def test_total_return_index_and_gaps() -> None:
    days = pd.date_range("2000-01-03", periods=4, freq="B")
    r = pd.Series([np.nan, 0.1, -0.5, 0.2], index=days)
    level = h.total_return_index(r)
    assert level.index[0] == days[1]
    assert level.tolist() == pytest.approx([1.1, 0.55, 0.66])
    with pytest.raises(DataError, match="gap"):
        h.total_return_index(pd.Series([0.1, np.nan, 0.1], index=days[:3]))


def test_market_return_adds_the_risk_free_rate() -> None:
    days = pd.date_range("2000-01-03", periods=2, freq="B")
    out = h.market_returns(pd.Series([1.0, -2.0], index=days), pd.Series([0.02, 0.02], index=days))
    assert out.tolist() == pytest.approx([0.0102, -0.0198])


# --- thresholds and labels --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [(0.66, 0.10), (1.18, 0.10), (1.25, 0.15), (1.49, 0.15), (1.97, 0.20), (2.45, 0.25),
     (2.75, 0.30), (4.0, 0.30)],
)  # fmt: skip
def test_threshold_rounds_to_5pct_with_floor_and_cap(ratio: float, expected: float) -> None:
    assert lb.sector_threshold(0.15 * ratio, 0.15) == pytest.approx(expected)


def test_annual_vol() -> None:
    days = pd.bdate_range("1990-01-01", periods=600)
    steady = pd.Series(np.exp(0.001 * np.arange(600)), index=days)
    assert lb.annual_vol(steady, days[0], days[-1]) == pytest.approx(0.0, abs=1e-12)
    zig = pd.Series(np.exp(0.01 * (np.arange(600) % 2)), index=days)
    expected = np.std(np.diff(np.log(zig.to_numpy())), ddof=1) * math.sqrt(252)
    assert lb.annual_vol(zig, days[0], days[-1]) == pytest.approx(expected)
    with pytest.raises(DataError, match="fewer"):
        lb.annual_vol(zig, days[0], days[100])


def _levels(values: list[float], start: str = "2000-01-31") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="ME"))


def test_drop_label_counts_a_fall_of_exactly_the_threshold() -> None:
    lv = _levels([100.0, 95.0, 85.0, 120.0, 130.0, 131.0])
    lab = lb.drop_label(lv, 0.15, 2)
    # Jan: lowest close in Feb-Mar is 85 (-15%) -> 1. Feb: 85 vs 95 is -10.5% -> 0.
    assert lab.iloc[:2].tolist() == [1.0, 0.0]
    assert np.isnan(lab.iloc[-1])  # window not passed


def test_relative_label_compares_total_returns_in_points() -> None:
    sector = _levels([100.0, 95.0, 100.0, 110.0])
    market = _levels([100.0, 105.0, 110.0, 110.0])
    lab = lb.relative_label(sector, market, 1)
    # Jan: -5% vs +5% = -10 points -> 1. Feb: +5.3% vs +4.8% -> 0. Mar: +10% vs 0% -> 0.
    assert lab.iloc[:3].tolist() == [1.0, 0.0, 0.0]
    assert np.isnan(lab.iloc[3])


def test_recession_drawdown_is_measured_inside_the_recession() -> None:
    months = pd.date_range("2000-01-01", periods=6, freq="MS")
    usrec = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], index=months)
    days = pd.date_range("2000-01-01", "2000-06-30", freq="D")
    lv = pd.Series(100.0, index=days)
    lv.loc["2000-01-15"] = 50.0  # before the recession: ignored
    lv.loc["2000-02-10"] = 120.0  # high inside it
    lv.loc["2000-03-20"] = 90.0  # -25% from that high
    lv.loc["2000-04-05"] = 10.0  # after it: ignored
    out = lb.recession_drawdowns(lv, usrec)
    assert out.index.tolist() == [pd.Timestamp("2000-02-01")]
    assert out.iloc[0] == pytest.approx(90.0 / 120.0 - 1.0)


def test_episode_depth_sets_which_drawdowns_count() -> None:
    days = pd.bdate_range("2000-01-03", periods=400)
    path = np.r_[np.linspace(100, 85, 50), np.linspace(85, 101, 100), np.full(250, 101.0)]
    closes = pd.Series(path, index=days)
    assert len(drawdown_episodes(closes)) == 1  # a 15% fall is a market episode
    assert drawdown_episodes(closes, depth=0.20) == []  # not one at a 20% T_s
    assert bottoming_label(closes, depth=0.20).isna().all()


# --- report: nothing after 1999 is read --------------------------------------------------------


def _walk(rng: np.random.Generator, days: pd.DatetimeIndex, vol: float) -> pd.Series:
    steps = rng.normal(0.0003, vol / math.sqrt(252), len(days))
    return pd.Series(np.exp(np.cumsum(steps)), index=days)


def test_report_never_reads_after_the_training_end() -> None:
    rng = np.random.default_rng(20261201)
    days = pd.bdate_range("1948-01-01", "2001-12-31")
    cfg = SectorConfig(
        id="semis", name="Semis", industries=("Chips",), live="x", experimental=False
    )
    months = pd.date_range("1940-01-01", "2001-12-01", freq="MS")
    usrec = pd.Series(((months.year % 7) == 0).astype("float64"), index=months)
    base = sr.Inputs(
        sectors=[cfg],
        levels={"semis": _walk(rng, days, 0.25)},
        market=_walk(rng, days, 0.12),
        spx=_walk(rng, days, 0.13),
        usrec=usrec,
        generated_at=datetime(2026, 12, 1, tzinfo=UTC),
        snapshot="x",
    )
    cut = pd.Timestamp("1999-12-31")
    changed = sr.Inputs(
        sectors=base.sectors,
        levels={"semis": base.levels["semis"].where(base.levels["semis"].index <= cut, 1e-3)},
        market=base.market.where(base.market.index <= cut, 1e3),
        spx=base.spx.where(base.spx.index <= cut, 1e3),
        usrec=usrec.where(usrec.index <= cut, 1.0),
        generated_at=base.generated_at,
        snapshot="x",
    )
    a, b = sr.summarise(base)[0], sr.summarise(changed)[0]
    assert a.threshold_spx == b.threshold_spx
    assert a.vol == b.vol
    assert a.rates == b.rates
    assert a.relative_rate == b.relative_rate
    assert [d.depth for d in a.declines] == [d.depth for d in b.declines]
    pd.testing.assert_series_equal(a.recessions, b.recessions)
    # the last 12 months before the cut have no known 12-month label
    assert sr.build_report(base) == sr.build_report(changed)


def test_frozen_thresholds_load_and_reject_bad_files(tmp_path: Path) -> None:
    real = load_thresholds()
    assert real["energy"] == pytest.approx(0.10)  # S&P 500 reference (owner, 2026-12-01)
    assert real["software"] == pytest.approx(0.20)
    assert set(real) == {s.id for s in load_sectors()}
    bad = tmp_path / "t.yaml"
    bad.write_text("frozen: false\nsectors: {a: {threshold: 0.1}}\n")
    with pytest.raises(ConfigError, match="not frozen"):
        load_thresholds(bad)
    bad.write_text("frozen: true\nsectors: {a: {threshold: 0.35}}\n")
    with pytest.raises(ConfigError, match=r"0\.10 to 0\.30"):
        load_thresholds(bad)
