"""Regime state machine (spec/07 §7; `config/regime.yaml`, frozen 2026-11-26) and its report
helpers (phase 2 step 4)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.backtest import regime_report as rr
from second_derivative.errors import ConfigError, DataError
from second_derivative.scores import regime as rg

CFG = rg.load_regime()
W = pd.date_range("1970-01-02", periods=120, freq="W-FRI")
NAN = float("nan")
CALM = {
    "crs": 45.0,
    "crs_slope": 0.0,
    "bts": 50.0,
    "rbs": 50.0,
    "spx_vs_ma": 0.05,
    "credit_rank": 50.0,
    "breadth_rank": 50.0,
}


def _inputs(n: int = 60) -> pd.DataFrame:
    return pd.DataFrame({k: [v] * n for k, v in CALM.items()}, index=W[:n], dtype="float64")


def _set(x: pd.DataFrame, rows: slice | int, **vals: float) -> None:
    weeks = x.index[rows]
    for k, v in vals.items():
        x.loc[weeks, k] = v


def _break(x: pd.DataFrame, rows: slice) -> None:
    _set(x, rows, spx_vs_ma=-0.03, credit_rank=80.0)


# ---- the frozen thresholds


def test_frozen_thresholds_are_the_spec_table_relative_to_normal() -> None:
    # spec/07 placeholder table: CRS > 50 rising 8+ weeks; CRS < 40; 10 days below the 200-day;
    # BTS > 60; BTS < 40; RBS > 60; 13 weeks normal. Normal = 50 (owner, 2026-11-26).
    c = CFG
    assert c.normal_level == 50
    assert c.normal_level + c.late_cycle.crs_above_normal == 50
    assert c.late_cycle.rising_weeks == 8
    assert c.normal_level - c.expansion_from_late.crs_below_normal == 40
    assert c.decline.below_ma_weeks == 2
    assert c.decline.confirm_rank == 70
    assert c.normal_level + c.capitulation.bts_above_normal == 60
    assert c.normal_level - c.failed_bottom.bts_below_normal == 40
    assert c.normal_level + c.recovery.rbs_above_normal == 60
    assert c.expansion_from_recovery.normal_weeks == 13


@pytest.mark.parametrize(
    "bad",
    ["normal_level: 0\n", "decline: {below_ma_weeks: 0, confirm_rank: 70}\n", "extra: 1\n"],
)
def test_bad_regime_config_is_refused(tmp_path: Path, bad: str) -> None:
    text = Path("config/regime.yaml").read_text(encoding="utf-8")
    key = bad.split(":")[0]
    lines = [ln for ln in text.splitlines() if not ln.startswith(key)]
    if key == "decline":  # drop the nested block too
        lines = [ln for ln in lines if not ln.startswith(("  below_ma", "  confirm"))]
    p = tmp_path / "regime.yaml"
    p.write_text("\n".join(lines) + "\n" + bad, encoding="utf-8")
    with pytest.raises(ConfigError, match=r"regime\.yaml"):
        rg.load_regime(p)


def test_missing_input_column_is_refused() -> None:
    with pytest.raises(ConfigError, match="crs_slope"):
        rg.states(_inputs().drop(columns="crs_slope"), CFG)


# ---- start


def test_starts_on_the_first_week_with_every_input() -> None:
    x = _inputs(10)
    _set(x, slice(0, 3), bts=NAN)
    s = rg.states(x, CFG)
    assert s.iloc[:3].isna().all()
    assert (s.iloc[3:] == "expansion").all()


def test_starts_in_decline_or_late_cycle_when_their_entry_holds() -> None:
    x = _inputs(5)
    _break(x, slice(0, 5))
    _set(x, slice(0, 1), bts=NAN)  # ready from week 1, below the average 2 weeks running
    assert rg.states(x, CFG).iloc[1] == "decline"
    y = _inputs(5)
    _set(y, slice(0, 5), crs=55.0, crs_slope=0.5)
    assert rg.states(y, CFG).iloc[0] == "late_cycle"  # no 8-week run needed to start there


# ---- transitions, one at a time


def test_expansion_to_late_cycle_needs_8_weeks_above_normal_and_rising() -> None:
    x = _inputs(20)
    _set(x, slice(2, 9), crs=55.0, crs_slope=0.5)  # 7 weeks: not enough
    _set(x, slice(10, 18), crs=55.0, crs_slope=0.5)  # 8 weeks
    s = rg.states(x, CFG)
    assert (s.iloc[:17] == "expansion").all()
    assert s.iloc[17] == "late_cycle"


@pytest.mark.parametrize(
    ("crs", "slope_"), [(50.0, 0.5), (55.0, 0.0), (55.0, -0.1)]
)  # at normal, flat, falling
def test_late_cycle_needs_strictly_above_normal_and_rising(crs: float, slope_: float) -> None:
    x = _inputs(20)
    _set(x, slice(0, 20), crs=crs, crs_slope=slope_)
    assert (rg.states(x, CFG) == "expansion").all()


def test_a_missing_week_breaks_the_rising_run() -> None:
    x = _inputs(20)
    _set(x, slice(2, 18), crs=55.0, crs_slope=0.5)
    _set(x, 6, crs_slope=NAN)
    s = rg.states(x, CFG)
    # Weeks 2-5 rise, week 6 is missing, so the run restarts at week 7 and reaches 8 at week 14.
    assert (s.iloc[:14] == "expansion").all()
    assert s.iloc[14] == "late_cycle"


def test_late_cycle_back_to_expansion_below_40_strictly() -> None:
    x = _inputs(20)
    _set(x, slice(0, 8), crs=55.0, crs_slope=0.5)
    _set(x, slice(8, 12), crs=40.0)  # at 40: stays
    _set(x, slice(12, 20), crs=39.9)
    s = rg.states(x, CFG)
    assert (s.iloc[:12] == "late_cycle").all()
    assert s.iloc[12] == "expansion"


def test_decline_needs_two_weeks_below_the_average_and_a_hot_category() -> None:
    x = _inputs(20)
    _set(x, slice(2, 3), spx_vs_ma=-0.02, credit_rank=90.0)  # one week below: no
    _set(x, slice(5, 7), spx_vs_ma=-0.02)  # two weeks below, nothing hot: no
    _set(x, slice(9, 11), spx_vs_ma=-0.02, breadth_rank=70.0)  # at the 70th: yes
    s = rg.states(x, CFG)
    assert (s.iloc[:10] == "expansion").all()
    assert s.iloc[10] == "decline"


def test_a_confirmed_break_wins_over_late_cycle_in_the_same_week() -> None:
    # Expansion's exits are checked Decline first (module docstring): the more severe state.
    x = _inputs(12)
    _set(x, slice(0, 12), crs=55.0, crs_slope=0.5)
    _set(x, 0, crs=45.0)  # start in Expansion; the rising run reaches 8 at week 8
    _break(x, slice(7, 9))  # and the break is confirmed at week 8 too
    s = rg.states(x, CFG)
    assert (s.iloc[:8] == "expansion").all()
    assert s.iloc[8] == "decline"


def test_decline_entered_from_late_cycle() -> None:
    x = _inputs(30)
    _set(x, slice(0, 8), crs=55.0, crs_slope=0.5)
    _break(x, slice(8, 10))
    s = rg.states(x, CFG)
    assert s.iloc[8] == "late_cycle"
    assert s.iloc[9] == "decline"


def test_decline_capitulation_failed_bottom_recovery_expansion() -> None:
    x = _inputs(60)
    _break(x, slice(0, 4))  # start in Decline at week 1
    _set(x, 0, bts=NAN)
    _set(x, slice(4, 6), bts=60.0)  # at 60: stays in Decline
    _set(x, slice(6, 8), bts=61.0)  # Capitulation at week 6
    _set(x, slice(8, 10), bts=40.0)  # at 40: stays
    _set(x, 10, bts=39.0)  # failed bottom: Decline at week 10
    _set(x, slice(11, 13), bts=65.0)  # Capitulation at week 11
    _break(x, slice(12, 14))  # a trend break does not move Capitulation
    _set(x, 14, rbs=60.0)  # at 60: stays
    _set(x, 15, rbs=61.0)  # Recovery at week 15
    _set(x, 20, credit_rank=75.0)  # breaks the calm run: needs 13 more weeks from 21
    s = rg.states(x, CFG)
    want = {1: "decline", 5: "decline", 6: "capitulation", 9: "capitulation", 10: "decline",
            11: "capitulation", 14: "capitulation", 15: "recovery", 32: "recovery",
            33: "expansion"}  # fmt: skip
    for i, st_ in want.items():
        assert s.iloc[i] == st_, (i, s.iloc[i])


def test_recovery_falls_back_to_decline_on_a_new_break() -> None:
    x = _inputs(20)
    _break(x, slice(0, 2))
    _set(x, 0, bts=NAN)
    _set(x, 2, bts=70.0)
    _set(x, 3, rbs=70.0)
    _break(x, slice(5, 7))
    s = rg.states(x, CFG)
    assert list(s.iloc[1:7]) == ["decline", "capitulation", "recovery", "recovery", "recovery",
                                 "decline"]  # fmt: skip


# ---- no look-ahead (CLAUDE.md §2 rule 1)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.integers(5, 119))
def test_no_state_changes_when_later_weeks_are_added(seed: int, cut: int) -> None:
    g = np.random.default_rng(seed)
    n = len(W)
    x = pd.DataFrame(
        {
            "crs": g.uniform(20, 90, n),
            "crs_slope": g.normal(0, 1, n),
            "bts": g.uniform(20, 90, n),
            "rbs": g.uniform(20, 90, n),
            "spx_vs_ma": g.normal(0, 0.05, n),
            "credit_rank": g.uniform(0, 100, n),
            "breadth_rank": g.uniform(0, 100, n),
        },
        index=W,
    )
    x[g.random(x.shape) < 0.05] = NAN
    full = rg.states(x, CFG)
    short = rg.states(x.iloc[:cut], CFG)
    pd.testing.assert_series_equal(short, full.iloc[:cut])
    assert set(full.dropna()) <= set(rg.STATES)


# ---- report helpers


def test_concordance_by_hand() -> None:
    order = np.array([0, 0, 1, 2])
    dd = np.array([0.01, 0.05, 0.03, 0.03])
    # pairs (riskier, safer): (2,0)>(1) yes, (2,1)... list: x2>x0: .03>.01 yes; x2>x1: .03<.05
    # no; x3>x0 yes; x3>x1 no; x3>x2: tie -> 0.5. C = (1+0+1+0+0.5)/5
    assert rr.concordance(order, dd) == pytest.approx(2.5 / 5)
    assert rr.concordance(np.array([0, 1, 2]), np.array([0.0, 0.1, 0.2])) == 1.0
    assert rr.concordance(np.array([2, 1, 0]), np.array([0.0, 0.1, 0.2])) == 0.0
    with pytest.raises(DataError):
        rr.concordance(np.array([1, 1]), np.array([0.0, 0.1]))


def test_persistence_by_hand() -> None:
    s = pd.Series(["expansion"] * 3 + ["decline"] * 2 + ["expansion"] * 1 + [None])
    p = rr.persistence(s)
    assert (p["expansion"].weeks, p["expansion"].spells) == (4, 2)
    assert p["expansion"].mean_spell_weeks == 2.0
    assert p["expansion"].stay_prob == pytest.approx(2 / 3)  # last expansion has no next week
    assert (p["decline"].weeks, p["decline"].spells, p["decline"].stay_prob) == (2, 1, 0.5)
    assert p["recovery"].weeks == 0


def test_forward_outcomes_by_hand() -> None:
    days = pd.bdate_range("2000-01-03", periods=400)
    closes = pd.Series(100.0, index=days)
    closes.iloc[30] = 88.0  # a dip 30 business days on
    weeks = pd.DatetimeIndex([days[0], days[-1]])
    out = rr.forward_outcomes(closes, weeks)
    assert out.loc[days[0], "dd_3m"] == pytest.approx(0.12)
    assert out.loc[days[0], "ret_12m"] == pytest.approx(0.0)
    assert np.isnan(out.loc[days[-1], "dd_3m"])  # window not passed
    up = pd.Series(np.linspace(100.0, 200.0, len(days)), index=days)
    o2 = rr.forward_outcomes(up, weeks[:1])
    assert o2.loc[days[0], "dd_12m"] == 0.0  # never below the starting close


def test_episodes_list_the_states_through_each_decline() -> None:
    days = pd.bdate_range("1970-01-02", periods=600)
    v = np.r_[np.linspace(100, 120, 200), np.linspace(120, 96, 100), np.linspace(96, 130, 300)]
    closes = pd.Series(v, index=days)
    wk = pd.DatetimeIndex(closes.resample("W-FRI").last().index)
    states = pd.Series("expansion", index=wk, dtype="object")
    states[wk >= days[230]] = "decline"
    states[wk >= days[300]] = "capitulation"
    eps = rr.episodes(states, closes, pd.Timestamp("1999-12-31"))
    assert len(eps) == 1
    e = eps[0]
    assert e.peak == days[200]  # 120 twice (end of the rise, start of the fall): the later
    assert e.depth == pytest.approx(0.2)
    assert e.at_peak == "expansion"
    assert e.decline_lead_weeks is not None
    assert e.decline_lead_weeks > 0
    assert [s for _, s in e.path] == ["expansion", "decline", "capitulation"]
    assert rr.episodes(states, closes, pd.Timestamp("1970-01-02")) == []
