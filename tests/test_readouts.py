"""Trend metrics and score read-outs (spec/07 §7; phase 2 step 3)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.backtest.composite_report import Run
from second_derivative.errors import ConfigError, DataError
from second_derivative.indicators.registry import load_indicators
from second_derivative.scores import readout as ro
from second_derivative.scores import trend as tr
from second_derivative.scores.composite import Member, build, rank, rank_contributions
from second_derivative.scores.config import load_categories, load_scores

W = pd.date_range("1960-01-01", periods=400, freq="W-FRI")
NAN = float("nan")


def _s(values: list[float]) -> pd.Series:
    return pd.Series(values, index=W[: len(values)], dtype="float64")


# ---- trend metrics


def test_smoothed_level_and_changes_by_hand() -> None:
    s = _s([10, 20, 30, 40, 50, NAN, 70])
    sm = tr.smoothed(s)
    assert np.isnan(sm.iloc[2])
    assert sm.iloc[3] == pytest.approx(25.0)
    assert sm.iloc[4] == pytest.approx(35.0)
    assert np.isnan(sm.iloc[6])  # the window holds an unpublished week: not filled
    c4 = tr.change(s, 4)
    assert c4.iloc[4] == pytest.approx(40.0)
    assert np.isnan(c4.iloc[5])
    assert np.isnan(tr.change(s, 1).iloc[6])  # 70 - NaN
    with pytest.raises(ValueError, match="at least 1"):
        tr.change(s, 0)


def test_slope_is_points_a_week_and_matches_least_squares() -> None:
    line = _s([5.0 + 1.75 * i for i in range(20)])
    assert tr.slope(line).dropna().to_numpy() == pytest.approx(1.75)
    rng = np.random.default_rng(0)
    s = _s(list(rng.normal(50, 10, 60)))
    got = tr.slope(s)
    assert np.isnan(got.iloc[11])
    for t in (12, 30, 59):
        ref = np.polyfit(np.arange(13), s.iloc[t - 12 : t + 1].to_numpy(), 1)[0]
        assert got.iloc[t] == pytest.approx(ref)
    gap = s.copy()
    gap.iloc[20] = NAN
    assert tr.slope(gap).iloc[20:33].isna().all()
    assert not np.isnan(tr.slope(gap).iloc[33])


def test_acceleration_is_slope_now_minus_slope_13_weeks_ago() -> None:
    # Rising 1 a week for 26 weeks, then 3 a week: once the window is past the kink the slope
    # is 3, and 13 weeks before it was 1.
    vals = [float(i) for i in range(26)] + [25.0 + 3.0 * i for i in range(1, 27)]
    a = tr.acceleration(_s(vals))
    assert np.isnan(a.iloc[24])  # slope 13 weeks earlier not yet defined
    assert a.iloc[25] == pytest.approx(0.0)
    assert a.iloc[38] == pytest.approx(2.0)  # slope 3 now (weeks 26-38), 1 then (13-25)
    assert a.iloc[51] == pytest.approx(0.0)
    s = tr.slope(_s(vals))
    assert a.iloc[40] == pytest.approx(s.iloc[40] - s.iloc[27])


def test_streak_counts_runs_and_resets() -> None:
    s = _s([50, 51, 52, 52, 51, 50, 49, NAN, 50, 51])
    got = tr.streak(s).to_numpy()
    expected = [NAN, 1, 2, 0, -1, -2, -3, NAN, NAN, 1]
    np.testing.assert_array_equal(got, expected)
    # A gap ends a run: falling before and after it starts again at -1.
    gap = tr.streak(_s([50, 49, 48, NAN, 47, 46])).to_numpy()
    np.testing.assert_array_equal(gap, [NAN, -1, -2, NAN, NAN, -1])


def test_percentile_before_tops_uses_only_tops_known_by_then() -> None:
    s = _s([float(i) for i in range(60)])
    # A top on week 10, known on week 20: its pool is weeks 0..10 (52 weeks up to the peak).
    top = tr.Top(W[10], W[20])
    p = tr.percentile_pre_top(s, [top])
    assert p.iloc[:20].isna().all()
    assert p.iloc[20] == pytest.approx(100.0)  # 20 is above every pooled value (0..10)
    s2 = s.copy()
    s2.iloc[25] = 5.0
    p2 = tr.percentile_pre_top(s2, [top])
    assert p2.iloc[25] == pytest.approx(100.0 * (5 + 0.5) / 11)
    # A second top adds its own window to the pool once known.
    later = tr.Top(W[40], W[45])
    p3 = tr.percentile_pre_top(s, [later, top])  # order does not matter
    pool = np.r_[np.arange(0, 11), np.arange(0, 41)]
    assert p3.iloc[44] == pytest.approx(100.0)
    assert p3.iloc[45] == pytest.approx(100.0 * (np.sum(pool < 45) + 0) / len(pool))
    # The pool is the 52 weeks up to the peak, not more and not fewer.
    assert tr.percentile_pre_top(s, []).isna().all()
    long = _s([float(i) for i in range(200)])
    p5 = tr.percentile_pre_top(long, [tr.Top(W[150], W[160])])
    # weeks 99..150 are pooled (52 values); 120 is above 21 of them and ties 1
    probe = long.copy()
    probe.iloc[170] = 120.0
    assert tr.percentile_pre_top(probe, [tr.Top(W[150], W[160])]).iloc[170] == pytest.approx(
        100.0 * (21 + 0.5) / 52
    )
    assert p5.iloc[160] == pytest.approx(100.0)


@settings(max_examples=40, deadline=None)
@given(
    st.lists(st.floats(0, 100) | st.just(NAN), min_size=30, max_size=120),
    st.integers(5, 29),
)
def test_no_trend_metric_changes_when_later_weeks_are_added(vals: list[float], cut: int) -> None:
    s = _s(vals)
    tops = [tr.Top(W[3], W[8]), tr.Top(W[15], W[60])]
    full = tr.trend_table(s, tops)
    short = tr.trend_table(s.iloc[:cut], tops)
    pd.testing.assert_frame_equal(short, full.iloc[:cut])


# ---- tops, labels and the normal level


def _closes(path: Sequence[float]) -> pd.Series:
    return pd.Series(path, index=pd.date_range("1970-01-02", periods=len(path), freq="B"))


def test_market_tops_are_known_from_the_first_close_10_pct_down() -> None:
    c = _closes([100, 101, 97, 96, 99, 102, 95, 92, 90.5, 91, 90.8, 89, 95, 103, 104])
    tops = ro.market_tops(c)
    assert len(tops) == 1  # the 5% dip from 101 is not a top
    assert tops[0].peak == c.index[5]
    assert tops[0].known == c.index[8]  # 90.5 is the first close at or below 102 x 0.9
    # Known no earlier on data cut just before that close: not a top yet.
    assert ro.market_tops(c.iloc[:8]) == []


def test_base_rate_counts_only_labels_known_by_each_week() -> None:
    weeks = W[:6]
    labels = pd.Series([1.0, 0.0, NAN, 1.0, 0.0, 0.0], index=weeks)
    known = pd.Series([W[2], W[3], W[3], W[3], W[10], pd.NaT], index=weeks)
    got = ro.base_rate_as_of(labels, known).to_numpy()
    np.testing.assert_allclose(got, [NAN, NAN, 100.0, 200.0 / 3, 200.0 / 3, 200.0 / 3])


def test_label_known_dates() -> None:
    weeks = pd.DatetimeIndex(["1970-01-09", "1970-03-06"])
    c = _closes([100] * 5 + [80] * 5 + [101] * 400)
    k = ro.label_known_at("correction_risk", weeks, c)
    assert list(k) == [pd.Timestamp("1971-01-09"), pd.Timestamp("1971-03-06")]
    assert ro.label_known_at("recession_risk", weeks, c).iloc[0] == pd.Timestamp("1972-10-09")
    b = ro.label_known_at("bottoming", weeks, c)
    assert b.iloc[0] == c.index[10]  # inside the decline: known when back at the high
    assert pd.isna(b.iloc[1])  # after the recovery: in no episode
    r = ro.label_known_at("rebound", weeks, c)
    assert r.iloc[0] == pd.Timestamp("1971-01-09")  # 12 months on is later than the recovery
    with pytest.raises(DataError, match="no label"):
        ro.label_known_at("theme", weeks, c)


# ---- read-outs from a composite


MEMBERS = (
    Member("v1", "valuation", 1),
    Member("v2", "leverage", -1),
    Member("t1", "credit", 1),
    Member("t2", "breadth", 1),
)
WEIGHTS = {"valuation": 12.0, "leverage": 15.0, "credit": 15.0, "breadth": 12.0}
ROLES: dict[str, ro.Role] = {"v1": "vulnerability", "v2": "vulnerability", "t1": "trigger",
                             "t2": "trigger"}  # fmt: skip


def _pct(seed: int, n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.uniform(0, 100, (n, 4)), index=W[:n], columns=[m.id for m in MEMBERS])
    x.iloc[:30, 0] = NAN  # v1 starts late
    x.iloc[100:104, 2] = NAN  # t1 stale for a month
    return x


def _run(pct: pd.DataFrame, min_weeks: int = 20) -> Run:
    comp = build(pct, MEMBERS, WEIGHTS)
    return Run(MEMBERS, pct, comp, rank(comp.raw, min_weeks))


def _readouts(r: Run) -> pd.DataFrame:
    fr = ro.fragile_or_triggered(r, ROLES, WEIGHTS, 20, 70.0)
    normal = pd.Series(30.0, index=r.score.index)
    vol = pd.Series(np.linspace(0.1, 0.4, len(W)), index=W)  # fixed per week
    return ro.readouts(r, [tr.Top(W[40], W[50])], normal, fragile=fr, volatility_only=vol)


def test_why_it_moved_sums_to_the_weekly_change() -> None:
    out = _readouts(_run(_pct(1)))
    moved = out.filter(like="moved_")
    assert list(moved.columns) == [
        "moved_breadth", "moved_credit", "moved_leverage", "moved_valuation"
    ]  # fmt: skip
    ok = out["change_1w"].notna()
    assert ok.sum() > 100
    np.testing.assert_allclose(moved[ok].sum(axis=1), out.loc[ok, "change_1w"], atol=1e-9)
    assert moved[~ok].isna().all().all()
    # Each category's figure is its own members' contributions (credit holds t1 alone).
    r = _run(_pct(1))
    t = int(np.flatnonzero(ok.to_numpy())[50])
    c = rank_contributions(r.comp, r.score, W[t - 1], W[t])
    assert moved["moved_credit"].iloc[t] == pytest.approx(c["t1"])
    assert moved["moved_leverage"].iloc[t] == pytest.approx(c["v2"])


def test_top_movers_are_the_largest_contributions_each_way() -> None:
    r = _run(_pct(2))
    t1, t2 = W[150], W[160]
    m = ro.top_movers(r, t1, t2, n=1)
    full = pd.Series(r.comp.parts.loc[t2] - r.comp.parts.loc[t1]).sort_values()
    assert len(m) <= 2
    assert m.index[0] == full.index[-1]
    assert m.index[-1] == full.index[0]


def test_fragile_or_triggered_states() -> None:
    out = _readouts(_run(_pct(3)))
    v, t, s = out["vulnerability"], out["trigger"], out["fragile_state"]
    ok = v.notna() & t.notna()
    assert ok.sum() > 100
    assert s[~ok].isna().all()
    assert (s[ok & (v >= 70) & (t >= 70)] == "fragile_and_triggered").all()
    assert (s[ok & (v >= 70) & (t < 70)] == "fragile").all()
    assert (s[ok & (v < 70) & (t >= 70)] == "triggered").all()
    assert (s[ok & (v < 70) & (t < 70)] == "calm").all()
    assert set(s[ok]) == {"calm", "fragile", "triggered", "fragile_and_triggered"}
    # The vulnerability sub-score is the rank of the composite of the vulnerability members.
    pct = _pct(3)
    sub = build(pct[["v1", "v2"]], MEMBERS[:2], {"valuation": 12.0, "leverage": 15.0})
    want = rank(sub.raw, 20)
    want.index = pd.DatetimeIndex(want.index).as_unit("s")  # read-outs index weeks in "s"
    pd.testing.assert_series_equal(v, want, check_names=False)


def test_fragile_state_cut_off_is_at_or_above() -> None:
    v = pd.Series([70.0, 69.9, 70.0, 10.0, NAN])
    t = pd.Series([10.0, 70.0, 70.0, 69.99, 90.0])
    got = ro.fragile_state(v, t, 70.0)
    assert list(got.iloc[:4]) == ["fragile", "triggered", "fragile_and_triggered", "calm"]
    assert pd.isna(got.iloc[4])


def test_coverage_status_and_normal_level_are_carried() -> None:
    out = _readouts(_run(_pct(4)))
    assert set(out["coverage_status"].dropna()) <= {"full", "reduced_inputs", "not_published"}
    # Before v1 starts valuation is missing: 42 of 54 points present = 78% -> full.
    assert out["coverage"].iloc[0] == pytest.approx(42 / 54)
    assert out["coverage_status"].iloc[0] == "full"
    assert (out["normal_level"] == 30.0).all()


@pytest.mark.parametrize("unit", ["s", "us", "ns"])
def test_read_outs_reproduce_from_the_cached_outputs(
    tmp_path: Path, unit: Literal["s", "us", "ns"]
) -> None:
    # The live grid is built from `date`s (unit "s"); Parquet stores microseconds. The read-outs
    # must not depend on which one the weeks came in.
    pct = _pct(5)
    r = _run(pct.set_axis(pd.DatetimeIndex(pct.index).as_unit(unit)))
    path = tmp_path / "x" / "correction_risk.parquet"
    ro.save_outputs(r, path)
    back = ro.load_outputs(path, MEMBERS)
    pd.testing.assert_frame_equal(_readouts(back), _readouts(r), check_freq=False)
    with pytest.raises(DataError, match="differ"):
        ro.load_outputs(path, MEMBERS[::-1])


@settings(max_examples=8, deadline=None)
@given(st.integers(0, 1000), st.integers(60, 199))
def test_no_read_out_changes_when_later_data_is_added(seed: int, cut: int) -> None:
    # Truncating every input after week `cut` and recomputing from scratch gives the same
    # read-outs up to `cut` (CLAUDE.md §2 rule 1).
    pct = _pct(seed)
    full = _readouts(_run(pct))
    short = _readouts(_run(pct.iloc[:cut]))
    pd.testing.assert_frame_equal(short, full.iloc[:cut], check_freq=False)


# ---- config


def test_member_roles_use_the_yaml_override_else_the_category() -> None:
    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)
    ms = [Member(i, specs[i].category, int(specs[i].feeds["correction_risk"]))
          for i in cfg.correction_risk.members]  # fmt: skip
    roles = ro.member_roles(ms, specs, table)
    for m in ms:
        want = specs[m.id].role or table.categories[specs[m.id].category].role
        assert roles[m.id] == want
    assert {"vulnerability", "trigger"} <= set(roles.values())


@pytest.mark.parametrize("bad", ["0", "100", "-5"])
def test_fragile_cutoff_must_be_a_percentile(tmp_path: Path, bad: str) -> None:
    specs = load_indicators()
    table = load_categories()
    good = Path("config/scores.yaml").read_text(encoding="utf-8")
    p = tmp_path / "s.yaml"
    p.write_text(good.replace("fragile_cutoff_pct: 70", f"fragile_cutoff_pct: {bad}"), "utf-8")
    with pytest.raises(ConfigError, match="fragile_cutoff_pct"):
        load_scores(specs, table, p)
