"""Phase-3 gate: leave-one-episode-out test of the analog forecast (CLAUDE.md §13 phase 3
step 5)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from second_derivative.analog.events import Decline
from second_derivative.analog.gate import (
    HORIZON_WEEKS,
    _summarise,
    assign_folds,
    base_quantiles,
    clustered_dm,
    evaluate,
    forward_evaluate,
    further_declines,
    gate_weeks,
    pinball,
    training_mask,
)
from second_derivative.errors import DataError

GRID = pd.date_range("1960-01-01", periods=700, freq="W-FRI").as_unit("s")
DAYS = pd.bdate_range(GRID[0], GRID[-1])
WEEK_NS = 7 * 24 * 3600 * 10**9


# ---- small pieces by hand


def test_gate_weeks_need_a_settled_outcome() -> None:
    got = gate_weeks(GRID[:120], GRID[100])
    assert list(got) == list(GRID[: 100 - HORIZON_WEEKS + 1])


def test_further_declines_by_hand() -> None:
    closes = pd.Series(100.0, index=DAYS)
    closes.iloc[int(DAYS.searchsorted(GRID[10]))] = 80.0
    closes.iloc[int(DAYS.searchsorted(GRID[70]))] = (
        50.0  # 60 weeks after week 10: outside its window
    )
    got = further_declines(closes, GRID, GRID[[0, 10, 11, 18]])
    # Week 0 sees the 80 (20%); week 10 is the low itself and sees nothing lower within 52
    # weeks; weeks 18 and 11 reach week 70 (exactly 52 weeks for 18, not for 11).
    np.testing.assert_allclose(got, [0.2, 0.0, 0.0, 0.5])
    with pytest.raises(DataError):
        further_declines(closes, GRID, GRID[[len(GRID) - 10]])


def test_assign_folds_by_hand() -> None:
    d1 = Decline(GRID[2], GRID[5], GRID[10], 100.0, 90.0)
    d2 = Decline(GRID[20], GRID[25], GRID[30], 100.0, 90.0)
    open_d = Decline(GRID[35], GRID[38], None, 100.0, 90.0)
    got = assign_folds(GRID[[0, 10, 11, 30, 31]], [d2, open_d, d1])
    f1, f2 = f"spx-{GRID[2]:%Y-%m-%d}", f"spx-{GRID[20]:%Y-%m-%d}"
    assert list(got) == [f1, f1, f2, f2, f"after-{GRID[30]:%Y-%m-%d}"]


def test_pinball_by_hand() -> None:
    # y = 0.1 against 0, 0.1, 0.3 at levels 0.1, 0.5, 0.9: losses 0.01, 0, 0.02.
    assert pinball(0.1, np.array([0.0, 0.1, 0.3])) == pytest.approx(0.01)
    assert pinball(0.0, np.array([0.0, 0.0, 0.0])) == 0.0


def test_clustered_dm_by_hand() -> None:
    # Mean 1; within-cluster sums of deviations -2 and 2; variance (4 + 4) / 16.
    mean, stat, p = clustered_dm(np.array([1.0, -1.0, 3.0, 1.0]), np.array(list("aabb")))
    assert mean == pytest.approx(1.0)
    assert stat == pytest.approx(1 / np.sqrt(0.5))
    assert p == pytest.approx(stats.t.cdf(1 / np.sqrt(0.5), 1))
    with pytest.raises(DataError):
        clustered_dm(np.array([1.0, 2.0]), np.array(["a", "a"]))


def test_training_mask_leaves_out_the_fold_and_its_lead_in() -> None:
    codes = GRID[:200].as_unit("ns").asi8
    test = np.zeros(200, dtype=bool)
    test[100:120] = True
    got = training_mask(codes, test)
    # Weeks 48..119 are out: 48 + 52 = 100 reaches the fold's first week.
    assert got[:48].all()
    assert not got[48:120].any()
    assert got[120:].all()


def test_base_quantiles_count_a_calendar_week_once() -> None:
    w = GRID[:4].as_unit("ns").asi8
    base = {"a": (w[:2], np.array([0.1, 0.2])), "b": (w[1:4], np.array([0.9, 0.3, 0.4]))}
    # Week 1 is a's (0.2), not b's (0.9): values 0.1 0.2 0.3 0.4.
    np.testing.assert_allclose(base_quantiles(["a", "b"], base), [0.1, 0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(base_quantiles(["b", "a"], base), [0.1, 0.1, 0.3, 0.4, 0.9])
    assert np.isnan(base_quantiles([], base)).all()


# ---- the evaluation on synthetic candidates

TEST_POS = np.arange(300, 640)


Base = dict[str, tuple[np.ndarray, np.ndarray]]


def synthetic(seed: int, n_eps: int = 30) -> tuple[pd.DataFrame, pd.Series, pd.Series, Base]:
    """Episodes with random windows, one candidate row per known episode per test week, folds of
    60 weeks, random outcomes."""
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.integers(0, 520, n_eps))
    ends = starts + rng.integers(40, 120, n_eps)
    base = {
        f"e{i}": (GRID[s : e + 1].as_unit("ns").asi8, rng.uniform(0, 0.3, e - s + 1))
        for i, (s, e) in enumerate(zip(starts, ends, strict=True))
    }
    recs = []
    for t in TEST_POS.tolist():
        for i, (s, e) in enumerate(zip(starts, ends, strict=True)):
            if e + HORIZON_WEEKS > t:
                continue
            recs.append(
                {
                    "as_of": GRID[t], "episode": f"e{i}", "kind": "episode",
                    "peak": GRID[s + 10], "trough": GRID[s + 20],
                    "week": GRID[int(rng.integers(s, e + 1))],
                    "snapshot_similarity": rng.uniform(0, 100),
                    "trend_similarity": rng.uniform(0, 100),
                    "further_decline": rng.uniform(0, 0.3),
                    "window_start": GRID[s], "window_end": GRID[e],
                }
            )  # fmt: skip
    rows = pd.DataFrame(recs)
    weeks = GRID[TEST_POS]
    outcomes = pd.Series(rng.uniform(0, 0.3, len(weeks)), index=weeks)
    folds = pd.Series([f"f{(p - 300) // 60}" for p in TEST_POS], index=weeks)
    return rows, outcomes, folds, base


def test_a_week_never_uses_an_episode_overlapping_its_fold() -> None:
    """Fold f2 holds weeks 420..479 (span to 531). Three extreme, perfectly similar episodes
    with windows 300..425 are known from week 477: f2's weeks 477..479 must not use them, f3's
    weeks (span from 480) must."""
    rows, outcomes, folds, base = synthetic(1)
    extra = []
    for k in range(3):
        name = f"x{k}"
        base[name] = (GRID[300:426].as_unit("ns").asi8, np.full(126, 0.99))
        for t in TEST_POS[TEST_POS >= 425 + HORIZON_WEEKS]:
            extra.append(
                {
                    "as_of": GRID[t], "episode": name, "kind": "episode", "peak": GRID[310],
                    "trough": GRID[320], "week": GRID[330 + k], "snapshot_similarity": 100.0,
                    "trend_similarity": 100.0, "further_decline": 0.99,
                    "window_start": GRID[300], "window_end": GRID[425],
                }
            )  # fmt: skip
    rows = pd.concat([rows, pd.DataFrame(extra)], ignore_index=True)
    w = evaluate(rows, outcomes, folds, base, np.random.default_rng(0)).weeks
    late_f2 = w[(w["fold"] == "f2") & (w.index >= GRID[477])]
    assert len(late_f2) == 3
    assert (late_f2[["analog_q90", "base_q90"]] < 0.99).all().all()
    f3 = w[w["fold"] == "f3"]
    assert (f3["analog_q90"] >= 0.99 - 1e-12).all()


def test_the_left_out_fold_never_shapes_its_own_choice_or_forecast() -> None:
    """Change the left-out fold's outcomes, and turn every episode overlapping it, and every
    match in the 52 weeks before it, into a perfect analog that only the snapshot sees (blend 1
    would win if they counted). The fold's choice and forecasts must not move; others' may."""
    rows, outcomes, folds, base = synthetic(2)
    res = evaluate(rows, outcomes, folds, base, np.random.default_rng(0))
    target = "f3"
    before = res.choices.set_index("fold").loc[target]
    assert (before["blend"], before["min_similarity"]) != (1.0, 75.0)
    weeks = outcomes.index[folds == target]
    lo, hi = weeks[0], weeks[-1] + pd.Timedelta(weeks=HORIZON_WEEKS)
    y2 = outcomes.copy()
    y2[folds == target] = 0.25
    over = (rows["window_start"] <= hi) & (rows["window_end"] >= lo)
    assert over.sum() > 100
    rows2 = rows.copy()
    rows2.loc[over, "snapshot_similarity"] = 100.0
    rows2.loc[over, "trend_similarity"] = 0.0
    rows2.loc[over, "further_decline"] = y2.reindex(rows2.loc[over, "as_of"]).to_numpy()
    # Weeks whose 12-month outcome reaches into the fold are out of its training set too.
    lead = (rows2["as_of"] >= lo - pd.Timedelta(weeks=HORIZON_WEEKS)) & (rows2["as_of"] < lo)
    rows2.loc[lead, "snapshot_similarity"] = 100.0
    rows2.loc[lead, "trend_similarity"] = 0.0
    rows2.loc[lead, "further_decline"] = y2.reindex(rows2.loc[lead, "as_of"]).to_numpy()
    base2 = dict(base)
    for eid in rows.loc[over, "episode"].unique():
        base2[eid] = (base[eid][0], np.zeros(len(base[eid][1])))
    res2 = evaluate(rows2, y2, folds, base2, np.random.default_rng(0))
    after = res2.choices.set_index("fold").loc[target]
    assert (before["blend"], before["min_similarity"]) == (after["blend"], after["min_similarity"])
    cols = [c for c in res.weeks.columns if c.startswith(("analog_q", "base_q"))]
    pd.testing.assert_frame_equal(
        res.weeks.loc[res.weeks["fold"] == target, cols],
        res2.weeks.loc[res2.weeks["fold"] == target, cols],
    )
    # The change is visible where it may be: later folds now choose the perfect analogs.
    later = res2.choices.set_index("fold").loc[["f4", "f5"]]
    assert (later["blend"] == 1.0).any()


def test_skill_needs_the_diebold_mariano_p_value_below_ten_percent() -> None:
    """Analog loss lower on average but not reliably: differences -1, -1 in one fold and
    0.5, 0.5 in the other give t -0.47 and p about 0.36 with two clusters."""
    w = pd.DataFrame(
        {
            "fold": ["a", "a", "b", "b"],
            "outcome": [0.1, 0.1, 0.1, 0.1],
            "loss_analog": [0.0, 0.0, 1.5, 1.5],
            "loss_base": [1.0, 1.0, 1.0, 1.0],
            **{f"analog_q{q}": [0.0, 0.0, 0.0, 0.0] for q in (10, 25)},
            **{f"analog_q{q}": [0.2, 0.2, 0.2, 0.2] for q in (50, 75, 90)},
            **{f"base_q{q}": [0.0] * 4 for q in (10, 25, 50, 75, 90)},
        },
        index=GRID[:4],
    )
    res = _summarise(w, pd.DataFrame(), np.random.default_rng(0))
    assert res.loss_analog < res.loss_base
    assert res.dm_p == pytest.approx(stats.t.cdf(-0.25 / np.sqrt(4.5 / 16), 1))
    assert 0.1 < res.dm_p < 0.5
    assert not res.skill_pass
    assert res.coverage80 == 1.0


def test_matches_that_know_the_outcome_beat_the_base_rate() -> None:
    rows, outcomes, folds, base = synthetic(3)
    rows["snapshot_similarity"] = 1.0
    rows["trend_similarity"] = 1.0
    extra = []
    for t, y in outcomes.items():
        for k in range(3):
            extra.append(
                {
                    "as_of": t, "episode": f"p{k}", "kind": "episode", "peak": GRID[5],
                    "trough": GRID[8], "week": GRID[10 + k], "snapshot_similarity": 100.0,
                    "trend_similarity": 100.0, "further_decline": y,
                    "window_start": GRID[0], "window_end": GRID[20],
                }
            )  # fmt: skip
    for k in range(3):
        base[f"p{k}"] = (GRID[:21].as_unit("ns").asi8, np.full(21, 0.15))
    rows = pd.concat([rows, pd.DataFrame(extra)], ignore_index=True)
    res = evaluate(rows, outcomes, folds, base, np.random.default_rng(0))
    assert res.loss_analog < 0.2 * res.loss_base
    assert res.skill_pass
    assert res.coverage80 == pytest.approx(1.0)
    assert not res.coverage_pass  # 100% is outside 70-90%
    assert not res.passed


# ---- the forward run (phase 4 holdout)


def test_forward_run_uses_every_known_episode_and_the_fixed_setting() -> None:
    rows, outcomes, folds, base = synthetic(5)
    fwd = forward_evaluate(rows, outcomes, folds, base, np.random.default_rng(0), 0.5, 25.0)
    assert set(fwd.weeks["blend"]) == {0.5}
    assert set(fwd.weeks["min_similarity"]) == {25.0}
    # With no purge every week keeps its candidates, so it falls back less than leave-one-out.
    loo = evaluate(rows, outcomes, folds, base, np.random.default_rng(0))
    assert len(fwd.weeks) == len(outcomes)
    assert fwd.weeks["fallback"].mean() < loo.weeks["fallback"].mean()


def test_forward_forecasts_never_depend_on_other_weeks_outcomes() -> None:
    rows, outcomes, folds, base = synthetic(6)
    a = forward_evaluate(rows, outcomes, folds, base, np.random.default_rng(0), 0.25, 50.0)
    late = outcomes.copy()
    late.iloc[len(late) // 2 :] = 0.29  # a different future: nothing is chosen on it
    b = forward_evaluate(rows, late, folds, base, np.random.default_rng(0), 0.25, 50.0)
    cols = [c for c in a.weeks.columns if c.startswith(("analog_q", "base_q"))]
    pd.testing.assert_frame_equal(a.weeks[cols], b.weeks[cols])


def test_forward_run_refuses_a_setting_off_the_grid() -> None:
    rows, outcomes, folds, base = synthetic(7)
    with pytest.raises(DataError, match="not a grid point"):
        forward_evaluate(rows, outcomes, folds, base, np.random.default_rng(0), 0.3, 25.0)


def test_forward_forecasts_are_the_requested_settings() -> None:
    rows, outcomes, folds, base = synthetic(8)
    rng = np.random.default_rng
    a = forward_evaluate(rows, outcomes, folds, base, rng(0), 0.0, 0.0)
    b = forward_evaluate(rows, outcomes, folds, base, rng(0), 1.0, 75.0)
    assert not np.allclose(a.weeks["analog_q50"], b.weeks["analog_q50"])
    assert b.weeks["fallback"].mean() > a.weeks["fallback"].mean()  # 75 leaves fewer matches
