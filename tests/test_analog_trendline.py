"""Trendline match (spec/09 "Matching" 2, CLAUDE.md §13 phase 3 step 3)."""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.analog.events import Decline
from second_derivative.analog.library import SCORES, WEEKS_AFTER_TROUGH, Episode
from second_derivative.analog.snapshot import PURGE_WEEKS, known_episodes
from second_derivative.analog.trendline import (
    band,
    dtw_cost,
    stretch_costs,
    trendline_matches,
)
from second_derivative.errors import DataError

GRID = pd.date_range("1990-01-05", periods=1200, freq="W-FRI").as_unit("s")


def gaps(q: list[float], c: list[float]) -> np.ndarray:
    """One comparison's (1, L, M) absolute gaps for one score."""
    out: np.ndarray = np.abs(np.array(q)[:, None] - np.array(c)[None, :])[None]
    return out


def random_panel(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = np.clip(np.cumsum(rng.normal(0, 4, (len(GRID), len(SCORES))), axis=0) % 200, 0, 200)
    out = pd.DataFrame(np.abs(x - 100), index=GRID, columns=list(SCORES))
    out.iloc[:120, 1] = np.nan
    return out


def ramp_panel(as_of_pos: int, start: int, n_weeks: int) -> pd.DataFrame:
    """Zeros everywhere, a 40-to-90 ramp over the 52 weeks to `as_of_pos` (the query) and the same
    ramp over `n_weeks` weeks from `start` (an episode moving at 52 / n_weeks of today's pace)."""
    values = np.zeros((len(GRID), len(SCORES)))
    values[as_of_pos - 51 : as_of_pos + 1] = np.linspace(40, 90, 52)[:, None]
    values[start : start + n_weeks] = np.linspace(40, 90, n_weeks)[:, None]
    return pd.DataFrame(values, index=GRID, columns=list(SCORES))


def episode(peak: int, trough: int) -> Episode:
    d = Decline(GRID[peak], GRID[trough], GRID[trough + 10], 100.0, 80.0)
    return Episode("spx", "episode", d, False)


# ---- band and DTW against hand-computed values


def test_band_by_hand() -> None:
    # Positions 0, .5, 1 against 0, 1/3, 2/3, 1: within 0.25 of each other.
    expected = [[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]]
    assert band(3, 4).astype(int).tolist() == expected
    assert band(5, 5, 0.0).astype(int).tolist() == np.eye(5, dtype=int).tolist()
    with pytest.raises(DataError):
        band(1, 4)


def test_dtw_by_hand_with_and_without_the_band() -> None:
    # Query 0 1 2 against 0 2 2 2. In the band the path is (0,0) (1,1) (1,2) (2,3) with gaps
    # 0 1 1 0 and weights 2 2 1 2: cost 3 / 7. Without it, (0,0) (1,0) (2,1) (2,2) (2,3): gaps
    # 0 1 0 0 0, weights 2 1 2 1 1, cost 1 / 7.
    local = gaps([0, 1, 2], [0, 2, 2, 2])
    assert dtw_cost(local, band(3, 4))[0] == pytest.approx(3 / 7)
    assert dtw_cost(local, np.ones((3, 4), dtype=bool))[0] == pytest.approx(1 / 7)


def test_dtw_identical_and_offset_series() -> None:
    q = [3.0, 1.0, 4.0, 1.0, 5.0]
    assert dtw_cost(gaps(q, q), band(5, 5))[0] == pytest.approx(0.0)
    # Every gap is 7 whatever the path, and the weights sum to L + M: the cost is 7.
    local = np.full((1, 5, 6), 7.0)
    assert dtw_cost(local, band(5, 6))[0] == pytest.approx(7.0)


def test_dtw_no_path_inside_the_band_is_infinite() -> None:
    # Two weeks against three: (0, 0) and (1, 2) are allowed, nothing joins them.
    assert math.isinf(dtw_cost(np.zeros((1, 2, 3)), band(2, 3))[0])


def test_dtw_runs_comparisons_independently() -> None:
    local = np.concatenate([gaps([0, 1, 2], [0, 2, 2, 2]), gaps([0, 1, 2], [0, 1, 1, 2])])
    np.testing.assert_allclose(dtw_cost(local, band(3, 4)), [3 / 7, 0.0])


# ---- stretches, speed ratio and missing scores


@pytest.mark.parametrize(("n_weeks", "ratio"), [(52, 1.0), (65, 1.25), (39, 0.75), (78, 1.25)])
def test_speed_ratio_of_a_stretched_copy(n_weeks: int, ratio: float) -> None:
    """The same ramp over 65 weeks is today at 1.25 times the episode's pace; over 78 weeks it
    is beyond the band, so the best stretch is the fastest allowed."""
    as_of_pos, start = 1000, 300
    p = ramp_panel(as_of_pos, start, n_weeks)
    end = GRID[start + n_weeks - 1]
    out = stretch_costs(p, GRID[as_of_pos], 52, pd.DatetimeIndex([end]))
    assert out.loc[end, "speed_ratio"] == pytest.approx(ratio)
    if n_weeks <= 65:
        assert out["cost"].iloc[0] < 0.5


def test_stretch_lengths_cover_the_band() -> None:
    """The 26-week query allows stretches of 20 to 32 weeks (ratio 0.77 to 1.23)."""
    p = ramp_panel(1000, 300, 52)
    q = p.copy()
    q.iloc[1000 - 25 : 1001] = np.linspace(40, 90, 26)[:, None]
    q.iloc[300:400] = 0.0
    q.iloc[300:340] = np.linspace(40, 90, 40)[:, None]
    end = GRID[339]
    out = stretch_costs(q, GRID[1000], 26, pd.DatetimeIndex([end]))
    assert out.loc[end, "speed_ratio"] == pytest.approx(32 / 26)


def test_missing_scores_are_left_out_of_the_gap() -> None:
    """A stretch without Recession Risk is compared on the other three; a fourth score that
    differs would add to the gap."""
    p = ramp_panel(1000, 300, 52)
    end = GRID[351]
    p.iloc[300:352, 1] = np.nan
    out = stretch_costs(p, GRID[1000], 52, pd.DatetimeIndex([end]))
    assert out.loc[end, "cost"] == pytest.approx(0.0)
    p.iloc[300:352, 1] = 0.0
    assert stretch_costs(p, GRID[1000], 52, pd.DatetimeIndex([end]))["cost"].iloc[0] > 10
    p.iloc[300:352, :3] = np.nan
    assert stretch_costs(p, GRID[1000], 52, pd.DatetimeIndex([end]))["cost"].isna().all()


def test_stretch_costs_reject_bad_requests() -> None:
    p = random_panel(0)
    with pytest.raises(DataError, match="not a week"):
        stretch_costs(p, GRID[500] + pd.Timedelta(days=1), 52, GRID[[300]])
    with pytest.raises(DataError, match="end week"):
        stretch_costs(p, GRID[500], 52, GRID[[501]])
    with pytest.raises(DataError, match="fewer than"):
        stretch_costs(p, GRID[30], 52, GRID[[10]])
    sparse = p.copy()
    sparse.iloc[:, :3] = np.nan
    with pytest.raises(DataError, match="too few"):
        stretch_costs(sparse, GRID[500], 52, GRID[[300]])


def test_too_early_end_weeks_have_no_stretch() -> None:
    out = stretch_costs(random_panel(0), GRID[500], 52, GRID[[10, 38, 300]])
    assert out["cost"].isna().tolist() == [True, False, False]
    assert out.loc[GRID[38], "speed_ratio"] == pytest.approx(39 / 52)


# ---- matches per episode


def test_aligned_position_is_the_end_of_the_matching_stretch() -> None:
    p = ramp_panel(1000, 300, 65)
    e = episode(320, 340)
    out = trendline_matches(p, GRID[1000], [e], GRID, 52)
    row = out.iloc[0]
    assert row["week"] == GRID[364]
    assert row["weeks_from_peak"] == 44
    assert row["weeks_from_trough"] == 24
    assert row["speed_ratio"] == pytest.approx(1.25)


def test_matches_sort_by_cost_and_refuse_unknown_episodes() -> None:
    p = random_panel(1)
    e1, e2 = episode(300, 320), episode(600, 640)
    as_of = GRID[640 + WEEKS_AFTER_TROUGH + PURGE_WEEKS]
    out = trendline_matches(p, as_of, [e2, e1], GRID, 26)
    assert sorted(out["episode"]) == sorted([e1.id, e2.id])
    assert out["cost"].is_monotonic_increasing
    with pytest.raises(DataError, match="not known"):
        trendline_matches(p, as_of - pd.Timedelta(weeks=1), [e1, e2], GRID, 26)
    assert trendline_matches(p, as_of, [], GRID, 26).empty


def test_given_costs_give_the_same_matches_and_must_cover_the_windows() -> None:
    p = random_panel(2)
    e1, e2 = episode(300, 320), episode(600, 640)
    as_of = GRID[640 + WEEKS_AFTER_TROUGH + PURGE_WEEKS]
    ends = GRID[: GRID.searchsorted(as_of - pd.Timedelta(weeks=PURGE_WEEKS), side="right")]
    costs = stretch_costs(p, as_of, 26, ends)
    pd.testing.assert_frame_equal(
        trendline_matches(p, as_of, [e1, e2], GRID, 26, costs=costs),
        trendline_matches(p, as_of, [e1, e2], GRID, 26),
    )
    with pytest.raises(DataError, match="miss some window weeks"):
        trendline_matches(p, as_of, [e1, e2], GRID, 26, costs=costs.iloc[:400])


@settings(max_examples=10, deadline=None)
@given(seed=st.integers(0, 10_000), cut=st.integers(700, 1150))
def test_truncating_data_after_the_match_date_changes_nothing(seed: int, cut: int) -> None:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(GRID[0], GRID[-1])
    closes = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(days)))), index=days)
    rec = pd.Series(0.0, index=pd.date_range("1989-01-01", "2014-12-01", freq="MS"))
    p = random_panel(seed)
    as_of = GRID[cut]

    def run(c: pd.Series, panel: pd.DataFrame) -> pd.DataFrame:
        eps = known_episodes("spx", c, rec, as_of, GRID)
        return trendline_matches(panel, as_of, eps, GRID, 52)

    full = run(closes, p)
    assert not full.empty
    pd.testing.assert_frame_equal(full, run(closes.loc[:as_of], p.loc[:as_of]))
    changed = p.copy()
    changed.loc[as_of + pd.Timedelta(days=1) :] = 0.0
    pd.testing.assert_frame_equal(full, run(closes, changed))


def test_ties_go_to_the_earliest_week_and_the_speed_ratio_nearest_one() -> None:
    """On flat scores every stretch of every length costs 0."""
    p = pd.DataFrame(50.0, index=GRID, columns=list(SCORES))
    e = episode(300, 320)  # window from week 196
    out = trendline_matches(p, GRID[1000], [e], GRID, 52)
    assert out.loc[0, "week"] == GRID[196]
    assert out.loc[0, "cost"] == pytest.approx(0.0)
    assert out.loc[0, "speed_ratio"] == pytest.approx(1.0)
