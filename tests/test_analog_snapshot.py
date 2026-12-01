"""Snapshot match (spec/09 "Matching" 1, CLAUDE.md §13 phase 3 step 2)."""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.analog.events import Decline
from second_derivative.analog.library import SCORES, WEEKS_AFTER_TROUGH, Episode
from second_derivative.analog.snapshot import (
    MIN_COV_WEEKS,
    PURGE_WEEKS,
    SNAPSHOT_FEATURES,
    known_episodes,
    known_percentiles,
    mahalanobis_sq,
    shrunk_covariance,
    similarity,
    snapshot_matches,
    usable_from,
    week_similarity,
    window_weeks,
)
from second_derivative.analog.trendline import trendline_matches
from second_derivative.errors import DataError

GRID = pd.date_range("1990-01-05", periods=1200, freq="W-FRI").as_unit("s")


def panel(seed: int, weeks: pd.DatetimeIndex = GRID) -> pd.DataFrame:
    """Persistent synthetic category scores (0-100); two features start late."""
    rng = np.random.default_rng(seed)
    x = np.empty((len(weeks), len(SNAPSHOT_FEATURES)))
    x[0] = rng.normal(size=x.shape[1])
    for i in range(1, len(weeks)):
        x[i] = 0.95 * x[i - 1] + rng.normal(scale=0.3, size=x.shape[1])
    out = pd.DataFrame(50 + 15 * x, index=weeks, columns=list(SNAPSHOT_FEATURES))
    out.iloc[:150, 0] = np.nan
    out.iloc[:300, 5] = np.nan
    return out


def panel_scores(weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Four smooth score paths (0-100) over the weeks."""
    t = np.arange(len(weeks))[:, None]
    return pd.DataFrame(
        50 + 40 * np.sin(t / 20 + np.arange(len(SCORES))), index=weeks, columns=list(SCORES)
    )


def closes(seed: int) -> pd.Series:
    """Daily closes over the grid with plenty of 5%+ declines."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(GRID[0], GRID[-1])
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(days)))), index=days)


def no_recessions() -> pd.Series:
    return pd.Series(0.0, index=pd.date_range("1989-01-01", "2014-12-01", freq="MS"))


def episode(kind: str, peak: str, trough: str, recovery: str | None, depth: float) -> Episode:
    d = Decline(
        pd.Timestamp(peak),
        pd.Timestamp(trough),
        None if recovery is None else pd.Timestamp(recovery),
        100.0,
        100.0 * (1 - depth),
    )
    return Episode("spx", kind, d, False)  # type: ignore[arg-type]


# ---- covariance, distance, similarity against hand-computed values


def test_shrunk_covariance_full_shrinkage_by_hand() -> None:
    # Centred rows (-1,-1), (0,-1), (-1,1), (2,1): S = [[1.5, .5], [.5, 1]], mu = 1.25,
    # d2 = ||S - mu I||^2 / 2 = 0.3125; b2_bar = (34 - 4 * 3.75) / (2 * 16) = 0.59375 > d2,
    # so the intensity is 1 and the estimate is 1.25 I.
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 2.0]])
    np.testing.assert_allclose(shrunk_covariance(x), 1.25 * np.eye(2), atol=1e-12)


def test_shrunk_covariance_partial_shrinkage_matches_reference() -> None:
    # Sample covariance [[5.25, 5.125], [5.125, 5.25]]; scikit-learn's ledoit_wolf gives
    # intensity 0.20367340868530637, so the off-diagonal is 5.125 * (1 - 0.2037) = 4.08117378.
    x = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 5], [5, 4], [6, 6], [7, 7]], dtype=float)
    expected = np.array([[5.25, 4.08117378], [4.08117378, 5.25]])
    np.testing.assert_allclose(shrunk_covariance(x), expected, atol=1e-8)


def test_shrunk_covariance_keeps_a_spherical_sample() -> None:
    x = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    np.testing.assert_allclose(shrunk_covariance(x), 0.5 * np.eye(2), atol=1e-12)


def test_mahalanobis_by_hand() -> None:
    # inv([[2, 1], [1, 2]]) = [[2, -1], [-1, 2]] / 3.
    cov = np.array([[2.0, 1.0], [1.0, 2.0]])
    cands = np.array([[1.0, 1.0], [1.0, -1.0], [np.nan, 2.0], [np.nan, np.nan], [0.0, 0.0]])
    d2, k = mahalanobis_sq(np.zeros(2), cands, cov)
    np.testing.assert_allclose(d2[[0, 1, 2, 4]], [2 / 3, 2.0, 2.0, 0.0], atol=1e-12)
    assert math.isnan(d2[3])
    assert k.tolist() == [2, 2, 1, 0, 2]


def test_mahalanobis_uses_the_block_of_shared_features() -> None:
    # Only the second feature is shared: d2 = 2^2 / cov[1, 1] = 4 / 3.
    cov = np.array([[2.0, 1.0], [1.0, 3.0]])
    d2, k = mahalanobis_sq(np.array([np.nan, 0.0]), np.array([[50.0, 2.0]]), cov)
    assert d2[0] == pytest.approx(4 / 3)
    assert k[0] == 1
    d2, _ = mahalanobis_sq(np.zeros(2), np.array([[np.nan, 2.0]]), cov)
    assert d2[0] == pytest.approx(4 / 3)


def test_similarity_by_hand() -> None:
    # chi-square(2) survival is exp(-x / 2); chi-square(1) survival at 1 is erfc(1 / sqrt 2).
    out = similarity(np.array([2 / 3, 2.0, 0.0, np.nan]), np.array([2, 1, 3, 2]))
    assert out[0] == pytest.approx(100 * math.exp(-1 / 6))
    assert out[1] == pytest.approx(100 * math.erfc(1 / math.sqrt(2)))
    assert out[2] == pytest.approx(100.0)
    assert math.isnan(out[3])
    assert math.isnan(similarity(np.array([1.0]), np.array([0]))[0])


def test_similarity_falls_with_distance() -> None:
    out = similarity(np.array([0.5, 1.0, 4.0, 20.0]), np.full(4, 5))
    assert (np.diff(out) < 0).all()


# ---- percentiles and candidates known as of the match date


def test_known_percentiles_rank_only_past_weeks() -> None:
    p = panel(0)
    as_of = GRID[500]
    pct = known_percentiles(p, as_of)
    assert pct.index[-1] == as_of
    col = SNAPSHOT_FEATURES[1]
    past = p.loc[:as_of, col]
    expected = (past.rank(method="average") / len(past) * 100).loc[as_of]
    assert pct.loc[as_of, col] == pytest.approx(expected)
    changed = p.copy()
    changed.iloc[501:, 1] = -1e9
    pd.testing.assert_frame_equal(pct, known_percentiles(changed, as_of))


def test_known_percentiles_average_ties_and_keep_nan() -> None:
    p = panel(0).iloc[:4].copy()
    p.iloc[:, 2] = [5.0, 5.0, 1.0, 9.0]
    pct = known_percentiles(p, p.index[-1])
    assert pct.iloc[:, 2].tolist() == [62.5, 62.5, 25.0, 100.0]
    assert pct.iloc[:, 0].isna().all()


def test_usable_from_primary_needs_recovery_and_purge() -> None:
    trough_week = GRID[200]
    rec = GRID[210] + pd.Timedelta(days=1)
    e = episode(
        "episode", f"{GRID[190]:%Y-%m-%d}", f"{trough_week:%Y-%m-%d}", f"{rec:%Y-%m-%d}", 0.1
    )
    assert (
        usable_from(e, pd.Series(dtype=float), GRID) == GRID[200 + WEEKS_AFTER_TROUGH + PURGE_WEEKS]
    )
    late = episode("episode", "1993-01-01", f"{trough_week:%Y-%m-%d}", "2010-01-04", 0.1)
    assert usable_from(late, pd.Series(dtype=float), GRID) == pd.Timestamp("2010-01-04")
    open_ = episode("episode", "1993-01-01", f"{trough_week:%Y-%m-%d}", None, 0.1)
    assert usable_from(open_, pd.Series(dtype=float), GRID) is None
    near_end = episode(
        "episode", "2012-01-02", f"{GRID[-50]:%Y-%m-%d}", f"{GRID[-40]:%Y-%m-%d}", 0.1
    )
    assert usable_from(near_end, pd.Series(dtype=float), GRID) is None


def test_usable_from_leg_needs_the_ten_percent_rebound() -> None:
    days = pd.bdate_range("1990-01-01", "2014-12-31")
    c = pd.Series(100.0, index=days)
    trough = days[100]
    c.iloc[100] = 80.0
    c.iloc[101:3000] = 87.9  # 9.9% above the trough: not yet a swing low
    c.iloc[3000:] = 88.0  # exactly 10%
    e = episode("leg", f"{days[50]:%Y-%m-%d}", f"{trough:%Y-%m-%d}", None, 0.2)
    assert usable_from(e, c, GRID) == days[3000]
    c.iloc[3000:] = 87.0
    assert usable_from(e, c, GRID) is None


def test_week_similarity_rejects_bad_requests() -> None:
    p = panel(0)
    with pytest.raises(DataError, match="on or before"):
        week_similarity(p, GRID[500], GRID[[100, 501]])
    with pytest.raises(DataError, match="complete weeks"):
        week_similarity(p, GRID[MIN_COV_WEEKS - 2], GRID[[1]])
    with pytest.raises(DataError, match="not a week"):
        week_similarity(p, GRID[500] + pd.Timedelta(days=1), GRID[[1]])
    sparse = p.copy()
    sparse.iloc[:, :9] = np.nan
    with pytest.raises(DataError, match="too few"):
        week_similarity(sparse, GRID[500], GRID[[1]])


def test_week_similarity_drops_weeks_sharing_too_few_features() -> None:
    p = panel(0)
    p.iloc[10, :9] = np.nan
    p.iloc[11, :8] = np.nan
    out = week_similarity(p, GRID[900], GRID[[10, 11, 12]])
    assert math.isnan(out["similarity"].iloc[0])
    assert out["k"].tolist() == [7, 8, 14]
    assert out["similarity"].iloc[1:].notna().all()


def test_a_copy_of_today_is_the_clock_position() -> None:
    p = panel(3)
    as_of = GRID[1000]
    e = episode(
        "episode", f"{GRID[400]:%Y-%m-%d}", f"{GRID[420]:%Y-%m-%d}", f"{GRID[450]:%Y-%m-%d}", 0.2
    )
    later = episode(
        "episode", f"{GRID[600]:%Y-%m-%d}", f"{GRID[620]:%Y-%m-%d}", f"{GRID[650]:%Y-%m-%d}", 0.2
    )
    p.iloc[410] = p.iloc[1000]
    p.iloc[415] = p.iloc[1000]  # a tie inside the window: the earlier week is the clock
    p.iloc[610] = p.iloc[1000]  # a tie between episodes: the earlier week comes first
    out = snapshot_matches(p, as_of, [later, e], GRID)
    assert out["episode"].tolist() == [e.id, later.id]
    row = out.iloc[0]
    assert row["week"] == GRID[410]
    assert row["weeks_from_peak"] == 10
    assert row["weeks_from_trough"] == -10
    assert row["similarity"] == pytest.approx(100.0)
    win = window_weeks(e, GRID)
    others = week_similarity(p, as_of, pd.DatetimeIndex(win.index.drop(GRID[[410, 415]])))[
        "similarity"
    ]
    assert (others < 100.0).all()


def test_matches_sort_by_similarity_and_refuse_unknown_episodes() -> None:
    p = panel(4)
    e1 = episode(
        "episode", f"{GRID[300]:%Y-%m-%d}", f"{GRID[320]:%Y-%m-%d}", f"{GRID[340]:%Y-%m-%d}", 0.1
    )
    e2 = episode(
        "episode", f"{GRID[500]:%Y-%m-%d}", f"{GRID[520]:%Y-%m-%d}", f"{GRID[540]:%Y-%m-%d}", 0.1
    )
    as_of = GRID[520 + WEEKS_AFTER_TROUGH + PURGE_WEEKS]
    out = snapshot_matches(p, as_of, [e1, e2], GRID)
    assert sorted(out["episode"]) == sorted([e1.id, e2.id])
    assert out["similarity"].is_monotonic_decreasing
    with pytest.raises(DataError, match="not known"):
        snapshot_matches(p, as_of - pd.Timedelta(weeks=1), [e1, e2], GRID)
    assert snapshot_matches(p, as_of, [], GRID).empty


def test_known_episodes_need_recovery_and_purge() -> None:
    days = pd.bdate_range("1990-01-01", "2014-12-31")
    c = pd.Series(np.linspace(100.0, 101.0, len(days)), index=days)
    c.loc["1992-01-01":"1992-06-30"] = 90.0  # a 10% episode, recovered on 1992-07-01
    eps = known_episodes("spx", c, no_recessions(), GRID[-1], GRID)
    assert [e.id for e in eps] == ["spx-1991-12-31"]
    first = usable_from(eps[0], c, GRID)
    assert first is not None
    assert known_episodes("spx", c, no_recessions(), first, GRID) == eps
    assert known_episodes("spx", c, no_recessions(), first - pd.Timedelta(days=1), GRID) == []


def test_a_leg_inside_an_open_episode_is_known_once_it_rebounds() -> None:
    """Prices cut at the match date: the primary from 100 is still open, its first leg (100 to
    80, then 88) is confirmed. Later the index falls to 60, which on full data makes the
    primary's trough 60, so the leg would be listed apart from it either way."""
    days = pd.bdate_range("1990-01-01", "2014-12-31")
    c = pd.Series(np.linspace(100.0, 101.0, len(days)), index=days)
    c.loc["1991-01-01":] = 80.0
    c.loc["1991-03-01":] = 88.0
    c.loc["2012-01-02":] = 60.0
    as_of = GRID[-100]
    ids = [e.id for e in known_episodes("spx", c, no_recessions(), as_of, GRID)]
    assert ids == ["spx-leg-1990-12-31"]


# ---- no look-ahead


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), cut=st.integers(600, 1150))
def test_truncating_data_after_the_match_date_changes_nothing(seed: int, cut: int) -> None:
    """Episodes rebuilt from closes cut at the match date, and a panel cut there, give the same
    matches as the full data."""
    as_of = GRID[cut]
    full_closes = closes(seed)
    full_panel = panel(seed)
    rec = no_recessions()

    def run(c: pd.Series, p: pd.DataFrame) -> pd.DataFrame:
        return snapshot_matches(p, as_of, known_episodes("spx", c, rec, as_of, GRID), GRID)

    full = run(full_closes, full_panel)
    truncated = run(full_closes.loc[:as_of], full_panel.loc[:as_of])
    assert not full.empty
    pd.testing.assert_frame_equal(full, truncated)
    changed = full_panel.copy()
    changed.loc[as_of + pd.Timedelta(days=1) :] = 0.0
    pd.testing.assert_frame_equal(full, run(full_closes, changed))


def test_a_thursday_grid_week_counts_the_purge_in_grid_weeks() -> None:
    """Regression: when the match week ends on a Thursday (Good Friday), an episode whose
    window ended exactly `PURGE_WEEKS` grid weeks earlier is known (as `usable_from` says),
    although fewer than 52 x 7 days have passed."""
    grid = GRID.copy()
    grid = pd.DatetimeIndex([*grid[:424], grid[424] - pd.Timedelta(days=1), *grid[425:]])
    e = episode("episode", str(grid[300].date()), str(grid[320].date()), str(grid[330].date()), 0.1)
    as_of = grid[424]
    assert usable_from(e, pd.Series(dtype=float), grid) == as_of
    out = snapshot_matches(panel(4, grid), as_of, [e], grid)
    assert list(out["episode"]) == [e.id]
    trend = trendline_matches(panel_scores(grid), as_of, [e], grid, 26)
    assert list(trend["episode"]) == [e.id]
    with pytest.raises(DataError, match="not known"):
        snapshot_matches(panel(4, grid), grid[423], [e], grid)
