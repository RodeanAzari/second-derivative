"""Analog forecast (spec/09 "Forecast", CLAUDE.md §13 phase 3 step 4)."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from second_derivative.analog.events import Decline
from second_derivative.analog.forecast import (
    MAX_MATCHES,
    NO_SKILL,
    build_forecast,
    candidate_matches,
    differences,
    match_outcomes,
    near_miss_weeks,
    render,
    select_matches,
    trend_similarity,
    weighted_quantiles,
)
from second_derivative.analog.library import SCORES, Episode, WarningRun
from second_derivative.analog.snapshot import PURGE_WEEKS, SNAPSHOT_FEATURES, known_episodes
from second_derivative.analog.trendline import LENGTHS, stretch_costs, trendline_matches
from second_derivative.errors import DataError

GRID = pd.date_range("1990-01-05", periods=200, freq="W-FRI").as_unit("s")
DAYS = pd.bdate_range(GRID[0], GRID[-1])


def flat_closes(lows: dict[int, float]) -> pd.Series:
    """Daily closes of 100, except the given grid weeks (by position) closing at the given value."""
    s = pd.Series(100.0, index=DAYS)
    for pos, value in lows.items():
        s.iloc[int(s.index.searchsorted(GRID[pos]))] = value
    return s


def ep(recovery: int | None, kind: str = "episode", eid_peak: int = 20) -> Episode:
    """Peak at week 20, trough at week 40: the window runs to week 92."""
    d = Decline(GRID[eid_peak], GRID[40], None if recovery is None else GRID[recovery], 100.0, 80.0)
    return Episode("spx", kind, d, False)  # type: ignore[arg-type]


# ---- small pieces by hand


def test_trend_similarity_by_hand() -> None:
    ref = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    got = trend_similarity(ref, np.array([2.5, 0.0, 4.0, 2.0, np.nan]))
    # Above 2.5: 3, 4 (half). Above 0: all. Above 4: none. Above 2 (a tie is not above): 3, 4.
    np.testing.assert_allclose(got, [50.0, 100.0, 0.0, 50.0, np.nan])
    with pytest.raises(DataError):
        trend_similarity(np.array([np.nan]), np.array([1.0]))


def test_weighted_quantiles_by_hand() -> None:
    v = np.array([4.0, 1.0, 3.0, 2.0])
    # Equal weights, cumulative 0.25 0.5 0.75 1 on the sorted values 1 2 3 4.
    np.testing.assert_allclose(
        weighted_quantiles(v, np.ones(4), (0.1, 0.25, 0.5, 0.75, 0.9)), [1, 1, 2, 3, 4]
    )
    # Weight 0.7 on the value 3 (cumulative 0.1 0.2 0.9 1.0).
    w = np.array([0.1, 0.1, 0.7, 0.1])
    np.testing.assert_allclose(weighted_quantiles(v, w, (0.1, 0.5, 0.9, 0.95)), [1, 3, 3, 4])
    inf = weighted_quantiles(np.array([1.0, np.inf]), np.array([1.0, 3.0]), (0.2, 0.5))
    assert inf[0] == 1.0
    assert np.isinf(inf[1])
    with pytest.raises(DataError):
        weighted_quantiles(v, np.zeros(4))
    with pytest.raises(DataError):
        weighted_quantiles(np.array([]), np.array([]))


def cands_frame(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "episode": [r[0] for r in rows],
            "week": pd.to_datetime([r[1] for r in rows]),
            "weeks_from_peak": 0,
            "weeks_from_trough": 0,
            "snapshot_similarity": [r[2] for r in rows],
            "trend_similarity": [r[3] for r in rows],
            "speed_ratio": 1.0,
        }
    )


def test_select_matches_blends_filters_and_counts_a_week_once() -> None:
    c = cands_frame(
        [
            ("a", "1990-01-05", 80.0, 40.0),  # 0.25: 50
            ("b", "1990-01-12", 20.0, 100.0),  # 0.25: 80
            ("c", "1990-01-12", 60.0, 90.0),  # same week as b: 82.5, kept instead of b
            ("d", "1990-01-19", 10.0, 20.0),  # 17.5: below 25
        ]
    )
    got = select_matches(c, 0.25, 25.0)
    assert list(got["episode"]) == ["c", "a"]
    np.testing.assert_allclose(got["similarity"], [82.5, 50.0])
    assert list(select_matches(c, 1.0, 0.0)["episode"]) == ["a", "c", "d"]
    with pytest.raises(DataError):
        select_matches(c, 1.5, 0.0)


def test_select_matches_keeps_at_most_the_maximum() -> None:
    rows = [(f"e{i}", str(GRID[i].date()), 50.0 + i, 50.0 + i) for i in range(MAX_MATCHES + 5)]
    got = select_matches(cands_frame(rows), 0.5, 0.0)
    assert len(got) == MAX_MATCHES
    assert got["episode"].iloc[0] == f"e{MAX_MATCHES + 4}"


# ---- outcomes read from an episode


def test_outcomes_by_hand_at_today_s_pace() -> None:
    # A low of 85 at week 60, ten weeks after the clock (week 50); a lower close after the
    # window's end (week 92) is never read.
    closes = flat_closes({60: 85.0, 95: 50.0})
    got = match_outcomes(ep(recovery=70), GRID[50], 1.0, closes, GRID)
    assert got["further_decline"] == pytest.approx(0.15)
    assert got["weeks_to_low"] == pytest.approx(10.0)
    assert got["weeks_to_recovery"] == pytest.approx(20.0)
    assert (got["fall_10_6m"], got["fall_20_6m"]) == (1.0, 0.0)
    assert (got["fall_10_12m"], got["fall_20_12m"]) == (1.0, 0.0)
    assert got["censored"] == 1.0  # 50 + 52 > 92


def test_a_faster_market_halves_the_weeks_and_shortens_the_horizon() -> None:
    # Speed ratio 0.5: today's 26 weeks are 13 episode weeks. The low at week 60 is 10 episode
    # weeks ahead: inside 12 months (26 episode weeks), outside 6 months (13 weeks) if moved to 64.
    closes = flat_closes({64: 85.0})
    got = match_outcomes(ep(recovery=70), GRID[50], 0.5, closes, GRID)
    assert got["weeks_to_low"] == pytest.approx(28.0)
    assert got["weeks_to_recovery"] == pytest.approx(40.0)
    assert (got["fall_10_6m"], got["fall_10_12m"]) == (0.0, 1.0)
    assert got["censored"] == 0.0  # 50 + 26 <= 92


def test_exactly_ten_percent_counts_and_no_fall_reads_zero() -> None:
    got = match_outcomes(ep(recovery=70), GRID[50], 1.0, flat_closes({55: 90.0}), GRID)
    assert got["further_decline"] == pytest.approx(0.10)
    assert got["fall_10_6m"] == 1.0
    flat = match_outcomes(ep(recovery=70), GRID[50], 1.0, flat_closes({}), GRID)
    assert (flat["further_decline"], flat["weeks_to_low"], flat["fall_10_12m"]) == (0.0, 0.0, 0.0)


def test_recovery_after_the_window_is_beyond_the_record() -> None:
    closes = flat_closes({})
    assert np.isinf(
        match_outcomes(ep(recovery=100), GRID[50], 1.0, closes, GRID)["weeks_to_recovery"]
    )
    assert np.isinf(
        match_outcomes(ep(recovery=None), GRID[50], 1.0, closes, GRID)["weeks_to_recovery"]
    )
    assert match_outcomes(ep(recovery=45), GRID[50], 1.0, closes, GRID)["weeks_to_recovery"] == 0.0


def test_outcomes_reject_bad_requests() -> None:
    closes = flat_closes({})
    with pytest.raises(DataError):
        match_outcomes(ep(recovery=70), GRID[50], 0.0, closes, GRID)
    with pytest.raises(DataError):
        match_outcomes(ep(recovery=70), GRID[50] + pd.Timedelta(days=1), 1.0, closes, GRID)
    with pytest.raises(DataError):
        match_outcomes(ep(recovery=70), GRID[93], 1.0, closes, GRID)  # after the window


# ---- the forecast from selected matches


def test_build_forecast_by_hand() -> None:
    # Three episodes with the same window; clock weeks 50, 51, 52; lows 85 at week 60 (seen
    # from all three), and similarities 90, 50, 30 (weights 9/17, 5/17, 3/17).
    episodes = [ep(70, eid_peak=p) for p in (20, 21, 22)]
    ids = [e.id for e in episodes]
    c = cands_frame([(ids[i], str(GRID[50 + i].date()), s, s) for i, s in enumerate((90, 50, 30))])
    closes = flat_closes({60: 85.0})
    tags = {ids[0]: ["credit", "recession"], ids[1]: ["credit"]}
    near = GRID[[51]]
    fc = build_forecast(c, episodes, {"spx": closes}, GRID, 0.5, 0.0, tags, near)
    assert fc is not None
    np.testing.assert_allclose(fc.matches["weight"], [9 / 17, 5 / 17, 3 / 17])
    assert fc.decline_type == pytest.approx(
        {"credit": 14 / 17, "recession": 9 / 17, "untagged": 3 / 17}
    )
    assert fc.near_miss_share == pytest.approx(5 / 17)
    assert fc.chances["fall_10_12m"] == pytest.approx(1.0)
    assert fc.chances["fall_20_12m"] == 0.0
    # Weeks to the low: 10, 9, 8 (cumulative weight from the bottom 3/17, 8/17, 1): median 10.
    assert fc.ranges.loc["weeks_to_low", "q50"] == pytest.approx(10.0)
    assert fc.ranges.loc["weeks_to_low", "q10"] == pytest.approx(8.0)
    assert fc.best_similarity == 90.0
    assert fc.typical_similarity == 50.0
    assert fc.agreement == pytest.approx(0.0)
    text = render(fc, GRID[150], 3, 0.5, 0.0, [[("x", 12.0)]] * 3, np.full(5, 0.05))
    assert "credit 82%" in text
    assert NO_SKILL in text
    assert "equally weighted: 5.0% [5.0, 5.0] [5.0, 5.0]" in text
    assert "equally weighted" not in render(fc, GRID[150], 3, 0.5, 0.0)


def test_fewer_than_three_matches_is_no_close_match() -> None:
    episodes = [ep(70, eid_peak=p) for p in (20, 21, 22)]
    ids = [e.id for e in episodes]
    c = cands_frame([(ids[i], str(GRID[50 + i].date()), s, s) for i, s in enumerate((90, 60, 30))])
    closes = {"spx": flat_closes({})}
    assert build_forecast(c, episodes, closes, GRID, 0.5, 50.0, {}, GRID[:0]) is None
    text = render(None, GRID[150], 3, 0.5, 50.0)
    assert "No close historical match" in text
    assert NO_SKILL in text


def test_differences_and_near_miss_weeks_by_hand() -> None:
    weeks = GRID[:4]
    p = pd.DataFrame(np.nan, index=weeks, columns=list(SNAPSHOT_FEATURES))
    a, b, c = SNAPSHOT_FEATURES[:3]
    p[a] = [1.0, 2.0, 3.0, 4.0]  # percentiles 25 50 75 100
    p[b] = [4.0, 3.0, 2.0, 1.0]  # 100 75 50 25
    p[c] = [1.0, np.nan, 1.0, 1.0]  # tied: 66.7 everywhere it exists
    got = differences(p, weeks[3], [weeks[0], weeks[1]], top=2)
    assert [f for f, _ in got[0]] == [a, b]
    assert [g for _, g in got[0]] == pytest.approx([75.0, -75.0])
    assert [f for f, _ in got[1]] == [a, b]
    assert [g for _, g in got[1]] == pytest.approx([50.0, -50.0])
    runs = [
        WarningRun(GRID[2], GRID[4], 3, 80.0, "near_miss"),
        WarningRun(GRID[7], GRID[8], 2, 80.0, "followed"),
    ]
    assert list(near_miss_weeks(runs, GRID)) == list(GRID[2:5])


# ---- no look-ahead, end to end on synthetic data

LONG = pd.date_range("1990-01-05", periods=900, freq="W-FRI").as_unit("s")


def synthetic(seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    cols = [*SCORES, *SNAPSHOT_FEATURES]
    x = np.empty((len(LONG), len(cols)))
    x[0] = rng.normal(size=len(cols))
    for i in range(1, len(LONG)):
        x[i] = 0.95 * x[i - 1] + rng.normal(scale=0.3, size=len(cols))
    panel = pd.DataFrame(np.clip(50 + 15 * x, 0, 100), index=LONG, columns=cols)
    days = pd.bdate_range(LONG[0], LONG[-1])
    closes = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(days)))), index=days)
    return panel, closes


@settings(max_examples=5, deadline=None)
@given(seed=st.integers(0, 10_000), cut=st.integers(500, 880))
@example(seed=6798, cut=513)  # no close match: that answer must not depend on the future either
def test_truncating_data_after_the_match_date_changes_nothing(seed: int, cut: int) -> None:
    as_of = LONG[cut]
    panel, closes = synthetic(seed)
    rec = pd.Series(0.0, index=pd.date_range("1989-01-01", "2008-12-01", freq="MS"))

    def run(c: pd.Series, p: pd.DataFrame) -> pd.DataFrame | None:
        eps = known_episodes("spx", c, rec, as_of, LONG)
        cands = candidate_matches(p, as_of, eps, LONG)
        fc = build_forecast(cands, eps, {"spx": c}, LONG, 0.5, 0.0, {}, LONG[:0])
        return None if fc is None else fc.matches

    full = run(closes, panel)
    cut_run = run(closes.loc[:as_of], panel.loc[:as_of])
    changed_p, changed_c = panel.copy(), closes.copy()
    changed_p.loc[as_of + pd.Timedelta(days=1) :] = 0.0
    changed_c.loc[as_of + pd.Timedelta(days=1) :] = 1.0
    changed = run(changed_c, changed_p)
    if full is None:
        assert cut_run is None
        assert changed is None
        return
    assert cut_run is not None
    assert changed is not None
    pd.testing.assert_frame_equal(full, cut_run)
    pd.testing.assert_frame_equal(full, changed)


def test_trend_similarity_is_ranked_among_weeks_a_year_before_the_match_date() -> None:
    """The reference costs are the best stretches ending up to `PURGE_WEEKS` before the match
    date: the recent past (where today's own path costs 0) is never in it."""
    panel, closes = synthetic(3)
    as_of = LONG[700]
    rec = pd.Series(0.0, index=pd.date_range("1989-01-01", "2008-12-01", freq="MS"))
    eps = known_episodes("spx", closes, rec, as_of, LONG)
    got = candidate_matches(panel, as_of, eps, LONG).set_index("episode")
    assert len(got) >= 3
    ref_weeks = LONG[as_of - pd.Timedelta(weeks=PURGE_WEEKS) >= LONG]
    expected = []
    for length in LENGTHS:
        ref = stretch_costs(panel, as_of, length, ref_weeks)["cost"].to_numpy()
        best = trendline_matches(panel, as_of, eps, LONG, length).set_index("episode")["cost"]
        share = (ref[None, :] > best.to_numpy()[:, None]).sum(1) / (~np.isnan(ref)).sum()
        expected.append(pd.Series(100.0 * share, index=best.index))
    want = pd.concat(expected, axis=1).mean(axis=1)
    np.testing.assert_allclose(got["trend_similarity"], want.loc[got.index])
