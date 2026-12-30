"""Bootstraps (M1) and validation schemes (purged walk-forward, CPCV, LOEO)."""

import itertools
import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from arch.bootstrap import optimal_block_length
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.analog.events import Decline
from second_derivative.backtest.labels import add_months
from second_derivative.errors import DataError
from second_derivative.validation import bootstrap as bs
from second_derivative.validation import cv
from second_derivative.validation import scorecard as sc
from second_derivative.validation.metrics import auc, warning_quality

# --- Bootstraps -------------------------------------------------------------------------------


def test_stationary_indices_are_wrapped_blocks_of_geometric_length() -> None:
    rng = np.random.default_rng(1)
    n, mean_block = 200_000, 25.0
    idx = bs.stationary_indices(n, mean_block, rng)
    assert idx.dtype == np.int64
    assert int(np.min(idx)) >= 0
    assert int(np.max(idx)) < n
    # Inside a block each step moves to the next row, wrapping from n - 1 to 0.
    step = (np.diff(idx) % n) == 1
    # Block starts are the other steps (plus a start that happens to land on the next row,
    # chance 1/n): their rate is 1/mean_block.
    assert (~step).mean() == pytest.approx(1 / mean_block, rel=0.05)
    # Same seed, same draw; a mean block of 1 is the ordinary i.i.d. bootstrap.
    again = bs.stationary_indices(n, mean_block, np.random.default_rng(1))
    np.testing.assert_array_equal(idx, again)
    iid = bs.stationary_indices(10_000, 1.0, np.random.default_rng(2))
    assert ((np.diff(iid) % 10_000) == 1).mean() < 0.01


def test_stationary_indices_draw_every_row_equally_often() -> None:
    # Wrapping makes every row equally likely (Politis & Romano 1994): a block that ran off
    # the end instead of wrapping would pile draws onto the last rows.
    rng = np.random.default_rng(9)
    n = 50
    counts = np.zeros(n)
    for _ in range(4000):
        counts += np.bincount(bs.stationary_indices(n, 20.0, rng), minlength=n)
    share = counts / counts.sum()
    np.testing.assert_allclose(share, 1 / n, rtol=0.1)


def test_block_length_grows_with_persistence_and_respects_the_floor() -> None:
    rng = np.random.default_rng(4)
    e = rng.normal(size=3000)
    ar = np.zeros(3000)
    for i in range(1, 3000):
        ar[i] = 0.95 * ar[i - 1] + e[i]
    assert bs.block_length(e, 1.0) < 5
    assert bs.block_length(ar, 1.0) > 30
    assert bs.block_length(e, 52.0) == 52.0  # never below the label horizon
    with pytest.raises(DataError, match="NaN"):
        bs.block_length(np.r_[e[:10], np.nan], 1.0)


def test_block_length_says_when_a_series_is_too_short_to_measure() -> None:
    e = np.random.default_rng(4).normal(size=bs.MIN_BLOCK_ROWS)
    assert bs.block_length(e, 13.0) >= 13.0
    with pytest.raises(DataError, match="10 rows"):
        bs.block_length(e[:-1], 13.0)
    with pytest.raises(ValueError, match="at least 11 rows"):  # the library's own limit
        optimal_block_length(e[:-1])


def test_a_series_that_never_changes_gets_the_least_block_length() -> None:
    assert bs.block_length(np.ones(20), 13.0) == 13.0
    assert bs.block_length(np.ones((20, 2)), 13.0) == 13.0


def test_skill_on_too_few_weeks_counts_as_no_skill() -> None:
    """Eight scored weeks, as in a simulated sector (spec/decisions.md 2026-12-29)."""
    rng = np.random.default_rng(8)
    dates = pd.date_range("1990-01-05", periods=60, freq="W-FRI")
    y = (np.arange(60) % 5 == 0).astype(float)
    x = y + rng.normal(size=60)
    split = [cv.Split("last", np.arange(52), np.arange(52, 60))]
    s = sc.skill(x, y, np.ones(60, bool), (x > 1).astype(float), dates, 3, 50, rng, split)
    assert (s.auc10, s.bss10, s.j10) == (0.5, 0.0, 0.0)
    assert np.isnan(s.auc_ci).all()
    assert np.isfinite([s.bss, s.log_loss, s.hit, s.false_alarm]).all()


def test_episode_bootstrap_keeps_whole_episodes_and_calm_spells() -> None:
    episode = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0], dtype=bool)
    eps, calm = bs.segments(episode)
    assert [e.tolist() for e in eps] == [[2, 3, 4], [8, 9]]
    assert [c.tolist() for c in calm] == [[0, 1], [5, 6, 7], [10]]
    rng = np.random.default_rng(0)
    whole = {tuple(r.tolist()) for r in eps + calm}
    for _ in range(50):
        idx = bs.episode_indices(eps, calm, rng)
        # Cut the draw where it stops moving one row forward: every piece is a whole segment.
        pieces = np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)
        joined: list[tuple[int, ...]] = []
        for piece in pieces:
            # Two segments that happen to be adjacent in time join into one piece.
            rest = piece.tolist()
            while rest:
                seg = next(s for s in whole if tuple(rest[: len(s)]) == s)
                joined.append(seg)
                rest = rest[len(seg) :]
        assert sum(episode[list(s)].all() for s in joined) == 2  # two episodes, two calm...
        assert sum(not episode[list(s)].any() for s in joined) == 3  # ...and three calm spells
    with pytest.raises(DataError, match="episode"):
        bs.episode_indices([], calm, rng)


def test_bootstrap_records_undefined_draws_as_nan() -> None:
    y = np.r_[np.zeros(30), np.ones(2)]
    score = np.arange(32.0)
    out = bs.stationary_bootstrap(
        lambda i: auc(y[i], score[i]), 32, 2.0, 300, np.random.default_rng(0)
    )
    assert np.isnan(out).any()  # some draws hold no event
    assert np.nanmin(out) >= 0.0
    lo, hi = bs.interval(out)
    assert 0 <= lo <= hi <= 1


def _plain_parts(
    x: np.ndarray, y: np.ndarray, prob: np.ndarray, base: np.ndarray, flag: np.ndarray,
    calm: np.ndarray, reps: int, min_block: float, rng: np.random.Generator,
) -> tuple[np.ndarray, int]:  # fmt: skip
    """`bs.pessimistic_parts` from the metric functions, draw by draw; and the undefined draws."""
    block = bs.block_length(x, min_block)
    eps, quiet = bs.segments(y == 1)
    draws = []
    for whole_episodes in (False, True):
        vals = np.full((reps, 3), np.nan)
        for b in range(reps):
            i = (
                bs.episode_indices(eps, quiet, rng)
                if whole_episodes
                else bs.stationary_indices(len(y), block, rng)
            )
            try:
                j = warning_quality(y[i][calm[i]], flag[i][calm[i]]).j
                a = auc(y[i], x[i])
            except DataError:
                continue
            err, ref = np.mean((prob[i] - y[i]) ** 2), np.mean((base[i] - y[i]) ** 2)
            vals[b] = a, 1.0 - err / ref, j
        draws.append(vals)
    p10 = [min(bs.pessimistic(d[:, k]) for d in draws) for k in range(3)]
    undefined = sum(int(np.isnan(d[:, 0]).sum()) for d in draws)
    return np.r_[p10, bs.interval(draws[0][:, 0]), bs.interval(draws[1][:, 0])], undefined


@pytest.mark.parametrize("case", ["ties", "few events", "a missing flag"])
def test_pessimistic_parts_equal_the_metrics_on_every_draw(case: str) -> None:
    rng = np.random.default_rng(5)
    n = 300
    x = np.round(np.cumsum(rng.normal(size=n)), 1)  # rounding gives ties
    y = np.zeros(n)
    y[40:60] = y[200:215] = 1.0
    if case == "few events":
        y[40:60] = 0.0
    calm = rng.random(n) < 0.7
    flag = (x > np.quantile(x, 0.6)).astype(float)
    flag[np.flatnonzero(~calm)[:20]] = np.nan  # never read: not an early-warning row
    if case == "a missing flag":
        flag[np.flatnonzero(calm)[7]] = np.nan  # draws holding this row are undefined
    prob, base = 1 / (1 + np.exp(-x / 5)), np.full(n, 0.1)
    args = (x, y, prob, base, flag, calm, 200, 10.0)
    want, undefined = _plain_parts(*args, np.random.default_rng(1))
    got = bs.pessimistic_parts(*args, np.random.default_rng(1))
    np.testing.assert_array_equal(
        np.r_[got.auc10, got.bss10, got.j10, got.auc_block, got.auc_episode], want
    )
    assert 0 < undefined < 390  # some draws hold one class only; most cases must not


def test_interval_pessimistic_and_wider() -> None:
    v = np.r_[np.arange(101.0), np.nan]
    np.testing.assert_allclose(bs.interval(v, 0.8), (10.0, 90.0))
    np.testing.assert_allclose(bs.interval(v), (2.5, 97.5))
    assert bs.pessimistic(v) == pytest.approx(10.0)
    assert bs.wider((0.0, 1.0), (0.2, 1.5)) == (0.2, 1.5)
    assert bs.wider((0.0, 2.0), (0.2, 1.5)) == (0.0, 2.0)
    with pytest.raises(DataError, match="no defined"):
        bs.interval([np.nan])


def test_stationary_bootstrap_interval_covers_about_95_percent() -> None:
    # §10b.8: a simulation checks that bootstrap 95% intervals cover the true value about 95%
    # of the time. AR(1) with phi 0.5 and mean 0; statistic = sample mean.
    rng = np.random.default_rng(2026)
    n, sims, reps = 400, 200, 400
    covered = 0
    for _ in range(sims):
        e = rng.normal(size=n + 100)
        x = np.zeros(n + 100)
        for i in range(1, n + 100):
            x[i] = 0.5 * x[i - 1] + e[i]
        x = x[100:]
        block = bs.block_length(x, 1.0)

        def mean(i: np.ndarray, x: np.ndarray = x) -> float:
            return float(x[i].mean())

        draws = bs.stationary_bootstrap(mean, n, block, reps, rng)
        lo, hi = bs.interval(draws)
        covered += lo <= 0.0 <= hi
    # Block-bootstrap intervals run a little narrow in small samples (spec/10 §10c.6).
    assert 0.88 <= covered / sims <= 0.99


# --- Validation schemes ---------------------------------------------------------------------

MONTHS = pd.date_range("2000-01-01", "2002-12-01", freq="MS")


def test_purge_mask_hand_example() -> None:
    test = np.asarray((MONTHS.year == 2001) & (MONTHS.month <= 6))  # Jan-Jun 2001
    keep = cv.purge_mask(MONTHS, test, horizon_months=3, embargo_weeks=0)
    dropped = MONTHS[~keep].strftime("%Y-%m").tolist()
    # Labels of Oct-Dec 2000 reach into January 2001; Jul-Sep 2001 start while test labels
    # (to September 2001) are still running.
    assert dropped == [f"2000-{m}" for m in ("10", "11", "12")] + [
        f"2001-{m:02d}" for m in range(1, 10)
    ]
    # A 5-week embargo reaches one more month each side: 2000-09 (Sep 1 + 3m + 35d = Jan 5)
    # and 2001-10 (Sep 1 + 35 days = Oct 6).
    keep5 = cv.purge_mask(MONTHS, test, horizon_months=3, embargo_weeks=5)
    assert MONTHS[~keep5][0] == pd.Timestamp("2000-09-01")
    assert MONTHS[~keep5][-1] == pd.Timestamp("2001-10-01")


WEEKS = pd.date_range("1970-01-02", "1999-12-31", freq="W-FRI")


def _no_leak(split: cv.Split, h: int, embargo_weeks: int) -> None:
    """No training row's label window, widened by the embargo, touches a test run's rows or
    their label windows."""
    dates = WEEKS
    assert not set(split.train) & set(split.test)
    test = np.zeros(len(dates), dtype=bool)
    test[split.test] = True
    emb = pd.Timedelta(weeks=embargo_weeks)
    train_dates = dates[split.train]
    train_end = add_months(train_dates, h)
    cuts = np.flatnonzero(np.diff(test.astype(int))) + 1
    for run in np.split(np.arange(len(dates)), cuts):
        if not test[run[0]]:
            continue
        ts, te = dates[run[0]], dates[run[-1]]
        te_label = add_months(pd.DatetimeIndex([te]), h)[0]
        before = train_dates < ts
        assert (train_end[before] + emb < ts).all()
        after = train_dates > te
        assert (train_dates[after] > te_label + emb).all()


def test_purged_walk_forward_refits_each_january() -> None:
    splits = cv.purged_walk_forward(WEEKS, first_test_year=1975, horizon_months=12)
    assert [s.name for s in splits] == [str(y) for y in range(1975, 2000)]
    for s in splits:
        year = int(s.name)
        assert (WEEKS[s.test].year == year).all()
        assert len(s.test) == int((WEEKS.year == year).sum())
        _no_leak(s, 12, 4)
        # Maximal: the first grid date after the last training date is purged for a reason.
        last = WEEKS[s.train[-1]]
        nxt = WEEKS[s.train[-1] + 1]
        start = WEEKS[s.test[0]]  # purging is measured from the first test row
        assert add_months(pd.DatetimeIndex([last]), 12)[0] + pd.Timedelta(weeks=4) < start
        assert add_months(pd.DatetimeIndex([nxt]), 12)[0] + pd.Timedelta(weeks=4) >= start
    # 1980: training labels plus 4 weeks must end before the first test Friday (1980-01-04), so
    # the last training week is 1978-12-01 (its label ends 1979-12-01, +28 days = 1979-12-29).
    s1980 = next(s for s in splits if s.name == "1980")
    assert WEEKS[s1980.train[-1]] == pd.Timestamp("1978-12-01")
    # Expanding: every year trains on more rows than the year before.
    assert all(len(a.train) < len(b.train) for a, b in itertools.pairwise(splits))


def test_cpcv_has_45_splits_each_row_tested_nine_times_and_no_leak() -> None:
    splits = cv.cpcv(WEEKS, horizon_months=12)
    assert len(splits) == 45
    counts = np.zeros(len(WEEKS), dtype=int)
    for s in splits:
        counts[s.test] += 1
        _no_leak(s, 12, 4)
    assert (counts == 9).all()
    # Blocks are contiguous and near-equal.
    one = next(s for s in splits if s.name == "0+1")
    assert one.test.tolist() == list(range(len(one.test)))
    assert abs(len(one.test) - 2 * len(WEEKS) / 10) <= 2


@settings(max_examples=30, deadline=None)
@given(
    n_blocks=st.integers(3, 8),
    k=st.integers(1, 2),
    h=st.sampled_from([1, 3, 6, 12, 24]),
    emb=st.integers(0, 8),
)
def test_cpcv_never_leaks(n_blocks: int, k: int, h: int, emb: int) -> None:
    for s in cv.cpcv(WEEKS, horizon_months=h, n_blocks=n_blocks, test_blocks=k, embargo_weeks=emb):
        _no_leak(s, h, emb)
    assert len(cv.cpcv(WEEKS, h, n_blocks, k, emb)) == math.comb(n_blocks, k)


def test_leave_one_episode_out_windows() -> None:
    weeks = pd.date_range("1995-01-06", "2003-12-26", freq="W-FRI")
    done = Decline(pd.Timestamp("1998-07-17"), pd.Timestamp("1998-10-09"),
                   pd.Timestamp("1998-11-27"), 100.0, 80.0)  # fmt: skip
    ongoing = Decline(pd.Timestamp("2002-03-01"), pd.Timestamp("2002-10-04"), None, 100.0, 60.0)
    out = cv.leave_one_episode_out(weeks, [done, ongoing])
    keep_done = out[0][1]
    dropped = weeks[~keep_done]
    assert dropped[0] == pd.Timestamp("1996-07-19")  # 104 weeks before the peak
    assert dropped[-1] == pd.Timestamp("1998-11-27")  # the recovery
    assert weeks[~out[1][1]][-1] == weeks[-1]  # not recovered: dropped to the end
    assert out[1][0] is ongoing


@pytest.mark.parametrize(
    "call",
    [
        lambda: cv.cpcv(WEEKS[::-1], 12),
        lambda: cv.cpcv(WEEKS, 12, n_blocks=3, test_blocks=3),
        lambda: cv.cpcv(WEEKS[:5], 12),
        lambda: cv.cpcv(WEEKS, 0),
        lambda: cv.purged_walk_forward(WEEKS, 1980, 12, embargo_weeks=-1),
        lambda: cv.purge_mask(WEEKS, np.zeros(3, dtype=bool), 12, 4),
        lambda: bs.stationary_indices(10, 0.5, np.random.default_rng(0)),
        lambda: bs.segments(np.array([], dtype=bool)),
    ],
)
def test_bad_input_fails_loudly(call: Callable[[], object]) -> None:
    with pytest.raises(DataError):
        call()
