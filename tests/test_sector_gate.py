"""The phase-3b gate (CLAUDE.md §13 phase 3b step 6): baselines, scoring and the pass rule."""

import math
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import sector_gate as sg
from second_derivative.scores.composite import Member, build

DAYS = pd.bdate_range("1950-01-02", "1999-12-31")
WEEKS = pd.DatetimeIndex(bl.grid()).as_unit("s")


def test_lagged_reads_the_last_day_strictly_before_each_week() -> None:
    daily = pd.Series([1.0, 2.0, 3.0], index=pd.DatetimeIndex(["1960-01-04", "1960-01-05",
                                                                  "1960-01-08"]))  # fmt: skip
    weeks = pd.DatetimeIndex(["1960-01-04", "1960-01-08", "1960-01-15"])
    # The Friday 1960-01-08 close is not known on that Friday (1-day proxy lag): 2.0, not 3.0.
    assert sg.lagged(daily, weeks).tolist()[1:] == [2.0, 3.0]
    assert math.isnan(sg.lagged(daily, weeks).iloc[0])


def test_200_day_distance_is_zero_or_below_once_the_index_falls_under_its_average() -> None:
    level = pd.Series(np.r_[np.full(300, 100.0), np.full(50, 90.0)], index=DAYS[:350])
    weeks = pd.DatetimeIndex([DAYS[250], DAYS[320]])
    d = sg.ma200_distance(level, weeks)
    assert d.iloc[0] == pytest.approx(0.0)  # flat: on the average, the rule's flag is on
    assert d.iloc[1] < 0
    short = sg.ma200_distance(level.iloc[:150], pd.DatetimeIndex([DAYS[149]]))
    assert short.isna().all()  # fewer than 200 days: no average


def _market(seed: int, n: int = 2000) -> pd.Series:
    r = np.random.default_rng(seed).normal(0.0, 0.01, n)
    return pd.Series(np.cumprod(1.0 + r), index=DAYS[:n])


def test_beta_recovers_a_known_slope_and_needs_104_weeks() -> None:
    m = _market(1)
    s = (1.0 + 1.5 * m.pct_change().fillna(0.0)).cumprod()  # daily returns 1.5x the market's
    weeks = pd.DatetimeIndex(WEEKS[(DAYS[0] < WEEKS) & (DAYS[1999] > WEEKS)])
    b = sg.rolling_beta(s, m, weeks)
    # Weekly compounding bends an exact daily 1.5 only slightly.
    assert b.dropna().between(1.45, 1.55).all()
    assert b.iloc[:104].isna().all()
    assert b.iloc[105:].notna().all()


@settings(max_examples=15, deadline=None)
@given(cut=st.integers(150, 380), seed=st.integers(0, 1000))
def test_beta_and_200_day_rule_do_not_look_ahead(cut: int, seed: int) -> None:
    m = _market(seed)
    s = (1.0 + 0.8 * m.pct_change().fillna(0.0)
         + np.random.default_rng(seed + 1).normal(0, 0.005, len(m))).cumprod()  # fmt: skip
    weeks = pd.DatetimeIndex(WEEKS[(DAYS[0] < WEEKS) & (DAYS[1999] > WEEKS)])
    t = weeks[cut]
    full_b, full_d = sg.rolling_beta(s, m, weeks), sg.ma200_distance(s, weeks)
    # Data from the week's own date on is removed: nothing up to and including t may change.
    s2, m2 = s[s.index < t], m[m.index < t]
    w2 = weeks[: cut + 1]
    pd.testing.assert_series_equal(sg.rolling_beta(s2, m2, w2), full_b.iloc[: cut + 1])
    pd.testing.assert_series_equal(sg.ma200_distance(s2, w2), full_d.iloc[: cut + 1])


def test_market_categories_drop_only_the_named_members() -> None:
    rng = np.random.default_rng(3)
    members = (Member("a", "credit", 1), Member("b", "credit", -1), Member("c", "breadth", 1))
    weights = {"credit": 25.0, "breadth": 15.0}
    pct = pd.DataFrame(rng.uniform(0, 100, (20, 3)), columns=["a", "b", "c"])
    full = sg.market_categories(pct, members, weights)
    assert set(full.columns) == {"market:breadth", "market:credit"}
    pd.testing.assert_series_equal(
        full["market:credit"], build(pct, members, weights).categories["credit"],
        check_names=False,
    )  # fmt: skip
    clean = sg.market_categories(pct, members, weights, drop=["b"])
    pd.testing.assert_series_equal(clean["market:breadth"], full["market:breadth"])
    np.testing.assert_allclose(clean["market:credit"], pct["a"])


# --- the study and the pass rule -------------------------------------------------------------


def _world(seed: int, informative: bool) -> tuple[pd.Series, pd.DataFrame]:
    """A persistent risk state drives the label; the score sees it if `informative`."""
    rng = np.random.default_rng(seed)
    n = len(WEEKS)
    state = np.zeros(n)
    for i in range(1, n):
        state[i] = 0.98 * state[i - 1] + rng.normal(0, 0.2)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(2.5 * state - 1.0)))).astype("float64")
    y[-52:] = np.nan  # the last label windows are open
    seen = state if informative else rng.normal(size=n)
    pct = pd.Series(seen).rank(pct=True).to_numpy() * 100
    feats = pd.DataFrame(
        {
            sg.SCORE: pct,
            sg.NO_LA: pct,
            sg.MA200: rng.normal(0.02, 0.05, n),
            sg.BETA: rng.uniform(0.2, 1.2, n),
        },
        index=WEEKS,
    )
    return pd.Series(y, index=WEEKS), feats


def test_an_informative_score_passes_and_a_noise_score_does_not() -> None:
    y, f = _world(11, informative=True)
    _, res = sg.study("x", y, f, np.random.default_rng(0), boot_reps=20)
    training = next(r for r in res if r.sample == next(iter(bl.SAMPLES)))
    assert training.log_loss[sg.SCORE] < training.log_loss[sg.BASE]
    assert training.passes()
    y, f = _world(11, informative=False)
    _, res = sg.study("x", y, f, np.random.default_rng(0), boot_reps=20)
    assert not next(r for r in res if r.sample == next(iter(bl.SAMPLES))).passes()


def test_weeks_with_a_missing_forecast_are_not_scored_but_counted() -> None:
    y, f = _world(5, informative=True)
    gone = (pd.Timestamp("1980-01-01") <= WEEKS) & (pd.Timestamp("1981-01-01") > WEEKS)
    f.loc[gone, sg.BETA] = np.nan
    _, res = sg.study("x", y, f, np.random.default_rng(0), boot_reps=20)
    by = {r.sample: r for r in res}
    training = by["training 1970-1999"]
    scored = (pd.Timestamp("1970-01-01") <= WEEKS) & y.notna().to_numpy()
    assert training.dropped == int(gone.sum())
    assert training.weeks == int(scored.sum()) - int(gone.sum())
    assert by["replication 1990-1999"].dropped == 0


def _result(p: dict[str, float]) -> sg.SectorResult:
    return sg.SectorResult("x", "training 1970-1999", 100, 0, 3, 0.3, {}, {}, p, p)


def test_pass_rule_needs_every_baseline_and_treats_identical_as_the_base_rate() -> None:
    nan = float("nan")
    assert _result({sg.BASE: 0.05, sg.MA200: 0.09, sg.BETA: 0.01}).passes()
    assert not _result({sg.BASE: 0.05, sg.MA200: 0.10, sg.BETA: 0.01}).passes()  # strict <
    assert not _result({sg.BASE: 0.05, sg.MA200: 0.01, sg.BETA: 0.30}).passes()
    assert _result({sg.BASE: 0.05, sg.MA200: 0.01, sg.BETA: 0.30}).passes((sg.BASE, sg.MA200))
    # 200-day fit fell back to the base rate every year: beating the base rate is enough.
    assert _result({sg.BASE: 0.05, sg.MA200: nan, sg.BETA: 0.01}).passes()
    # The base rate itself can never be "identical" and skipped.
    assert not _result({sg.BASE: nan, sg.MA200: 0.01, sg.BETA: 0.01}).passes()


@pytest.mark.parametrize(("passing", "met"), [(6, False), (7, True)])
def test_gate_needs_more_than_half_of_13_sectors(passing: int, met: bool) -> None:
    good = {sg.BASE: 0.01, sg.MA200: 0.01, sg.BETA: 0.01}
    bad = {sg.BASE: 0.5, sg.MA200: 0.5, sg.BETA: 0.5}
    ll = {k: 0.5 for k in (sg.SCORE, sg.NO_LA, sg.BASE, sg.MA200, sg.BETA)}
    rows = [
        sg.SectorResult(
            f"s{i}",
            s,
            100,
            0,
            3,
            0.3,
            ll,
            ll,
            good if i < passing else bad,
            good if i < passing else bad,
        )
        for i in range(13)
        for s in bl.SAMPLES
    ]
    text = sg.build_report(rows, {f"s{i}": f"S{i}" for i in range(13)}, ["ebp"],
                           datetime(2026, 12, 8), "-", "abc", "def")  # fmt: skip
    assert f"**Gate (§13): {'met' if met else 'not met'}.**" in text
    assert f"**{passing} of 13**" in text


def test_a_score_that_starts_late_drops_its_unfitted_weeks_and_no_other_fit_changes() -> None:
    # Healthcare's score is first published in 1974: no fit is possible for 1974 (no closed
    # label since it started), so those weeks are not scored; the baselines keep fitting on
    # every week they have, so their probabilities do not change.
    y, f = _world(7, informative=True)
    full_p, _ = sg.study("x", y, f, np.random.default_rng(0), boot_reps=20)
    late = f.copy()
    early = late.index < pd.Timestamp("1974-06-01")
    late.loc[early, [sg.SCORE, sg.NO_LA]] = np.nan
    p, res = sg.study("x", y, late, np.random.default_rng(0), boot_reps=20)
    for b in sg.BASELINE_IDS:
        pd.testing.assert_series_equal(p[b], full_p[b])
    unfitted = (p.index >= pd.Timestamp("1970-01-01")) & p[sg.SCORE].isna() & y.notna()
    assert unfitted.sum() > 52  # 1970 to mid-1974 at least, plus the first fitted year's wait
    training = next(r for r in res if r.sample == "training 1970-1999")
    assert training.dropped == int(unfitted.sum())


def test_walk_forward_matches_the_phase_1_loop_when_every_fit_works() -> None:
    y, f = _world(9, informative=True)
    x = f[sg.SCORE].to_numpy()
    y_ = y.to_numpy()
    prob, failed = sg.walk_forward(x, y_, WEEKS)
    np.testing.assert_array_equal(prob, bl.walk_forward(x, y_, WEEKS).prob)
    assert failed == []


def test_a_year_whose_fit_separates_gets_no_probability_and_later_years_still_fit() -> None:
    # Data from 1964: until 1970 every flagged week is followed by a fall (separation, as gold
    # miners' 200-day rule in its first years); later the flag also meets calm weeks.
    rng = np.random.default_rng(4)
    w = WEEKS[pd.Timestamp("1964-01-01") <= WEEKS]
    flag = (rng.uniform(size=len(w)) < 0.3).astype("float64")
    y = np.where(flag == 1, 1.0, (rng.uniform(size=len(w)) < 0.2).astype("float64"))
    late = w >= pd.Timestamp("1970-01-01")
    y[late & (flag == 1)] = rng.uniform(size=int((late & (flag == 1)).sum())) < 0.6
    y[-52:] = np.nan
    prob, failed = sg.walk_forward(flag, y, pd.DatetimeIndex(w))
    assert 1970 in failed
    assert np.isnan(prob[w.year == 1970]).all()
    assert failed[-1] < 1999
    assert np.isfinite(prob[w.year == 1990]).all()
