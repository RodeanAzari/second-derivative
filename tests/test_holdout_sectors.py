"""Sector holdout component (spec/decisions.md 2026-12-21, part 7a): the phase-3b gate study on
a window, the label cut, the look-ahead-free rebuild and the report's pass count."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import holdout_run as hr
from second_derivative.backtest import sector_gate as sg
from second_derivative.backtest import sector_scorecards as sec
from second_derivative.backtest.window import DRY_RUN, TRAINING, Window
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.registry import SECTOR, load_indicators
from second_derivative.indicators.schema import SectorScore
from second_derivative.scores.config import load_categories
from second_derivative.sectors import scores as ss
from second_derivative.sectors.registry import load_sectors

# A holdout-shaped window on synthetic weeks: frozen fit before 1990, 1990-1999 scored.
LATE = Window(
    name="test", fit_start=date(1950, 1, 1), first_test_year=1990, grid_end=date(1999, 12, 31),
    label_as_of=date(1999, 12, 31), samples={"test 1990-1999": ("1990-01-01", "1999-12-31")},
    frozen_fit=True,
)  # fmt: skip
WEEKS = pd.DatetimeIndex(bl.grid()).as_unit("s")


def _world(seed: int, informative: bool) -> tuple[pd.Series, pd.DataFrame]:
    """A persistent risk state drives the label; the score sees it if `informative`."""
    rng = np.random.default_rng(seed)
    n = len(WEEKS)
    state = np.zeros(n)
    for i in range(1, n):
        state[i] = 0.98 * state[i - 1] + rng.normal(0, 0.2)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(2.5 * state - 1.0)))).astype("float64")
    y[-52:] = np.nan
    seen = state if informative else rng.normal(size=n)
    pct = pd.Series(seen).rank(pct=True).to_numpy() * 100
    feats = pd.DataFrame(
        {sg.SCORE: pct, sg.NO_LA: pct, sg.MA200: rng.normal(0.02, 0.05, n),
         sg.BETA: rng.uniform(0.2, 1.2, n)},
        index=WEEKS,
    )  # fmt: skip
    return pd.Series(y, index=WEEKS), feats


def test_a_frozen_window_scores_only_its_sample_and_never_learns_from_scored_labels() -> None:
    y, f = _world(11, informative=True)
    p, res = sg.study("x", y, f, np.random.default_rng(0), 20, LATE)
    assert [r.sample for r in res] == ["test 1990-1999"]
    assert p.loc[:"1989-12-31"].isna().all().all()  # nothing before the first scored year
    # Flipping every label from 1989-01-01 (the purge reaches back 12 months + 4 weeks from
    # 1990) leaves every probability unchanged: one fit, made before the scored weeks.
    flipped = y.copy()
    late = flipped.index >= pd.Timestamp("1989-01-01")
    flipped[late] = 1.0 - flipped[late]
    p2, _ = sg.study("x", flipped, f, np.random.default_rng(0), 20, LATE)
    pd.testing.assert_frame_equal(p, p2)
    # A label the fit does see moves it.
    early = y.copy()
    early.loc["1960-01-01":"1965-12-31"] = 1.0 - early.loc["1960-01-01":"1965-12-31"]
    p3, _ = sg.study("x", early, f, np.random.default_rng(0), 20, LATE)
    assert not np.allclose(p[sg.SCORE].dropna(), p3[sg.SCORE].dropna())


def test_a_frozen_window_uses_one_fit_for_every_scored_year() -> None:
    y, f = _world(3, informative=True)
    x = f[sg.SCORE].to_numpy()
    prob, failed = sg.walk_forward(x, y.to_numpy(), WEEKS, LATE)
    assert failed == []
    on = ~np.isnan(prob)
    # One logit of x: the probability is a monotone function of x over every scored week.
    order = np.argsort(x[on])
    assert np.all(np.diff(prob[on][order]) >= -1e-12)
    # A refitted walk-forward on the same weeks is not one function of x.
    walk = Window(**{**LATE.__dict__, "frozen_fit": False})
    prob2, _ = sg.walk_forward(x, y.to_numpy(), WEEKS, walk)
    assert np.any(np.diff(prob2[on][order]) < -1e-6)


def test_a_failed_frozen_fit_is_reported_as_the_first_scored_year() -> None:
    _, f = _world(3, informative=True)
    y = np.zeros(len(WEEKS))  # one class in the fit's weeks
    y[pd.Timestamp("1990-01-01") <= WEEKS] = 1.0
    prob, failed = sg.walk_forward(f[sg.SCORE].to_numpy(), y, WEEKS, LATE)
    assert failed == [1990]
    assert np.isnan(prob).all()
    labels = pd.Series(y, index=WEEKS)
    labels[-52:] = np.nan
    with pytest.raises(DataError, match=r"no scored week in test 1990-1999 .*has no fit in 1990"):
        sg.study("x", labels, f, np.random.default_rng(0), 20, LATE)


def test_the_default_window_is_the_training_study() -> None:
    y, f = _world(5, informative=True)
    a = sg.study("x", y, f, np.random.default_rng(0), 20)
    b = sg.study("x", y, f, np.random.default_rng(0), 20, TRAINING)
    pd.testing.assert_frame_equal(a[0], b[0])
    assert a[1] == b[1]
    assert [r.sample for r in a[1]] == list(TRAINING.samples)


def test_sector_labels_are_cut_at_the_given_date() -> None:
    days = pd.bdate_range("1990-01-01", "2005-12-30")
    t = np.arange(len(days))
    # Flat, then a 40% fall in 2001-2002: visible only when the cut reaches past it.
    level = pd.Series(np.interp(t, [0, 2900, 3200, len(t) - 1], [1, 1.2, 0.7, 0.9]),
                      index=days)  # fmt: skip
    market = pd.Series(np.linspace(1, 2, len(days)), index=days)
    dates = pd.DatetimeIndex(weekly_grid(date(1990, 1, 1), date(2005, 12, 30)))
    cut = pd.Series(sec.sector_inputs(level, market, 0.2, dates).labels[
        "sector_correction_risk"], index=dates)  # fmt: skip
    late = pd.Series(sec.sector_inputs(level, market, 0.2, dates, date(2005, 12, 30)).labels[
        "sector_correction_risk"], index=dates)  # fmt: skip
    assert cut.loc["1999-01-01":].isna().all()  # training: nothing after 1999 is known
    assert late.loc["2000-06-01":"2000-12-31"].eq(1.0).any()
    assert late.loc["2005-01-01":].isna().all()  # the last 12 months stay open
    pd.testing.assert_series_equal(cut.loc[:"1998-06-30"], late.loc[:"1998-06-30"])


def test_without_lookahead_drops_flagged_members_and_swaps_market_categories() -> None:
    specs = load_indicators(scopes=SECTOR)
    cfg = ss.load_config(specs)
    score: SectorScore = "sector_correction_risk"
    sector = next(c for c in sec.testable(load_sectors())
                  if any(c.id in specs[i].sector_feeds for i in cfg.members[score]))  # fmt: skip
    own = [i for i in cfg.members[score] if sector.id in specs[i].sector_feeds]
    priors = load_categories().weights("correction_risk")
    cats = ["breadth", "credit", "monetary", "sentiment", "theme", "valuation"]
    d = ss.design(sector, score, cfg, specs, cats, priors, own)
    rng = np.random.default_rng(1)
    idx = pd.date_range("1960-01-01", periods=600, freq="W-FRI")
    x = pd.DataFrame(rng.uniform(0, 100, (600, len(d.members))), index=idx,
                     columns=[m.id for m in d.members])  # fmt: skip
    run = ss.run(d, x, cfg.min_rank_weeks, sector.id, score)
    flagged = own[0]
    marked = {**specs, flagged: specs[flagged].model_copy(update={"lookahead_risk": True})}
    clean_market = pd.DataFrame({f"market:{c}": 50.0 for c in cats}, index=idx)
    clean, drop = sg.without_lookahead(sector, score, cfg, marked, cats, priors, run,
                                       clean_market)  # fmt: skip
    assert drop == [flagged]
    assert flagged not in clean.pct.columns
    market_cols = [c for c in clean.pct.columns if c.startswith("market:")]
    assert market_cols
    assert (clean.pct[market_cols] == 50.0).all().all()
    others = [c for c in clean.pct.columns if not c.startswith("market:")]
    pd.testing.assert_frame_equal(clean.pct[others], run.pct[others])
    # Nothing flagged: the same members, only the market categories change.
    same, none = sg.without_lookahead(sector, score, cfg, specs, cats, priors, run, clean_market)
    assert none == []
    assert list(same.pct.columns) == list(run.pct.columns)


def _result(sector: str, passes: bool) -> sg.SectorResult:
    p = 0.01 if passes else 0.5
    ps = {sg.BASE: p, sg.MA200: p, sg.BETA: p}
    ll = {k: 0.5 for k in (sg.SCORE, sg.NO_LA, sg.BASE, sg.MA200, sg.BETA)}
    return sg.SectorResult(sector, "dry run 1975-1999", 1000, 0, 3, 0.3, ll,
                           dict.fromkeys(ll, 0.6), ps, ps)  # fmt: skip


def test_report_counts_an_unscored_sector_as_not_passing() -> None:
    names = {f"s{i}": f"Sector {i}" for i in range(13)}
    # 7 pass of 13 tested: met. The same 7 with one more sector unscored is still 7 of 13.
    res = [_result(f"s{i}", i < 7) for i in range(12)]
    met = hr.Sectors(DRY_RUN, res, names, {"s12": "s12: no scored week"}, [])
    text = hr.sectors_report(met, datetime(2026, 12, 21), "-", "cmd")
    assert "**Gate: met.**" in text
    assert "**7 of 13**" in text
    assert "- Sector 12: s12: no scored week" in text
    res6 = [_result(f"s{i}", i < 6) for i in range(12)]
    short = hr.Sectors(DRY_RUN, res6, names, {"s12": "s12: no scored week"}, ["`x`"])
    text = hr.sectors_report(short, datetime(2026, 12, 21), "-", "cmd")
    assert "**Gate: not met.**" in text
    assert "**6 of 13**" in text


def test_a_forecast_with_no_week_before_the_scored_ones_is_reported_as_unfitted() -> None:
    y, f = _world(3, informative=True)
    x = f[sg.SCORE].to_numpy().copy()
    x[pd.Timestamp("1990-01-01") > WEEKS] = np.nan  # the forecast starts with the scored weeks
    prob, failed = sg.walk_forward(x, y.to_numpy(), WEEKS, LATE)
    assert failed == [1990]
    assert np.isnan(prob).all()
