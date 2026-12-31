"""Weekly features for the training scorecards: computing once must equal the live path."""

from datetime import UTC, date, datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import features as ft
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.compute import history_as_of
from second_derivative.indicators.registry import load_indicators
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.store.asof import asof, write_observations
from second_derivative.store.schema import connect
from second_derivative.validation.metrics import auc


def _rows(
    series_id: str, periods: pd.DatetimeIndex, values: np.ndarray, lag_days: int
) -> pd.DataFrame:
    avail = [
        datetime(p.year, p.month, p.day, 21, 0, tzinfo=UTC) + timedelta(days=lag_days)
        for p in periods
    ]
    return pd.DataFrame(
        {"series_id": series_id, "period_date": periods.date, "available_at": avail,
         "value": values, "vintage": None, "source": "test"}
    )  # fmt: skip


def _spec(**update: object) -> IndicatorSpec:
    base = {
        "id": "test_ind", "name": "test", "category": "monetary",
        "source": {"provider": "fred", "series": "AAA", "frequency": "monthly", "vintages": False,
                   "publication_lag_days": 20, "history_start": None,
                   "minus": {"provider": "fred", "series": "BBB"}},
        "transform": {"type": "change", "window": {"days": 365}},
        "scope": "market", "feeds": {"correction_risk": 1}, "phase_tags": ["top"],
        "min_history_months": 24, "max_staleness_days": 70, "lookahead_risk": False,
        "evidence": "x", "citation": "x", "status": "mvp", "tier": "A", "family": "x",
        "hypothesis": "x",
        "primary_target": {"score": "correction_risk", "horizon_months": 12, "statistic": "auc"},
        "timing": "leading",
    }  # fmt: skip
    base.update(update)
    return IndicatorSpec.model_validate(base)


def _store(lag_b: int) -> duckdb.DuckDBPyConnection:
    con = connect(":memory:")
    rng = np.random.default_rng(0)
    months = pd.date_range("1990-01-01", "1999-06-01", freq="MS")
    a = np.cumsum(rng.normal(size=len(months)))
    b = np.cumsum(rng.normal(size=len(months)))
    rows = [_rows("fred:AAA", months, a, 20), _rows("fred:BBB", months, b, lag_b)]
    # AAA stops in 1997 for six months (stale), then resumes.
    keep = ~((months >= pd.Timestamp("1997-01-01")) & (months < pd.Timestamp("1997-07-01")))
    rows[0] = rows[0][keep]
    write_observations(con, pd.concat(rows, ignore_index=True), datetime(2026, 1, 1, tzinfo=UTC))
    return con


@pytest.fixture
def store() -> duckdb.DuckDBPyConnection:
    return _store(20)  # both inputs published 20 days after the period


def _grid() -> list[date]:
    return weekly_grid(date(1990, 1, 1), date(1999, 12, 31))


def test_once_equals_live_on_every_week(store: duckdb.DuckDBPyConnection) -> None:
    spec = _spec()
    grid = _grid()
    assert ft.computable_once(store, spec, grid[-1])
    once_v, once_p = ft._once_path(store, spec, grid)
    live_v, live_p = ft._live_path(store, spec, grid)
    np.testing.assert_allclose(once_v, live_v, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(once_p, live_p, rtol=1e-12, equal_nan=True)
    # Something is stale in 1997 and the percentile waits for 24 months of history.
    idx = pd.DatetimeIndex(grid)
    assert np.isnan(
        once_v[(idx >= pd.Timestamp("1997-05-01")) & (idx < pd.Timestamp("1997-07-01"))]
    ).all()
    assert np.isnan(once_p[idx < pd.Timestamp("1992-01-01")]).all()
    assert (~np.isnan(once_p[idx > pd.Timestamp("1993-01-01")])).sum() > 300
    feat = ft.weekly_feature(store, spec, grid)
    assert feat.path == "once"


def test_a_revision_forces_the_live_path(store: duckdb.DuckDBPyConnection) -> None:
    revised = _rows("fred:AAA", pd.DatetimeIndex(["1995-03-01"]), np.array([99.0]), 400)
    write_observations(store, revised, datetime(2026, 1, 2, tzinfo=UTC))
    spec = _spec()
    grid = _grid()
    assert not ft.computable_once(store, spec, grid[-1])
    assert ft.weekly_feature(store, spec, grid).path == "live"


def _industries(revised_on: date | None) -> duckdb.DuckDBPyConnection:
    """Twelve industries' daily returns, out 75 days late; from `revised_on` a new release holds
    other values for half of 1999-2001 (as Ken French's of December 2026)."""
    con = connect(":memory:")
    rng = np.random.default_rng(3)
    days = pd.bdate_range("1998-01-01", "2002-06-28")
    name = "french:49_Industry_Portfolios_daily:I"
    rows = [_rows(f"{name}{j:02d}", days, rng.normal(0, 1, len(days)), 75) for j in range(12)]
    if revised_on is not None:
        again = days[(days.year >= 1999) & (days.year <= 2001)][::2]
        at = pd.Timestamp(revised_on, tz=UTC) + pd.Timedelta(hours=15)
        rows += [r.assign(available_at=at, value=rng.normal(0, 3, len(again)))
                 for r in (_rows(rows[j]["series_id"].iloc[0], again, np.zeros(len(again)), 75)
                           for j in range(12))]  # fmt: skip
    stored = datetime(2026, 1, 1, tzinfo=UTC)
    write_observations(con, pd.concat(rows, ignore_index=True), stored)
    return con


def test_a_panel_revised_after_2000_is_read_as_known_each_week() -> None:
    """Regression (2026-12-24): the French release of 12 December 2026 revised past returns, and
    every industry indicator was then refused on any window reaching that date."""
    spec = load_indicators()["return_dispersion"].model_copy(update={"min_history_months": 12})
    grid = weekly_grid(date(2002, 3, 1), date(2002, 6, 30))
    grid += weekly_grid(date(2002, 12, 1), date(2002, 12, 31))  # the last days go stale
    revised = date(2002, 5, 17)  # a Friday, so that week's own grid date already sees it
    con = _industries(revised)
    f = ft.weekly_feature(con, spec, grid)
    before = np.array([d < revised for d in grid])
    assert f.path == "once"
    # The definition: the whole history recomputed on each date from what was public.
    for i, d in enumerate(grid):
        frame = asof(con, "french:49_Industry_Portfolios_daily:I00", d)
        newest = ft._utc([frame["first_available_at"].iloc[-1]])[0].date()
        want = (np.nan, np.nan)
        if (d - newest).days <= spec.max_staleness_days:
            h = history_as_of(con, spec, d)
            want = (h.iloc[-1], ft._pct_of_last(h))
        np.testing.assert_allclose((f.value.iloc[i], f.pct.iloc[i]), want, rtol=1e-9)
    assert np.isnan(f.value.iloc[-1])  # stale at the end, also on the live weeks
    assert (f.value.notna().to_numpy() & ~before).sum() > 5
    # The new release changes no week before it, and some after.
    old = ft.weekly_feature(_industries(None), spec, grid)
    np.testing.assert_array_equal(f.pct[before], old.pct[before])
    assert not np.allclose(f.pct[~before], old.pct[~before], equal_nan=True)


def test_only_a_week_that_can_see_the_revision_is_read_live() -> None:
    con = _industries(date(2002, 5, 17))
    ids = [f"french:49_Industry_Portfolios_daily:I{j:02d}" for j in range(12)]
    grid = [date(2002, 5, 10), date(2002, 5, 16), date(2002, 5, 17), date(2002, 5, 24)]
    assert ft.late_revision_week(con, ids, grid) == 2
    assert ft.late_revision_week(con, ids, grid[:2]) == 2  # none of them
    assert ft.late_revision_week(con, ids, grid[2:]) == 0  # all of them
    assert ft.late_revision_week(_industries(None), ids, grid) == 4


def test_a_panel_revised_before_2000_is_still_refused() -> None:
    # The three such panels stay "not tested" (owner, spec/decisions.md 2026-12-31).
    spec = load_indicators()["return_dispersion"].model_copy(update={"min_history_months": 12})
    con = _industries(date(1999, 12, 17))
    with pytest.raises(DataError, match="revised before 2000"):
        ft.weekly_feature(con, spec, weekly_grid(date(2001, 6, 1), date(2001, 7, 31)))


def test_verification_stops_on_a_difference(
    store: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec()
    real = ft._once_path

    def off_by_a_bit(*args: object) -> tuple[np.ndarray, np.ndarray]:
        v, p = real(*args)  # type: ignore[arg-type]  # same arguments as the real one
        return v + 1e-6, p

    monkeypatch.setattr(ft, "_once_path", off_by_a_bit)
    with pytest.raises(DataError, match="differs from the live path"):
        ft.weekly_feature(store, spec, _grid())


def test_inputs_published_with_different_delays_take_the_live_path() -> None:
    # BBB is out 45 days after the period, AAA 20: on some dates the live path pairs AAA's
    # newest month with an older BBB month, which computing once cannot reproduce.
    con = _store(45)
    spec = _spec()
    grid = _grid()
    assert not ft.computable_once(con, spec, grid[-1])
    once_v, _ = ft._once_path(con, spec, grid)
    live_v, _ = ft._live_path(con, spec, grid)
    assert not np.allclose(once_v, live_v, equal_nan=True)  # why the check exists
    # No input is revised, so replaying the store's rows day by day equals the live path.
    replay_v, replay_p = ft._replay_path(con, spec, grid)
    _, live_p = ft._live_path(con, spec, grid)
    np.testing.assert_allclose(replay_v, live_v, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(replay_p, live_p, rtol=1e-12, equal_nan=True)
    assert ft.weekly_feature(con, spec, grid).path == "replay"


def test_a_spliced_indicator_is_read_from_the_older_series_before_the_main_one_starts() -> None:
    """Regression (2026-12-03): the backtest feature required the main series of a spliced
    indicator (the broad dollar, from 2006) and listed its sector tests as having no data
    before 2000. Before the main series starts the older one stands in, as on the live path,
    and its staleness decides freshness."""
    con = connect(":memory:")
    months = pd.date_range("1990-01-01", "1999-06-01", freq="MS")
    old = np.arange(len(months), dtype="float64") + 100.0
    keep = ~((months >= pd.Timestamp("1997-01-01")) & (months < pd.Timestamp("1997-07-01")))
    new_months = pd.date_range("1998-01-01", "1999-06-01", freq="MS")
    rows = [
        _rows("fred:OLD", months[keep], old[keep], 20),
        _rows("fred:NEW", new_months, np.full(len(new_months), 7.0), 20),
    ]
    write_observations(con, pd.concat(rows, ignore_index=True), datetime(2026, 1, 1, tzinfo=UTC))
    spec = _spec(
        source={"provider": "fred", "series": "NEW", "frequency": "monthly", "vintages": False,
                "publication_lag_days": 20, "history_start": None,
                "splice": {"provider": "fred", "series": "OLD", "method": "level"}},
        transform={"type": "level"},
    )  # fmt: skip
    grid = _grid()
    feat = ft.weekly_feature(con, spec, grid)
    assert feat.path == "live"
    v = feat.value
    # 1995-06-30 reads May 1995 (June's value is published on 1995-06-21 at 21:00 UTC, so
    # June is known too): the older series, as is.
    assert v.loc["1995-06-30"] == old[months.get_loc(pd.Timestamp("1995-06-01"))]
    # The older series' six-month gap makes it stale in mid 1997 (limit 70 days).
    assert v.loc["1997-05-02":"1997-06-27"].isna().all()
    # Once the main series is public it is read (as is, method level).
    assert v.loc["1999-03-26"] == 7.0
    # Before any data, nothing.
    assert v.loc[:"1990-01-19"].isna().all()


def _weekly(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range("1970-01-02", periods=len(values), freq="W-FRI"))


def _feature(values: list[float], resting: float | None) -> ft.WeeklyFeature:
    v = _weekly(values)
    pct = pd.Series(ft._expanding_pct(v.to_numpy()), index=v.index)
    return ft.WeeklyFeature(v, pct, "once", resting)


def test_a_resting_value_never_drifts_and_earns_no_skill() -> None:
    """Off weeks must tie. Their expanding percentile creeps down as "on" weeks accumulate, which
    ranks early off weeks above late ones and would pass for skill."""
    f = _feature([0.0] * 20 + [1.0] * 10 + [0.0] * 30, 0.0)
    off = (f.value == 0.0).to_numpy()
    y = np.r_[np.ones(20), np.zeros(10), np.zeros(30)]  # events fall in the early off weeks
    assert auc(y[off], f.pct.to_numpy()[off]) == 1.0  # the fault
    assert auc(y[off], f.tested.to_numpy()[off]) == 0.5
    assert set(f.tested[off]) == {50.0}
    assert set(f.tested[~off]) == {75.0}  # and "on" is one level above


def test_resting_rank_by_hand_on_both_sides() -> None:
    # Above rest: 3 (first, 50%), 5 (2nd of 2, 75%), 4 (2nd of 3, 50%). Below: -1, then -2 (25%).
    f = _feature([0.0, 3.0, -1.0, 5.0, 0.0, -2.0, 4.0], 0.0)
    assert f.tested.tolist() == [50.0, 75.0, 25.0, 87.5, 50.0, 12.5, 75.0]


def test_resting_rank_uses_no_future_value_and_keeps_missing_weeks() -> None:
    v = _weekly([0.0, 2.0, np.nan, 0.0, 1.0, 9.0, -4.0])
    full = ft.resting_rank(v, 0.0)
    for n in range(1, len(v) + 1):
        pd.testing.assert_series_equal(ft.resting_rank(v.iloc[:n], 0.0), full.iloc[:n])
    assert np.isnan(full.iloc[2])
    pct = pd.Series([np.nan, *[50.0] * 6], index=v.index)  # warm-up weeks stay out of the test
    assert np.isnan(ft.WeeklyFeature(v, pct, "once", 0.0).tested.iloc[0])


def test_a_mostly_constant_indicator_without_a_resting_value_is_refused() -> None:
    with pytest.raises(DataError, match="resting_value"):
        _ = _feature([0.0] * 4 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], None).tested
    f = _feature([0.0] * 3 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], None)  # exactly 30% is allowed
    pd.testing.assert_series_equal(f.tested, f.pct)


def test_only_the_weeks_before_2000_can_refuse_an_undeclared_resting_value() -> None:
    def feature(first: str, values: list[float]) -> ft.WeeklyFeature:
        v = pd.Series(values, index=pd.date_range(first, periods=len(values), freq="W-FRI"))
        return ft.WeeklyFeature(v, v.rank(pct=True) * 100, "once", None)

    moving, stuck = [float(i) for i in range(1, 11)], [0.0] * 30
    late = feature("1999-10-29", moving + stuck)  # its tenth week is 1999-12-31
    assert late.value.index[9] == pd.Timestamp("1999-12-31")
    pd.testing.assert_series_equal(late.tested, late.pct)
    for refused in (feature("1999-06-04", stuck + moving), feature("2001-01-05", moving + stuck)):
        with pytest.raises(DataError, match="resting_value"):
            _ = refused.tested


def test_a_series_too_short_for_a_training_test_is_checked_on_all_its_weeks() -> None:
    """Regression: a series first published in late 1999 has one value in its few weeks before
    2000, which refused it at the holdout whatever it did later."""

    def feature(values: list[float]) -> ft.WeeklyFeature:
        v = pd.Series(values, index=pd.date_range("1999-12-17", periods=len(values), freq="W-FRI"))
        return ft.WeeklyFeature(
            v, (v.rank(pct=True) * 100).where(v.index >= pd.Timestamp("2001-01-01")), "once"
        )

    new = feature([5.0] * 3 + [float(i) for i in range(100)])
    pd.testing.assert_series_equal(new.tested, new.pct)
    with pytest.raises(DataError, match="resting_value"):
        _ = feature([5.0] * 3 + [0.0] * 60 + [float(i) for i in range(40)]).tested


def test_every_on_off_indicator_declares_its_resting_value() -> None:
    for spec in load_indicators().values():
        if any(t.unit == "flag" for t in spec.thresholds):
            assert spec.resting_value == 0.0, spec.id
