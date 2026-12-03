"""Weekly features for the training scorecards: computing once must equal the live path."""

from datetime import UTC, date, datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import features as ft
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect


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
