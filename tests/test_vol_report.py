"""The walk-forward report (3d step 4) on a synthetic walk-forward, and loading inputs."""

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.conventions.calendar import trading_days, weekly_grid
from second_derivative.errors import DataError
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.volatility import evaluate as ev
from second_derivative.volatility import forecast as fc
from second_derivative.volatility import report as vr
from test_vol_forecast import CFG, _row, _synthetic

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def full_run() -> fc.WalkForward:
    inputs, sessions = _synthetic(seed=21)
    return fc.walk_forward(inputs, CFG, sessions, first_year=1990, last_year=2000)


def test_report_states_the_selection_and_the_frozen_fit(full_run: fc.WalkForward) -> None:
    selections = {d: fc.select(full_run.forecasts[d], d) for d in CFG.windows_calendar_days}
    text = vr.build_report(full_run, selections, CFG, 123, NOW, "2026-12-17 23:52", "abc1234")
    for days, sel in selections.items():
        assert f"| {days} days | `{sel.published}` |" in text
        assert f"## {days}-day window" in text
    assert "| `vol_implied` | " in text
    assert "+0.0% |" in text
    assert "## Frozen fit (made 2000-01-01" in text
    assert "VXO before (flagged proxy): 123 rows" in text
    assert "market score cache of `abc1234`" in text
    for rung in (*fc.LADDER, *fc.BRANCHES):
        assert f"`{rung}`" in text


def test_loss_table_counts_non_overlapping_windows(full_run: fc.WalkForward) -> None:
    frame = full_run.forecasts[30]
    table = vr.loss_table(frame, ["vol_ewma", "vol_garch"], 30)
    rows = frame[["vol_ewma:mean", "vol_garch:mean", "target"]].dropna()
    assert table.attrs["n_daily"] == len(rows)
    assert table.attrs["n_windows"] == len(ev.non_overlapping(pd.DatetimeIndex(rows.index), 30))
    expected = ev.qlike(rows["target"].to_numpy(), rows["vol_ewma:mean"].to_numpy()).mean()
    assert table.loc["vol_ewma", "qlike_daily"] == pytest.approx(expected)


def test_load_inputs_from_a_store() -> None:
    con = connect(":memory:")
    days = trading_days(date(1995, 1, 3), date(1995, 2, 28))
    closes = [
        _row(fc.CLOSE_SERIES, str(d), f"{d} 18:00", 100.0 * (1.001**i)) for i, d in enumerate(days)
    ]
    vix = [_row(fc.VIX_SERIES, str(d), f"{d} 19:00", 15.0) for d in days]
    events = [
        _row("events:cpi", "1995-02-15", "1995-01-01 00:00", 1.0),
        _row("events:fomc", "1996-01-31", "1996-01-01 00:00", 1.0),  # not known in 1995
    ]
    write_observations(con, pd.DataFrame(closes + vix + events), NOW)
    weekly = pd.DataFrame(
        {c: 0.0 for c in fc.WEEKLY_COLUMNS},
        index=pd.DatetimeIndex(weekly_grid(date(1995, 1, 1), date(1995, 2, 28))),
    )
    dates = pd.DatetimeIndex([pd.Timestamp("1995-02-10")]).as_unit("s")
    inputs = fc.load_inputs(con, date(1995, 2, 28), weekly, dates)
    assert len(inputs.returns) == len(days) - 1
    assert inputs.returns.iloc[0] == pytest.approx(np.log(1.001))
    assert inputs.implied["implied_pct"].tolist() == [15.0]
    assert list(inputs.events["day"]) == [pd.Timestamp("1995-02-15")]
    with pytest.raises(DataError, match="nothing known"):
        fc.load_inputs(con, date(1994, 12, 30), weekly, dates)


@pytest.mark.parametrize(
    ("x", "y", "lag", "message"),
    [
        (np.ones((5, 1)), np.ones(4), 0, "same number of rows"),
        (np.array([1.0, np.nan, 2.0, 3.0]), np.ones(4), 0, "NaN"),
        (np.arange(4.0), np.ones(4), -1, "lag"),
        (np.arange(2.0), np.ones(2), 0, "too few rows"),
        (np.ones(6), np.arange(6.0), 0, "collinear"),
    ],
)
def test_hac_ols_refuses_bad_input(x: np.ndarray, y: np.ndarray, lag: int, message: str) -> None:
    with pytest.raises(DataError, match=message):
        ev.hac_ols(x, y, lag)


def test_mcs_refuses_nan() -> None:
    losses = pd.DataFrame({"a": [1.0, np.nan], "b": [1.0, 2.0]})
    with pytest.raises(DataError, match="NaN"):
        ev.model_confidence_set(losses, size=0.1, block_size=1, reps=10, seed=1)
