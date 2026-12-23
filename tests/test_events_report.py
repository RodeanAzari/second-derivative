"""The events report on a small synthetic history: labels on the weekly grid and episode tables."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.analog.events import declines_from_highs
from second_derivative.backtest.events_report import (
    ReportInputs,
    build_events_report,
    grading_window,
    weekly_labels,
)
from second_derivative.conventions.calendar import NEW_YORK, trading_days


def sessions(start: str, end: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(trading_days(date.fromisoformat(start), date.fromisoformat(end)))


def inputs() -> ReportInputs:
    idx = sessions("1995-01-03", "1999-12-31")
    # Rise, a 25% bear market in 1997, recovery and new highs.
    t = np.arange(len(idx), dtype="float64")
    level = 100 + 0.05 * t
    dip = (idx >= pd.Timestamp("1997-03-03")) & (idx < pd.Timestamp("1998-03-02"))
    level[dip] *= 1 - 0.25 * np.sin(np.linspace(0, np.pi, dip.sum()))
    spx = pd.Series(level, index=idx)
    ndx = spx.loc["1996-01-02":] * 2
    months = pd.date_range("1994-01-01", "1999-12-01", freq="MS")
    in_recession = (months >= pd.Timestamp("1997-06-01")) & (months < pd.Timestamp("1998-01-01"))
    usrec = pd.Series(in_recession.astype("float64"), index=months)
    return ReportInputs(
        spx=spx,
        ndx=ndx,
        usrec=usrec,
        as_of=date(1999, 12, 31),
        generated_at=datetime(1999, 12, 31, 19, 0, tzinfo=NEW_YORK),
        snapshot="test",
    )


def test_weekly_labels_sit_on_the_grid_and_are_ordered() -> None:
    lab = weekly_labels(inputs())
    assert (pd.DatetimeIndex(lab.index).day_of_week <= 4).all()
    assert lab.index.is_monotonic_increasing
    for h in (1, 3, 6, 12):
        crs, brs = lab[f"correction_risk_{h}m"], lab[f"bear_risk_{h}m"]
        known = crs.notna() & brs.notna()
        assert (brs[known] <= crs[known]).all()
    # Just before the dip both the correction and the bear label are positive.
    assert lab.loc["1997-01-03", "bear_risk_12m"] == 1.0
    # The recession runs from 1997-06-01 to the end of 1997: positive a few months before it, no
    # label inside it, zero after it.
    assert lab.loc["1997-02-07", "recession_risk_6m"] == 1.0
    assert np.isnan(lab.loc["1997-07-03", "recession_risk_6m"])
    assert lab.loc["1998-02-06", "recession_risk_1m"] == 0.0
    # NBER dating is final only through 1998-03-31: later 12m windows are unknown.
    assert lab.loc["1999-06-04":, "recession_risk_12m"].isna().all()


def test_grading_window_starts_at_ten_percent_and_ends_at_recovery_or_cap() -> None:
    inp = inputs()
    big = [d for d in declines_from_highs(inp.spx) if d.depth >= 0.10]
    assert len(big) == 1
    start, end = grading_window(inp.spx, big[0])
    assert inp.spx[start] <= big[0].peak_close * 0.9
    assert inp.spx[:start].iloc[:-1].loc[big[0].peak :].min() > big[0].peak_close * 0.9
    assert end is not None
    assert end <= big[0].trough + pd.DateOffset(months=12)


def test_report_has_every_section() -> None:
    text = build_events_report(inputs())
    for heading in (
        "## Base rates",
        "## NBER recession starts in the data",
        "## S&P 500 primary episodes, 5%+",
        "## S&P 500 internal swings (10% zigzag",
        "## S&P 500 grading windows",
        "## Nasdaq Composite primary episodes, 5%+",
    ):
        assert heading in text
    assert "1997-06" in text
    assert "| bear |" in text


def test_grid_date_without_a_close_raises() -> None:
    inp = inputs()
    holed = inp.spx.drop(pd.Timestamp("1998-06-05"))  # a Friday
    with pytest.raises(ValueError, match="without an S&P 500 close"):
        weekly_labels(ReportInputs(holed, inp.ndx, inp.usrec, inp.as_of, inp.generated_at, "x"))
