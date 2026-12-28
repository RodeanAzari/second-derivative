"""Score labels (spec/10 "Labels"), checked on hand-built price paths."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.backtest.labels import (
    BEAR,
    CORRECTION,
    detection_label,
    drawdown_label,
    forward_min_return,
    recession_label,
    recession_starts,
)
from second_derivative.errors import DataError
from second_derivative.validation.metrics import auc
from second_derivative.validation.pooled_study import event_count


def series(start: str, values: Sequence[float], freq: str = "B") -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq=freq)
    return pd.Series(values, index=idx, dtype="float64")


def monthly(start: str, values: Sequence[float]) -> pd.Series:
    return series(start, values, freq="MS")


def test_forward_min_return_counts_from_the_as_of_close() -> None:
    # Monthly closes; a 1-month window ending exactly on the next month's date includes it.
    closes = monthly("2000-01-01", [100, 120, 90, 95, 99])
    fwd = forward_min_return(closes, 1)
    assert fwd.iloc[0] == pytest.approx(0.20)  # only Feb (120) is in (Jan 1, Feb 1]
    assert fwd.iloc[1] == pytest.approx(-0.25)  # 120 -> 90
    assert fwd.iloc[3] == pytest.approx(99 / 95 - 1)
    assert np.isnan(fwd.iloc[4])  # window not passed yet


def test_rally_then_drop_is_not_a_drop_from_the_as_of_close() -> None:
    # Up 20%, then down 15% from that peak: still 2% above the as-of close, so no correction.
    closes = monthly("2000-01-01", [100, 120, 102, 110])
    assert drawdown_label(closes, closes.iloc[:0], CORRECTION, 2).iloc[0] == 0.0


def test_window_is_inclusive_at_the_end_and_exclusive_at_the_start() -> None:
    closes = monthly("2000-01-01", [100, 100, 100, 89, 100, 100])
    lab = drawdown_label(closes, closes.iloc[:0], CORRECTION, 2)
    assert lab.iloc[0] == 0.0  # Apr 1 is 3 months out
    assert lab.iloc[1] == 1.0  # Feb 1 + 2 months = Apr 1, inside
    assert lab.iloc[3] == 0.0  # its own close does not count
    assert lab.iloc[4:].isna().all()  # May and Jun: windows still open
    assert lab.iloc[:4].notna().all()


@pytest.mark.parametrize(
    ("low", "correction", "bear"),
    [
        (90.0, 1.0, 0.0),  # exactly 10%: counts
        (90.0001, 0.0, 0.0),
        (80.0, 1.0, 1.0),  # exactly 20%
        (80.0001, 1.0, 0.0),
    ],
)
def test_threshold_boundaries(low: float, correction: float, bear: float) -> None:
    closes = monthly("2000-01-01", [100, low, 100])
    empty = closes.iloc[:0]
    assert drawdown_label(closes, empty, CORRECTION, 1).iloc[0] == correction
    assert drawdown_label(closes, empty, BEAR, 1).iloc[0] == bear


def test_nasdaq_drop_alone_triggers_and_its_threshold_is_its_own() -> None:
    spx = monthly("2000-01-01", [100, 95, 100])
    ndx_14 = monthly("2000-01-01", [100, 86, 100])  # 14%: below the 15% Nasdaq threshold
    ndx_15 = monthly("2000-01-01", [100, 85, 100])
    assert drawdown_label(spx, ndx_14, CORRECTION, 1).iloc[0] == 0.0
    assert drawdown_label(spx, ndx_15, CORRECTION, 1).iloc[0] == 1.0
    ndx_30 = monthly("2000-01-01", [100, 70, 100])
    assert drawdown_label(spx, ndx_30, BEAR, 1).iloc[0] == 1.0


def test_before_the_nasdaq_starts_the_sp500_decides_alone() -> None:
    spx = monthly("2000-01-01", [100, 100, 100, 100])
    ndx = monthly("2000-02-01", [100, 50, 100])  # starts a month later
    lab = drawdown_label(spx, ndx, CORRECTION, 1)
    assert lab.iloc[0] == 0.0  # no Nasdaq close on Jan 1
    assert lab.iloc[1] == 1.0


@settings(max_examples=100, deadline=None)
@given(
    spx=st.lists(st.floats(1.0, 1e4), min_size=30, max_size=80),
    ndx=st.lists(st.floats(1.0, 1e4), min_size=30, max_size=80),
    horizon=st.integers(1, 3),
)
def test_bear_is_never_above_correction(spx: list[float], ndx: list[float], horizon: int) -> None:
    s, n = series("2000-01-03", spx), series("2000-01-03", ndx)
    crs = drawdown_label(s, n, CORRECTION, horizon)
    brs = drawdown_label(s, n, BEAR, horizon)
    known = crs.notna() & brs.notna()
    assert (brs[known] <= crs[known]).all()
    # Both are known on exactly the same dates, and only once the window has passed.
    assert crs.isna().equals(brs.isna())
    assert crs.isna().sum() > 0


@pytest.mark.parametrize(
    "bad",
    [
        pd.Series([100.0, -1.0], index=pd.date_range("2000-01-01", periods=2)),
        pd.Series([100.0, np.nan], index=pd.date_range("2000-01-01", periods=2)),
        pd.Series([100.0, 90.0], index=pd.DatetimeIndex(["2000-01-02", "2000-01-01"])),
        pd.Series([100.0, 90.0], index=[0, 1]),
    ],
)
def test_bad_closes_raise(bad: pd.Series) -> None:
    with pytest.raises(DataError):
        forward_min_return(bad, 1)


def test_recession_starts_are_zero_to_one_transitions() -> None:
    usrec = monthly("2000-01-01", [1, 0, 0, 1, 1, 0, 1, 0])
    assert list(recession_starts(usrec)) == [pd.Timestamp("2000-04-01"), pd.Timestamp("2000-07-01")]


@pytest.mark.parametrize(
    "bad",
    [
        monthly("2000-01-01", [0, 2, 0]),
        pd.Series([0.0, 1.0], index=pd.DatetimeIndex(["2000-01-01", "2000-03-01"])),
        pd.Series([0.0, 1.0], index=pd.DatetimeIndex(["2000-01-15", "2000-02-15"])),
    ],
)
def test_bad_usrec_raises(bad: pd.Series) -> None:
    with pytest.raises(DataError):
        recession_starts(bad)


def test_recession_label_window_and_dating_lag() -> None:
    usrec = monthly("2000-01-01", [0] * 12 + [1, 1, 0] + [0] * 33)  # start 2001-01-01
    dates = pd.DatetimeIndex(["2000-01-01", "2000-01-02", "2001-01-01", "2002-06-01", "2003-06-01"])
    lab = recession_label(dates, usrec, 12, dated_through=pd.Timestamp("2004-06-01"))
    assert lab.iloc[:2].tolist() == [1.0, 1.0]  # 2000-01-01 + 12m = 2001-01-01, inside
    assert np.isnan(lab.iloc[2])  # the recession is under way: no label (2026-12-23)
    assert lab.iloc[3:].tolist() == [0.0, 0.0]
    # With NBER dating final only through 2003-01-01, the 2002-06 and 2003-06 windows are unknown,
    # but a window holding a known start stays positive.
    late = recession_label(dates, usrec, 12, dated_through=pd.Timestamp("2003-01-01"))
    assert late.iloc[0] == 1.0
    assert late.iloc[3:].isna().all()
    early = recession_label(dates, usrec, 18, dated_through=pd.Timestamp("2001-02-01"))
    assert early.iloc[0] == 1.0  # known start inside an unfinished window


def test_weeks_inside_a_recession_have_no_label_even_before_the_next_one() -> None:
    # Recessions 1980-02..07 and 1981-08..: as in the real record, the second starts within
    # 12 months of the weeks right after the first.
    usrec = monthly("1979-01-01", [0] * 13 + [1] * 6 + [0] * 12 + [1] * 5 + [0] * 30)
    dates = pd.date_range("1979-01-05", "1982-12-31", freq="W-FRI")
    lab = recession_label(dates, usrec, 12, dated_through=pd.Timestamp("1984-06-01"))
    first = (dates >= pd.Timestamp("1980-02-01")) & (dates < pd.Timestamp("1980-08-01"))
    second = (dates >= pd.Timestamp("1981-08-01")) & (dates < pd.Timestamp("1982-01-01"))
    np.testing.assert_array_equal(lab.isna().to_numpy(), first | second)
    assert (
        lab[(dates >= pd.Timestamp("1980-08-01")) & (dates < pd.Timestamp("1981-08-01"))] == 1.0
    ).all()  # first day after
    assert (lab[dates >= pd.Timestamp("1982-01-01")] == 0.0).all()
    # Two events: dropping the unlabelled weeks must not join the run-ups to the two recessions.
    assert event_count(lab.to_numpy(), np.ones(len(lab), dtype=bool)) == 2


def test_detection_label_on_the_1980s_recessions() -> None:
    # 1980-02..07 (six months), then 1981-08.. sixteen months, as in the real record.
    usrec = monthly("1977-01-01", [0] * 37 + [1] * 6 + [0] * 12 + [1] * 16 + [0] * 60)
    dates = pd.date_range("1977-01-07", "1986-12-26", freq="W-FRI")
    lab = detection_label(dates, usrec, dated_through=pd.Timestamp("1988-01-01"))

    def between(a: str, b: str) -> pd.Series:
        return lab[(dates >= pd.Timestamp(a)) & (dates < pd.Timestamp(b))]

    assert (between("1977-01-01", "1980-02-01") == 0).all()
    assert (between("1980-02-01", "1980-08-01") == 1).all()  # 182 days: all of the first one
    assert between("1980-08-01", "1981-07-31").isna().all()  # still raised from the first
    assert between("1981-07-31", "1981-08-01").tolist() == [0.0]  # 52 weeks are a day short
    assert (between("1981-08-01", "1982-01-30") == 1).all()
    assert between("1982-01-30", "1983-11-30").isna().all()  # its rest, and 52 weeks after
    assert (between("1983-11-30", "1987-01-01") == 0).all()
    assert (lab == 1).sum() == 2 * 26
    assert event_count(lab.to_numpy(), np.ones(len(lab), dtype=bool)) == 2


def test_detection_label_of_a_short_and_of_an_undated_recession() -> None:
    usrec = monthly("2018-01-01", [0] * 26 + [1] * 2 + [0] * 40)  # 2020-03 and 04 only
    dates = pd.date_range("2018-01-05", "2023-06-30", freq="W-FRI")
    lab = detection_label(dates, usrec, dated_through=pd.Timestamp("2022-01-01"))
    assert (lab == 1).sum() == 26  # as long as any other, though it lasted nine weeks
    assert lab[dates > pd.Timestamp("2022-01-01")].isna().all()  # NBER may still date one
    assert lab[dates == pd.Timestamp("2021-12-31")].item() == 0
    early = detection_label(dates, usrec, dated_through=pd.Timestamp("2020-04-01"))
    assert (early == 1).sum() == 26  # a known start needs no dating lag


@pytest.mark.parametrize("late", [0, 4, 13, 26])
def test_the_auc_of_a_detector_is_its_delay(late: int) -> None:
    # The reason for 26 weeks: 2 x AUC - 1 is gate 5's delay part, 1 - delay / 26.
    usrec = monthly("1990-01-01", [0] * 30 + [1] * 12 + [0] * 60)
    dates = pd.date_range("1990-01-05", "1998-01-02", freq="W-FRI")
    y = detection_label(dates, usrec, dated_through=pd.Timestamp("1999-01-01")).to_numpy()
    flag = np.zeros(len(dates))
    flag[np.flatnonzero(y == 1)[0] + late :][:60] = 1.0  # on for good, into the unknown weeks
    known = ~np.isnan(y)
    assert 2 * auc(y[known], flag[known]) - 1 == pytest.approx(1 - late / 26)


def test_event_count_by_hand() -> None:
    y = np.array([0, 1, 1, np.nan, 1, 0, 1, 1, 1, np.nan])
    every = np.ones(len(y), dtype=bool)
    assert event_count(y, every) == 3  # a gap ends an event
    gap_in_rows = every.copy()
    gap_in_rows[7] = False  # a week with no indicator value does not split the event around it
    assert event_count(y, gap_in_rows) == 3
    only_first = np.arange(len(y)) < 3
    assert event_count(y, only_first) == 1
    assert event_count(y, ~every) == 0
    assert event_count(np.ones(4), np.ones(4, dtype=bool)) == 1  # starts on an event
