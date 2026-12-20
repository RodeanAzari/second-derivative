"""Evaluation windows (phase 4 step 2; spec/decisions.md 2026-12-20)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import scores_report as sr
from second_derivative.backtest import window as w
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.validation.cv import purged_walk_forward


def weeks(start: str, end: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(weekly_grid(date.fromisoformat(start), date.fromisoformat(end)))


def test_training_window_is_the_phase_1_to_3_setting() -> None:
    # The values every pre-2000 report was made with: changing one changes them all.
    t = w.TRAINING
    assert (t.fit_start, t.first_test_year, t.grid_end, t.label_as_of) == (
        date(1950, 1, 1), 1970, date(1999, 12, 31), date(2003, 1, 31))  # fmt: skip
    assert dict(t.samples) == {
        "training 1970-1999": ("1970-01-01", "1999-12-31"),
        "discovery 1970-1989": ("1970-01-01", "1989-12-31"),
        "replication 1990-1999": ("1990-01-01", "1999-12-31"),
    }
    assert not t.frozen_fit
    named = (bl.FIT_START, bl.FIRST_TEST_YEAR, bl.TRAINING_END, bl.LABEL_AS_OF)
    assert named == (t.fit_start, t.first_test_year, t.grid_end, t.label_as_of)
    samples = bl.SAMPLES
    assert samples == dict(t.samples)


def test_the_dry_run_reads_nothing_after_1999() -> None:
    d = w.DRY_RUN
    assert d.frozen_fit
    assert d.grid_end == d.label_as_of == date(1999, 12, 31)
    assert d.first_test_year == 1975
    assert all(b <= "1999-12-31" for _, b in d.samples.values())


def test_holdout_window() -> None:
    h = w.holdout(date(2027, 1, 8))
    assert h.frozen_fit
    assert h.first_test_year == 2000
    assert h.grid_end == h.label_as_of == date(2027, 1, 8)
    assert dict(h.samples) == {"holdout 2000-2027": ("2000-01-01", "2027-01-08")}
    with pytest.raises(ValueError, match="no settled week"):
        w.holdout(date(2000, 6, 30))


def test_frozen_split_trains_only_on_labels_closed_before_the_first_test_day() -> None:
    dates = weeks("1950-01-01", "1999-12-31")
    (s,) = w.frozen_split(dates, 1975, 12)
    first_test = pd.Timestamp("1975-01-01")
    assert dates[s.test[0]] >= first_test > dates[s.test[0] - 1]
    assert s.test[-1] == len(dates) - 1
    # Last training week: its 12-month label ends more than 4 weeks before 1975-01-01.
    last_train = dates[s.train[-1]]
    assert last_train + pd.DateOffset(months=12) + pd.Timedelta(weeks=4) < first_test
    assert last_train > pd.Timestamp("1973-11-01")  # and nothing more than that is purged
    assert s.train[0] == 0


def test_frozen_split_is_the_first_yearly_split_extended_to_every_later_year() -> None:
    dates = weeks("1950-01-01", "1999-12-31")
    (frozen,) = w.frozen_split(dates, 1975, 12)
    first = purged_walk_forward(dates, 1975, 12)[0]
    np.testing.assert_array_equal(frozen.train, first.train)
    np.testing.assert_array_equal(frozen.test[: len(first.test)], first.test)


@pytest.mark.parametrize(("start", "end", "year"), [
    ("1950-01-01", "1974-12-31", 1975),  # no test week
    ("1975-01-01", "1980-12-31", 1975),  # no training week
])  # fmt: skip
def test_frozen_split_empty_sides(start: str, end: str, year: int) -> None:
    assert w.frozen_split(weeks(start, end), year, 12) == []


def test_splits_follow_the_window() -> None:
    dates = weeks("1950-01-01", "1999-12-31")
    assert len(w.splits(dates, w.TRAINING, 12)) == 30
    assert [s.name for s in w.splits(dates, w.DRY_RUN, 12)] == ["frozen 1975"]


def _data(seed: int = 3) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    dates = weeks("1950-01-01", "1999-12-31")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=len(dates))
    y = (x + rng.normal(size=len(dates)) > 0.5).astype(float)
    return dates, x, y


def test_baseline_walk_forward_default_is_the_training_window() -> None:
    dates, x, y = _data()
    np.testing.assert_array_equal(bl.walk_forward(x, y, dates).prob,
                                  bl.walk_forward(x, y, dates, w.TRAINING).prob)  # fmt: skip


def test_frozen_fit_ignores_every_label_from_the_first_test_year() -> None:
    dates, x, y = _data()
    wf = bl.walk_forward(x, y, dates, w.DRY_RUN)
    assert wf.years == 1
    assert np.isnan(wf.prob[dates.year < 1975]).all()
    assert not np.isnan(wf.prob[dates.year >= 1975]).any()
    # A frozen fit is one logistic curve: the same x gives the same probability in any year.
    order = np.argsort(x[dates.year >= 1975])
    assert np.all(np.diff(wf.prob[dates.year >= 1975][order]) >= 0)
    # Rewriting every label from 1974 on (open or after the fit) cannot move a forecast.
    y2 = y.copy()
    late = dates >= pd.Timestamp("1974-01-01")
    y2[late] = 1.0 - y2[late]
    np.testing.assert_array_equal(wf.prob, bl.walk_forward(x, y2, dates, w.DRY_RUN).prob)
    # The yearly refit does use them.
    assert not np.allclose(bl.walk_forward(x, y, dates).prob[dates.year == 1990],
                           bl.walk_forward(x, y2, dates).prob[dates.year == 1990])  # fmt: skip


def test_frozen_fit_differs_from_the_yearly_refit_after_the_first_year() -> None:
    dates, x, y = _data()
    frozen = bl.walk_forward(x, y, dates, w.DRY_RUN).prob
    # The scores' walk-forward takes the same frozen split.
    same = sr.walk_forward(x, y, dates, w.DRY_RUN)
    np.testing.assert_allclose(frozen[dates.year >= 1975], same[dates.year >= 1975])
    refit = bl.walk_forward(x, y, dates).prob
    first = dates.year == 1975
    np.testing.assert_allclose(frozen[first], refit[first])
    assert not np.allclose(frozen[dates.year == 1990], refit[dates.year == 1990])


def test_score_forecast_scores_the_window_sample() -> None:
    dates, x, y = _data()
    noise = np.random.default_rng(9).normal(size=len(dates))
    train = sr.score_forecast("graded", x, noise, y, dates)
    dry = sr.score_forecast("graded", x, noise, y, dates, window=w.DRY_RUN)
    assert train is not None
    assert dry is not None
    assert train.weeks == int(((dates.year >= 1970) & (dates.year <= 1999)).sum())
    assert dry.weeks == int(((dates.year >= 1975) & (dates.year <= 1999)).sum())


def test_score_forecast_is_cut_to_the_window_sample_not_the_scored_years() -> None:
    dates, x, y = _data()
    noise = np.random.default_rng(9).normal(size=len(dates))
    late = w.Window("late", date(1950, 1, 1), 1975, date(1999, 12, 31), date(1999, 12, 31),
                    {"late 1990-1999": ("1990-01-01", "1999-12-31")}, frozen_fit=True)  # fmt: skip
    f = sr.score_forecast("graded", x, noise, y, dates, window=late)
    assert f is not None
    assert f.weeks == int((dates.year >= 1990).sum())
    assert f.first.startswith("1990-01")
