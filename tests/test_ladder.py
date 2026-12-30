"""The pre-2000 gate of the 1- and 3-month Correction Risk (spec/decisions.md 2026-12-29)."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import ladder as ld
from second_derivative.backtest import recession as rc
from second_derivative.errors import DataError
from second_derivative.indicators.compute import weekly_values
from second_derivative.indicators.registry import load_indicators
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.validation.tests import diebold_mariano

WEEKS = pd.DatetimeIndex(bl.grid())


def _made_up(useful: bool, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A slowly moving chance per horizon, and events drawn from it (or from its average)."""
    rng = np.random.default_rng(seed)
    z = np.zeros(len(WEEKS))
    for i in range(1, len(z)):
        z[i] = 0.9 * z[i - 1] + 0.6 * rng.normal()
    p = 1.0 / (1.0 + np.exp(2.0 - z))
    stated = pd.DataFrame({1: p / 2.0, 3: p}, index=WEEKS)
    true = stated if useful else stated * 0.0 + stated.mean()
    labels = (pd.DataFrame(rng.random(stated.shape), WEEKS, stated.columns) < true).astype(float)
    return stated, labels


def test_a_useful_volatility_passes_and_a_useless_one_does_not() -> None:
    for months in ld.HORIZONS:
        good = ld.run(*_made_up(True), months, reps=20)
        assert [c.met for c in rc.gate(good, ld.MODEL)] == [True, True, True]
        bad = ld.run(*_made_up(False, seed=1), months, reps=20)
        assert not all(c.met for c in rc.gate(bad, ld.MODEL))


def test_each_horizon_reads_its_own_chance_and_label() -> None:
    stated, labels = _made_up(True)
    for months, other in ((1, 3), (3, 1)):
        before = ld.run(stated, labels, months, reps=5).probs
        mixed_s, mixed_l = stated.copy(), labels.copy()
        mixed_s[other], mixed_l[other] = stated[other].to_numpy()[::-1], 1.0 - labels[other]
        pd.testing.assert_frame_equal(before, ld.run(mixed_s, mixed_l, months, reps=5).probs)


def test_the_feature_is_a_10_percent_fall_within_the_horizon() -> None:
    spec = load_indicators()["vol_touch_prob"]
    for months in ld.HORIZONS:
        new = ld.horizon_spec(spec, months)
        assert new.id == f"vol_touch_prob_{months}m"
        expected = {**spec.transform.params, "depth": 0.10, "horizon_years": months / 12}  # type: ignore[union-attr]  # a custom transform
        assert new.transform.params == expected  # type: ignore[union-attr]  # same


def test_chances_are_cut_at_one_in_a_million() -> None:
    stated, labels = _made_up(True)
    low = stated.index[::7]

    def probs(value: float) -> pd.DataFrame:
        x = stated.copy()
        x.loc[low] = value
        return ld.run(x, labels, 1, reps=5).probs.loc["1970":]

    pd.testing.assert_frame_equal(probs(1e-9), probs(1e-6))
    assert not np.allclose(probs(1e-5), probs(1e-6))


def test_the_sign_is_fixed() -> None:
    stated, labels = _made_up(True)
    study = ld.run(1.0 - stated, labels, 3, reps=20)
    assert rc.card(study, ld.MODEL, rc.WHOLE).years_with_slope == "0/30"
    assert not any(c.met for c in rc.gate(study, ld.MODEL))


@pytest.mark.parametrize("months", [1, 3])
def test_a_fit_uses_only_weeks_whose_window_is_over(months: int) -> None:
    stated, labels = _made_up(True)
    before = ld.run(stated, labels, months, reps=5).probs
    # Flip every label not settled four weeks (the embargo) before January 1985.
    edge = pd.Timestamp("1985-01-01") - pd.Timedelta(weeks=4) - pd.DateOffset(months=months)
    changed = labels.copy()
    changed.loc[changed.index >= edge] = 1.0 - changed.loc[changed.index >= edge]
    after = ld.run(stated, changed, months, reps=5).probs
    pd.testing.assert_frame_equal(before.loc[:"1985"], after.loc[:"1985"])
    assert not np.allclose(before.loc["1986"], after.loc["1986"])
    # And the last settled week does count.
    changed = labels.copy()
    last = changed.index[changed.index < edge - pd.Timedelta(days=3)][-8:]
    changed.loc[last] = 1.0 - changed.loc[last]
    after = ld.run(stated, changed, months, reps=5).probs
    pd.testing.assert_frame_equal(before.loc[:"1984"], after.loc[:"1984"])
    assert not np.allclose(before.loc["1985"], after.loc["1985"])


def test_the_test_allows_for_the_overlap_of_each_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def spy(a: np.ndarray, b: np.ndarray, horizon: int) -> object:
        asked.append(horizon)
        return diebold_mariano(a, b, horizon)

    monkeypatch.setattr(ld, "diebold_mariano", spy)
    for months in ld.HORIZONS:
        ld.run(*_made_up(True), months, reps=5)
    assert asked == [5] * 3 + [14] * 3


def test_a_week_without_a_chance_is_an_error() -> None:
    stated, labels = _made_up(True)
    stated.loc["1980-06"] = np.nan
    with pytest.raises(DataError, match="without a chance"):
        ld.run(stated, labels, 1, reps=5)


def test_load_reads_each_horizon_and_its_own_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """A quiet market that crashes once, read on the weeks of 1980 only."""
    weeks = WEEKS[WEEKS.year == 1980]
    grid = [d.date() for d in weeks]
    monkeypatch.setattr(bl, "grid", lambda: grid)
    days = pd.bdate_range("1977-01-03", "1981-12-31")
    rng = np.random.default_rng(2)
    close = 100.0 * np.exp(np.cumsum(0.001 * rng.normal(size=len(days))))
    crash = pd.Timestamp("1980-06-02")
    close[days >= crash] *= 0.87  # enough for the S&P 500 (10%), not for the Nasdaq (15%)
    nasdaq = np.where(days >= pd.Timestamp("1980-11-03"), 84.0, 100.0)
    con = connect(":memory:")
    rows = pd.DataFrame({
        "series_id": "yahoo:^GSPC:close", "period_date": days, "value": close,
        "available_at": (days + pd.Timedelta(hours=16)).tz_localize("America/New_York"),
        "vintage": pd.NaT, "source": "test",
    })  # fmt: skip
    other = rows.assign(series_id="yahoo:^IXIC:close", value=nasdaq)
    write_observations(con, pd.concat([rows, other]), datetime(2026, 1, 1, tzinfo=UTC))
    specs = load_indicators()
    stated, labels = ld.load(con, specs)
    eight_before = WEEKS[crash - pd.Timedelta(weeks=8) > WEEKS][-1]
    assert labels.loc[eight_before].to_dict() == {1: 0.0, 3: 1.0}
    assert labels.loc[WEEKS[crash > WEEKS][-1]].to_dict() == {1: 1.0, 3: 1.0}
    assert labels.loc[weeks[weeks > crash][0]].to_dict() == {1: 0.0, 3: 0.0}  # it is over
    assert labels.loc[pd.Timestamp("1980-10-31")].to_dict() == {1: 1.0, 3: 1.0}  # Nasdaq alone
    assert (stated[1] <= stated[3]).all()
    year = weekly_values(con, specs["vol_touch_prob"], grid)
    assert (stated[3] <= year).all()
    assert (stated[3] < year).any()


def test_the_report_says_which_horizon_passed() -> None:
    studies = {1: ld.run(*_made_up(False, seed=1), 1, reps=20),
               3: ld.run(*_made_up(True), 3, reps=20)}  # fmt: skip
    text = ld.build_report(studies, datetime(2026, 12, 29, tzinfo=UTC), "x", "abc")
    assert "## Within 1 month: NOT passed" in text
    assert "## Within 3 months: passed" in text
    assert "nan |" not in text.replace("nan, nan", "")
