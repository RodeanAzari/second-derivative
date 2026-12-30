"""The pre-2000 gate of Recession Risk from the yield curve (spec/decisions.md 2026-12-29)."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import recession as rc
from second_derivative.backtest.labels import recession_label
from second_derivative.errors import DataError


def _study(noise: float, sign: float = 1.0) -> bl.Study:
    """A curve that falls (or with sign -1 rises) in the year before each made-up recession."""
    weeks = pd.DatetimeIndex(bl.grid())
    months = pd.date_range("1949-01-01", "2002-12-01", freq="MS")
    usrec = pd.Series(0.0, index=months)
    for year in (1953, 1958, 1963, 1967, 1973, 1979, 1984, 1991, 1996):
        usrec[f"{year}-06" : f"{year + 1}-03"] = 1.0
    y = recession_label(weeks, usrec, 12, pd.Timestamp("2001-12-31"))
    rng = np.random.default_rng(3)
    curve = 1.5 - sign * 2.0 * y.fillna(0.0) + noise * rng.normal(size=len(y))
    chosen = [b for b in bl.BASELINES if b.id in ("base_rate", rc.MODEL)]
    return bl.run_study(pd.DataFrame({rc.CURVE: curve}), pd.DataFrame({"recession_risk": y}),
                        np.random.default_rng(1), boot_reps=20, baselines=chosen,
                        targets=("recession_risk",))  # fmt: skip


@pytest.fixture(scope="module")
def good() -> bl.Study:
    return _study(1.5)


def test_a_curve_that_leads_recessions_passes_and_one_that_does_not_fails(good: bl.Study) -> None:
    assert [c.met for c in rc.gate(good)] == [True, True, True]
    # The fixed sign: a curve that rises before recessions never earns a slope.
    wrong = _study(1.5, sign=-1.0)
    assert rc.card(wrong, rc.MODEL, rc.WHOLE).years_with_slope.startswith("0/")
    assert not any(c.met for c in rc.gate(wrong))


def test_weeks_inside_a_recession_are_not_scored(good: bl.Study) -> None:
    weeks = pd.DatetimeIndex(good.labels.index)
    scored = rc.card(good, rc.MODEL, rc.WHOLE).weeks
    inside = good.labels["recession_risk"].isna() & (weeks.year >= 1970)
    assert inside.sum() > 100
    assert scored == int((weeks.year >= 1970).sum() - inside.sum())


@pytest.mark.parametrize(
    ("sample", "change", "met"),
    [
        (rc.WHOLE, {"dm_p_vs_base": 0.10}, [False, True, True]),
        (rc.WHOLE, {"dm_p_vs_base": 0.0999}, [True, True, True]),
        (rc.WHOLE, {"dm_p_vs_base": float("nan")}, [False, True, True]),
        (rc.WHOLE, {"log_loss": 9.0}, [False, True, True]),
        (rc.PARTS[0], {"log_loss": 9.0}, [True, False, True]),
        (rc.PARTS[1], {"log_loss": 9.0}, [True, False, True]),
        (rc.WHOLE, {"calib_slope": 0.49}, [True, True, False]),
        (rc.WHOLE, {"calib_slope": 2.01}, [True, True, False]),
        (rc.WHOLE, {"calib_slope": float("nan")}, [True, True, False]),
        (rc.WHOLE, {"calib_slope": 0.5}, [True, True, True]),
        (rc.WHOLE, {"calib_slope": 2.0}, [True, True, True]),
    ],
)
def test_each_condition_decides_alone(
    good: bl.Study, sample: str, change: dict[str, float], met: list[bool]
) -> None:
    cards = [
        replace(c, **change) if (c.baseline, c.sample) == (rc.MODEL, sample) else c  # type: ignore[arg-type]  # numbers only
        for c in good.cards
    ]
    study = replace(good, cards=cards)
    assert [c.met for c in rc.gate(study)] == met
    text = rc.build_report(study, datetime(2026, 12, 29, tzinfo=UTC), "x", "abc")
    assert ("**Gate: passed.**" in text) == all(met)
    assert ("**Gate: NOT passed.**" in text) == (not all(met))


def test_equal_log_loss_is_not_better(good: bl.Study) -> None:
    same = rc.card(good, "base_rate", rc.WHOLE).log_loss
    cards = [
        replace(c, log_loss=same) if (c.baseline, c.sample) == (rc.MODEL, rc.WHOLE) else c
        for c in good.cards
    ]
    assert not rc.gate(replace(good, cards=cards))[0].met


def test_run_scores_the_curve_on_the_recession_label(
    good: bl.Study, monkeypatch: pytest.MonkeyPatch
) -> None:
    curve = good.features[rc.CURVE]
    labels = good.labels.assign(correction_risk=0.0, bear_risk=0.0)
    asked = []

    def values(_con: object, spec: object, grid: object) -> pd.Series:
        asked.append((spec, grid))
        return curve

    monkeypatch.setattr(rc, "weekly_values", values)
    monkeypatch.setattr(bl, "weekly_labels", lambda _con: labels)
    monkeypatch.setattr(bl, "BOOT_REPS", 20)
    study = rc.run(None, {rc.CURVE: "the curve"})  # type: ignore[arg-type,dict-item]  # stubs
    assert asked == [("the curve", bl.grid())]
    assert {(c.baseline, c.target) for c in study.cards} == {
        ("base_rate", "recession_risk"), (rc.MODEL, "recession_risk"),
    }  # fmt: skip
    assert rc.card(study, rc.MODEL, rc.WHOLE).log_loss == pytest.approx(
        rc.card(good, rc.MODEL, rc.WHOLE).log_loss
    )


def test_the_report_never_prints_a_p_of_zero_or_nan(good: bl.Study) -> None:
    cards = [replace(c, dm_p_vs_base=1e-9) if c.baseline == rc.MODEL else c for c in good.cards]
    text = rc.build_report(
        replace(good, cards=cards), datetime(2026, 12, 29, tzinfo=UTC), "x", "abc"
    )
    assert "p <0.001" in text
    assert "| n/a |" in text
    assert "0.000 |" not in text
    assert "nan |" not in text


def test_a_missing_scorecard_is_an_error(good: bl.Study) -> None:
    with pytest.raises(DataError, match="0 scorecards"):
        rc.gate(replace(good, cards=[c for c in good.cards if c.sample != rc.PARTS[1]]))
