"""The pre-2000 gate of Recession Risk from the yield curve (spec/decisions.md 2026-12-29)."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import recession as rc
from second_derivative.backtest.labels import add_months, recession_label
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


def _made_up(
    end: str = "2010-12-31", more: tuple[int, ...] = ()
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """A curve, the label and the normal level, weekly from 1950 to `end`."""
    weeks = pd.date_range("1950-01-06", end, freq="W-FRI")
    months = pd.date_range("1949-01-01", "2012-12-01", freq="MS")
    usrec = pd.Series(0.0, index=months)
    for year in (1953, 1958, 1963, 1967, 1973, 1979, 1984, 1991, 1995, 2003, *more):
        usrec[f"{year}-06" : f"{year + 1}-03"] = 1.0
    y = recession_label(weeks, usrec, 12, pd.Timestamp("2011-12-31"))
    noise = 1.5 * np.random.default_rng(3).normal(size=len(y))
    curve = pd.Series(1.5 - 2.0 * y.fillna(0.0).to_numpy() + noise, index=weeks)
    return curve, y, pd.Series(20.0, index=weeks)


def test_the_shown_chance_by_a_separate_fit() -> None:
    curve, y, normal = _made_up()
    out = rc.shown(curve, y, normal)
    weeks = pd.DatetimeIndex(curve.index)
    assert out["level"].loc[:"1969"].isna().all()
    assert out["level"].loc["1970":].between(0, 100).all()
    for year, last in ((1970, "1967-03-31"), (1985, "1982-03-31"), (2000, "1997-03-31")):
        # Settled before 1 January: 12 months plus NBER's 21, so weeks to the end of March.
        old = (weeks <= pd.Timestamp(last)) & y.notna()
        a, b = np.zeros(2)  # plain Newton steps, no shared code
        z, t = -curve[old].to_numpy(), y[old].to_numpy()
        for _ in range(50):
            p = 1 / (1 + np.exp(-(a + b * z)))
            v = p * (1 - p)
            h = np.array([[v.sum(), (v * z).sum()], [(v * z).sum(), (v * z * z).sum()]])
            da, db = np.linalg.solve(h, [(t - p).sum(), ((t - p) * z).sum()])
            a, b = a + da, b + db
        now = curve[str(year)]
        want = 100 / (1 + np.exp(-(a - b * now)))
        pd.testing.assert_series_equal(out["level"][str(year)], want, check_names=False, rtol=1e-6)


def test_the_shown_chance_never_changes_when_later_data_arrive() -> None:
    curve, y, normal = _made_up()
    whole = rc.shown(curve, y, normal)
    for end in ("1988-06-30", "1999-12-31", "2004-02-29"):
        cut = slice(None, end)
        # What was not settled by then was not known by then.
        known = y.loc[cut].where(
            add_months(pd.DatetimeIndex(y.loc[cut].index), 33) <= pd.Timestamp(end)
        )
        part = rc.shown(curve.loc[cut], known, normal.loc[cut])
        pd.testing.assert_frame_equal(part, whole.loc[cut], check_freq=False)


def test_nothing_after_1999_trains_the_shown_chance() -> None:
    curve, y, normal = _made_up()
    whole = rc.shown(curve, y, normal)
    flipped = y.where(y.index < "1997-04-01", 1.0 - y)
    pd.testing.assert_frame_equal(rc.shown(curve, flipped, normal), whole)
    # The last week that counts does count.
    moved = y.where(y.index < "1997-03-01", 1.0 - y)
    assert not np.allclose(rc.shown(curve, moved, normal)["level"]["2005"], whole["level"]["2005"])


def test_a_flatter_curve_means_more_risk_and_a_missing_one_no_number() -> None:
    curve, y, normal = _made_up()
    curve.loc["2006"] = np.linspace(3.0, -1.0, len(curve.loc["2006"]))
    curve.loc["2007-03"] = np.nan
    out = rc.shown(curve, y, normal)
    assert (out["level"]["2006"].diff().dropna() > 0).all()
    assert out["level"]["2007-03"].isna().all()
    assert out["level"]["2007-04"].notna().all()
    last = out.loc["2006"].iloc[-1]
    assert last["change_4w"] == pytest.approx(last["level"] - out["level"]["2006"].iloc[-5])
    assert last["curve"] == -1.0
    assert last["normal_level"] == 20.0
