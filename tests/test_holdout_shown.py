"""The holdout components for what the app shows: Recession Risk from the curve and the sector
ranking (spec/decisions.md 2026-12-30). Made-up data only."""

from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative import cli
from second_derivative.backtest import holdout as ho
from second_derivative.backtest import holdout_run as hr
from second_derivative.backtest import recession as rc
from second_derivative.backtest import sector_ranking as rk
from second_derivative.backtest.window import DRY_RUN, Window, holdout
from second_derivative.errors import DataError
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.store.schema import connect
from test_recession import _made_up
from test_sector_ranking import _levels, _moving

WHEN = datetime(2026, 12, 30, tzinfo=UTC)
LATER = holdout(date(2010, 12, 31))


def _scored(
    window: Window = LATER, curve: pd.Series | None = None, seed: int = 0
) -> tuple[rc.Holdout, pd.Series, pd.Series, pd.Series]:
    made, y, normal = _made_up(more=(2000, 2007))
    # Three recessions after 2000 need a clear signal to be told from luck; much clearer than
    # this, and the slope would miss its mark.
    made = made - 1.0 * y.fillna(0.0).where(y.index >= "2000", 0.0) if curve is None else curve
    grid = slice(None, str(window.grid_end))
    made, y, normal = made.loc[grid], y.loc[grid], normal.loc[grid]
    h = rc.holdout(made, y, normal, window, np.random.default_rng(seed), boot_reps=20)
    return h, made, y, normal


def test_both_components_can_be_opened_once_and_run() -> None:
    assert {"recession_curve", "sector_ranking"} <= set(cli.HOLDOUT_BUILT)
    assert set(cli.HOLDOUT_BUILT) <= set(ho.COMPONENTS)


@pytest.mark.parametrize(("window", "fit"), [(LATER, 2000), (DRY_RUN, 1975)])
def test_the_chance_tested_is_the_one_shown_with_its_fit_in_force(window: Window, fit: int) -> None:
    h, curve, y, normal = _scored(window)
    p = rc.shown(curve, y, normal, fit)["level"] / 100
    ok = (pd.DatetimeIndex(curve.index).year >= fit) & y.notna()
    q, t = p[ok], y[ok]
    loss = float(-(t * np.log(q) + (1 - t) * np.log(1 - q)).mean())
    card = h.cards[rc.NORMAL]
    assert card.log_loss == pytest.approx(loss)
    assert card.weeks == int(ok.sum())
    assert (h.missing, h.window) == (0, window)
    # The rivals: 20% stated every week, and the mean of the weeks settled 33 months before.
    settled = curve.index < pd.Timestamp(fit, 1, 1) - pd.DateOffset(months=33)
    assert h.frozen_rate == pytest.approx(y[settled].mean())
    assert h.learned == int(y[settled].notna().sum())
    rate = pd.Series(0.2, index=t.index)
    assert h.rival_loss[rc.NORMAL] == pytest.approx(
        float(-(t * np.log(rate) + (1 - t) * np.log(1 - rate)).mean())
    )
    weights = h.decades["weeks"] / h.decades["weeks"].sum()
    assert float((weights * h.decades["chance"]).sum()) == pytest.approx(loss)


def test_a_curve_that_still_leads_passes_and_one_that_stopped_fails() -> None:
    good, curve, _, _ = _scored()
    assert [c.met for c in rc.holdout_gate(good)] == [True, True, True, True]
    # From 2000 on the same curve says the opposite: confident and wrong.
    broken = curve.copy()
    broken.loc["2000":] = 1.0 - broken.loc["2000":]
    bad, *_ = _scored(curve=broken)
    checks = rc.holdout_gate(bad)
    assert not any(c.met for c in checks)
    assert "n/a" not in checks[-1].result  # a slope all the same: a miss must be a real one
    for h, word in ((good, "**Passed.**"), (bad, "**NOT passed.**")):
        text = hr.recession_curve_report(h, WHEN, "snap", "cmd")
        assert word in text
        assert "second look" in text
        assert "nan" not in text.lower()


@pytest.mark.parametrize(
    ("window", "years"),
    [
        (LATER, ["2000-2006", "2007-2010"]),  # 11 years, cut after round(7.33)
        (DRY_RUN, ["1975-1991", "1992-1999"]),
        (replace(DRY_RUN, first_test_year=1970), ["1970-1989", "1990-1999"]),  # the gate's own
    ],
)
def test_the_parts_are_the_first_two_thirds_of_the_years_and_the_rest(
    window: Window, years: list[str]
) -> None:
    h, _, y, _ = _scored(window)
    assert h.parts["years"].to_list() == years
    settled = y.dropna()
    for name, weeks in zip(h.parts["years"], h.parts["weeks"], strict=True):
        assert weeks == len(settled.loc[name[:4] : name[5:]])
    weights = h.parts["weeks"] / h.parts["weeks"].sum()
    assert float((weights * h.parts["chance"]).sum()) == pytest.approx(h.cards[rc.NORMAL].log_loss)


@pytest.mark.parametrize("rival", [rc.NORMAL, rc.FROZEN])
@pytest.mark.parametrize("part", [0, 1])
def test_losing_one_part_to_one_rival_is_a_miss(rival: str, part: int) -> None:
    h, *_ = _scored()
    assert rc.holdout_gate(h)[2].met
    values = h.parts[rival].to_list()
    values[part] = h.parts["chance"].to_list()[part]  # as good is not better
    parts = h.parts.assign(**{rival: values})
    assert [c.met for c in rc.holdout_gate(replace(h, parts=parts))] == [True, True, False, True]
    assert not rc.holdout_gate(replace(h, parts=h.parts.iloc[:1]))[2].met


def test_weeks_without_a_chance_are_left_out_and_counted() -> None:
    _, curve, y, _ = _scored()
    gap = curve.copy()
    gap.loc["2005-03"] = np.nan
    h, *_ = _scored(curve=gap)
    lost = int(y.loc["2005-03"].notna().sum())
    assert lost > 0
    assert h.missing == lost
    assert h.cards[rc.NORMAL].weeks == int(y.loc["2000":].notna().sum()) - lost


@pytest.mark.parametrize(
    ("rival", "change", "met"),
    [
        (rc.NORMAL, {"dm_p_vs_base": 0.10}, [False, True, True, True]),
        (rc.FROZEN, {"dm_p_vs_base": 0.10}, [True, False, True, True]),
        (rc.NORMAL, {"dm_p_vs_base": 0.0999}, [True, True, True, True]),
        (rc.FROZEN, {"dm_p_vs_base": float("nan")}, [True, False, True, True]),
        (rc.NORMAL, {"calib_slope": 0.49}, [True, True, True, False]),
        (rc.NORMAL, {"calib_slope": float("nan")}, [True, True, True, False]),
        (rc.NORMAL, {"log_loss": 9.0}, [False, True, True, True]),
    ],
)
def test_each_condition_decides(rival: str, change: dict[str, float], met: list[bool]) -> None:
    h, *_ = _scored()
    cards = {**h.cards, rival: replace(h.cards[rival], **change)}  # type: ignore[arg-type]  # numbers only
    assert [c.met for c in rc.holdout_gate(replace(h, cards=cards))] == met


def test_no_normal_level_is_an_error() -> None:
    curve, y, normal = _made_up()
    normal.loc["2003-01"] = np.nan
    with pytest.raises(DataError, match="no normal level"):
        rc.holdout(curve, y, normal, LATER, np.random.default_rng(0), 20)


def _sectors(monkeypatch: pytest.MonkeyPatch, vols: np.ndarray, window: Window) -> hr.SectorRanking:
    asked = []

    def on(_con: object, as_of: date) -> tuple[pd.DataFrame, pd.Series]:
        asked.append(as_of)
        return _levels(vols)

    monkeypatch.setattr(rk, "levels_on", on)
    s = hr.sector_ranking(None, window)  # type: ignore[arg-type]  # the reader is replaced
    assert asked == [window.label_as_of]
    return s


def test_the_ranking_is_tested_on_the_windows_month_ends_by_the_gates_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = replace(DRY_RUN, first_test_year=1980, grid_end=date(1997, 6, 30))
    s = _sectors(monkeypatch, _moving(), window)
    assert s.outcome.index[0] == pd.Timestamp("1980-01-31")
    # The last month-end with 252 trading days up to 30 June 1997.
    assert s.outcome.index[-1] == pd.Timestamp("1996-06-28")
    levels, market = _levels(_moving())
    whole = rk.panel(levels, market, rk.SOURCE_LAG)
    same = whole.outcome.loc[s.outcome.index[0] : s.outcome.index[-1]]
    pd.testing.assert_frame_equal(s.outcome, same)
    want = rk.score(rk.ranking(whole).loc[same.index], same)
    assert s.results[rk.RANKING].mean == want.mean
    assert list(s.results[rk.RANKING].decades) == [1980, 1990]
    text = hr.sector_ranking_report(s, WHEN, "snap", "cmd")
    assert "**NOT passed.**" in text  # these swings move too fast for prices 75 days old
    won = replace(s.results[rk.RANKING], mean=0.5, p=0.001, decades={1980: 0.5, 1990: 0.5})
    better = replace(s, results={**s.results, rk.RANKING: won})
    assert "**Passed.**" in hr.sector_ranking_report(better, WHEN, "snap", "cmd")
    assert "| Ordering | Mean | p | 1980s | 1990s |" in text
    assert "198 month-ends, 1980-01 to 1996-06, 12 to 12 sectors" in text


def test_a_ranking_without_skill_is_reported_as_a_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _sectors(monkeypatch, np.full(_moving().shape, 0.01), DRY_RUN)
    assert "**NOT passed.**" in hr.sector_ranking_report(s, WHEN, "snap", "cmd")


@pytest.mark.parametrize("component", ["recession_curve", "sector_ranking"])
def test_the_command_runs_each_on_the_chosen_store_and_window(
    component: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "scratch.duckdb"
    connect(store).close()
    seen = []

    def compute(con: duckdb.DuckDBPyConnection, *rest: object) -> str:
        where = con.execute("SELECT path FROM duckdb_databases() WHERE path IS NOT NULL").fetchone()
        seen.append((where, rest))
        return "computed"

    monkeypatch.setattr(hr, component, compute)
    monkeypatch.setattr(hr, f"{component}_report", lambda x, *_: f"report of {x}")
    text = cli._holdout_component(component, LATER, 1, "cmd", scratch=store)
    assert text == "report of computed"
    ((where, rest),) = seen
    assert where == (str(store),)
    assert LATER in rest
    if component == "recession_curve":
        assert isinstance(rest[0], IndicatorSpec)
        assert rest[0].id == "curve_10y3m"
