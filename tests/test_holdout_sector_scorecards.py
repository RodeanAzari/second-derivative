"""Sector scorecards on the holdout (spec/decisions.md 2026-12-21, part 7b): the panel holdout
card, its frozen fit, LOEO on the holdout cells, the jobs and the report."""

import dataclasses
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import holdout_run as hr
from second_derivative.backtest import sector_scorecards as sec
from second_derivative.backtest.window import Window
from second_derivative.validation import panel as pn
from second_derivative.validation import scorecard as sc

FAST = sc.Settings(surrogates=199, boot_reps=40, noise_reps=8, noise_rep_surrogates=19,
                   alarm_reps=99, iaaft_iter=30)  # fmt: skip
DATES = pd.date_range("1950-01-06", "2026-06-26", freq="W-FRI")
FIRST = 2000


def _span(first: str, last: str) -> np.ndarray:
    return DATES.to_series().between(first, last).to_numpy()


def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.normal()
    e = rng.normal(size=n) * np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _panel(signal: bool, m: int, seed: int) -> pn.Panel:
    """m sectors; events = weeks where each sector's persistent hidden state is high; a signal
    sees that state 4 weeks earlier plus noise. Labels of the last year are open."""
    rng = np.random.default_rng(seed)
    n = len(DATES)
    xs, ys = [], []
    for _ in range(m):
        state = _ar1(n + 4, 0.95, rng)
        y = (state[4:] > 0.5).astype(float)
        y[-52:] = np.nan
        ys.append(y)
        x = state[:-4] + 0.25 * rng.normal(size=n) if signal else _ar1(n, 0.95, rng)
        xs.append(100.0 * pd.Series(x).rank(pct=True).to_numpy())
    x = np.column_stack(xs)
    windows = (
        sc.Window("1980-01", pd.Timestamp("1978-01-01"), pd.Timestamp("1981-12-31")),
        sc.Window("2008-01", pd.Timestamp("2006-01-01"), pd.Timestamp("2010-12-31")),
    )
    return pn.Panel(
        tuple(f"s{j}" for j in range(m)), DATES, x, np.column_stack(ys),
        np.ones((n, m), dtype=bool), (x >= 80).astype(float), 12, (windows,) * m,
    )  # fmt: skip


def _card(full: bool = True, **kw: object) -> sc.HoldoutCard:
    base: dict[str, object] = {
        "indicator": "x", "score": "sector_correction_risk", "tier": "A", "timing": "leading",
        "lookahead_risk": False, "hurdle_passed": full, "full": full,
    }  # fmt: skip
    base.update(kw)
    return sc.HoldoutCard(**base)  # type: ignore[arg-type]  # test helper


def test_a_shared_signal_earns_a_grade_on_the_holdout_and_a_null_does_not() -> None:
    good = pn.holdout_panel_card(_card(), _panel(True, 3, 2), FAST, np.random.default_rng(1),
                                 FIRST)  # fmt: skip
    null = pn.holdout_panel_card(_card(), _panel(False, 3, 2), FAST, np.random.default_rng(1),
                                 FIRST)  # fmt: skip
    assert set(good.decade_aucs) == {"2000s", "2010s", "2020s"}
    assert good.p < 0.01 < null.p
    assert good.replication == 1.0
    assert good.loeo_run
    assert not null.loeo_run  # p above 0.10: LOEO not run
    frame = sc.finish_holdout([good, null]).set_index("indicator", append=True)
    grades = list(frame["grade"])
    assert grades[0] in {"A", "B", "C"}
    assert grades[1] == "U"


def test_the_frozen_fit_never_learns_from_purged_or_holdout_labels() -> None:
    p = _panel(True, 2, 4)
    base = pn.skill(p, 40, np.random.default_rng(0), FIRST)
    # Labels from 1998-12-05 to 1999-12-31 close inside the embargo or after 2000: the fit
    # never sees them, and they are not scored.
    y = p.y.copy()
    cut = _span("1998-12-05", "1999-12-31")
    y[cut] = 1.0 - y[cut]
    same = pn.skill(dataclasses.replace(p, y=y), 40, np.random.default_rng(0), FIRST)
    assert same == base
    # Labels the fit does see move it.
    y2 = p.y.copy()
    early = _span("1975-01-01", "1985-12-31")
    y2[early] = 1.0 - y2[early]
    moved = pn.skill(dataclasses.replace(p, y=y2), 40, np.random.default_rng(0), FIRST)
    assert moved.bss10 != base.bss10


def test_a_sector_without_holdout_events_is_left_out_of_the_skill() -> None:
    p = _panel(True, 2, 6)
    y = p.y.copy()
    y[DATES.year >= FIRST, 1] = 0.0  # sector s1: one class in the holdout
    both = dataclasses.replace(p, y=y)
    one = dataclasses.replace(both, codes=("s0",), x=both.x[:, :1], y=both.y[:, :1],
                              calm=both.calm[:, :1], flag=both.flag[:, :1],
                              windows=both.windows[:1])  # fmt: skip
    a = pn.skill(both, 40, np.random.default_rng(0), FIRST)
    b = pn.skill(one, 40, np.random.default_rng(0), FIRST)
    assert a == b


def test_loeo_tries_only_windows_that_touch_the_holdout_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _panel(True, 1, 8)
    tried: list[int] = []

    def fake(_: sc.Pool, masks: list[np.ndarray], *__: object) -> list[tuple[float, float]]:
        tried.extend(int(m.sum()) for m in masks)
        return [(0.6, 0.01) for _ in masks]

    monkeypatch.setattr(sc, "pooled_windows", fake)
    cells = pn._holdout_cells(p, FIRST)
    rests, worst, _ = pn.loeo(p, FAST, np.random.default_rng(0), cells)
    assert worst == "s0 2008-01"  # the 1980 window misses the holdout: not tried
    assert len(tried) == 1
    assert not rests


def test_a_descriptive_card_skips_loeo_and_the_noise_line_and_stays_u() -> None:
    c = pn.holdout_panel_card(_card(full=False), _panel(True, 2, 2), FAST,
                              np.random.default_rng(1), FIRST)  # fmt: skip
    assert c.p < 0.05
    assert not c.loeo_run
    assert np.isnan(c.noise_line)
    row = sc.finish_holdout([c]).iloc[0]
    assert row["grade"] == "U"
    assert row["gates"] == "capped by training"


def test_too_few_holdout_events_gives_no_score() -> None:
    p = _panel(True, 2, 3)
    y = p.y.copy()
    y[DATES.year >= FIRST] = 0.0
    y[_span("2010-01-01", "2010-03-31"), 0] = 1.0  # one spell
    c = pn.holdout_panel_card(_card(), dataclasses.replace(p, y=y), FAST,
                              np.random.default_rng(1), FIRST)  # fmt: skip
    assert c.n_events == 1
    assert c.status == "not enough events in the holdout"


def test_holdout_jobs_keep_panels_and_seeds_and_mark_full_by_training_hurdle() -> None:
    p = _panel(True, 2, 2)
    a = sc.Card("a", "sector_bottoming", "A", True, "leading", False)
    b = sc.Card("b", "sector_bottoming", "B", True, "leading", True)
    gone = sc.Card("c", "sector_bottoming", "A", True, "leading", False, status="no data")
    jobs = [sec.PanelJob(a, p, FAST, 11), sec.PanelJob(b, p, FAST, 12)]
    out, idle = sec.holdout_jobs([gone], jobs, {("a", "sector_bottoming"): True})
    assert [(j.card.indicator, j.card.full, j.card.hurdle_passed, j.seed) for j in out] == [
        ("a", True, True, 11), ("b", False, False, 12)
    ]  # fmt: skip
    assert out[1].card.lookahead_risk
    assert out[0].panel is p
    assert [(c.indicator, c.status) for c in idle] == [("c", "no data")]


def test_a_failing_holdout_job_reports_why() -> None:
    p = _panel(True, 1, 2)
    job = sec.HoldoutPanelJob(_card(timing="coincident"), p, FAST, 1)
    out = sec.run_holdout_job(job, FIRST)
    assert out.status.startswith("could not be scored: x: panel tests score leading")


def test_sector_report_names_its_design_seed_and_training_cards() -> None:
    w = Window("dry run", date(1950, 1, 1), 1975, date(1999, 12, 31), date(1999, 12, 31),
               {"dry run 1975-1999": ("1975-01-01", "1999-12-31")}, True)  # fmt: skip
    c = pn.holdout_panel_card(_card(), _panel(True, 2, 2), FAST, np.random.default_rng(1),
                              FIRST)  # fmt: skip
    cards = hr.Scorecards(w, sc.finish_holdout([c]), {"A": 199}, 40)
    text = hr.sector_scorecards_report(cards, datetime(2026, 12, 21), "-", "cmd")
    assert text.startswith("# Sector scorecards on the dry run window")
    assert "2026-12-21, part 7b" in text
    assert "seed 20261202" in text
    assert "`reports/sector_scorecards_v1.csv` and `reports/sector_scorecards_v2.csv`" in text
