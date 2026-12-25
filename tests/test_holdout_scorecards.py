"""Holdout scorecards (phase 4 step 2, part 6; spec/decisions.md 2026-12-20)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import scorecards as scs
from second_derivative.validation import scorecard as sc

FAST = sc.Settings(surrogates=199, boot_reps=40, noise_reps=12, noise_rep_surrogates=19,
                   alarm_reps=99, iaaft_iter=30)  # fmt: skip
DATES = pd.date_range("1950-01-06", "2026-06-26", freq="W-FRI")
HOLD = 2000
WINDOWS = (
    sc.Window("2000-03", pd.Timestamp("1998-03-01"), pd.Timestamp("2006-10-31")),
    sc.Window("2007-10", pd.Timestamp("2005-10-01"), pd.Timestamp("2013-03-31")),
    sc.Window("2020-02", pd.Timestamp("2018-02-01"), pd.Timestamp("2020-08-31")),
)


def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.normal()
    e = rng.normal(size=n) * np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _sample(signal: bool, seed: int) -> sc.UsSample:
    """Events where a persistent hidden state is high; a signal sees it 4 weeks early."""
    rng = np.random.default_rng(seed)
    n = len(DATES)
    state = _ar1(n + 4, 0.95, rng)
    y = (state[4:] > 0.5).astype(float)
    x = state[:-4] + 0.25 * rng.normal(size=n) if signal else _ar1(n, 0.95, rng)
    pct: np.ndarray = 100.0 * pd.Series(x).rank(pct=True).to_numpy()
    return sc.UsSample(DATES, pct, y, np.ones(n, bool), (pct >= 80).astype(float), 12)


def _card(full: bool = True, **kw: object) -> sc.HoldoutCard:
    base: dict[str, object] = {
        "indicator": "x", "score": "correction_risk", "tier": "A", "timing": "leading",
        "lookahead_risk": False, "hurdle_passed": full, "full": full,
    }  # fmt: skip
    base.update(kw)
    return sc.HoldoutCard(**base)  # type: ignore[arg-type]  # test helper


def test_a_signal_earns_a_grade_on_the_holdout_and_a_null_does_not() -> None:
    good = sc.holdout_card(_card(), _sample(True, 2), WINDOWS, FAST, np.random.default_rng(1), HOLD)
    bad = sc.holdout_card(_card(), _sample(False, 3), WINDOWS, FAST, np.random.default_rng(1), HOLD)
    assert good.status == bad.status == "tested"
    assert good.auc > 0.75
    assert good.p < 0.01
    assert good.replication == 1.0
    assert set(good.decade_aucs) == {"2000s", "2010s", "2020s"}  # holdout decades only
    assert good.loeo_run
    assert not np.isnan(good.noise_line)
    assert bad.p > 0.01
    out = sc.finish_holdout([good, bad])
    assert out.loc[0, "grade"] != "U"
    assert out.loc[1, "grade"] == "U"


def test_the_frozen_fit_never_learns_from_purged_or_holdout_labels() -> None:
    s = _sample(True, 4)
    a = sc.holdout_card(_card(False), s, WINDOWS, FAST, np.random.default_rng(0), HOLD)
    # Weeks whose 12-month label plus the 4-week embargo reaches the first test week
    # (2000-01-07; the last kept week is 1998-12-04) are purged from the fit: changing their
    # labels must not move any holdout number.
    y = s.y.copy()
    purged = (pd.Timestamp("1998-12-05") <= DATES) & (pd.Timestamp("2000-01-01") > DATES)
    y[purged] = 1.0 - y[purged]
    b = sc.holdout_card(_card(False), sc.UsSample(s.dates, s.x, y, s.calm, s.flag, 12),
                        WINDOWS, FAST, np.random.default_rng(0), HOLD)  # fmt: skip
    assert (b.auc10, b.bss10, b.j10, b.bss, b.base_rate_train) == (
        a.auc10, a.bss10, a.j10, a.bss, a.base_rate_train)  # fmt: skip
    # A label inside the fit's own weeks does move the fit.
    y2 = s.y.copy()
    fit = (pd.Timestamp("1970-01-01") <= DATES) & (pd.Timestamp("1990-01-01") > DATES)
    y2[fit] = 1.0 - y2[fit]
    c = sc.holdout_card(_card(False), sc.UsSample(s.dates, s.x, y2, s.calm, s.flag, 12),
                        WINDOWS, FAST, np.random.default_rng(0), HOLD)  # fmt: skip
    assert c.base_rate_train != pytest.approx(a.base_rate_train)


def test_a_descriptive_card_skips_the_noise_line_and_loeo_and_stays_u() -> None:
    card = sc.holdout_card(_card(False), _sample(True, 2), WINDOWS, FAST,
                           np.random.default_rng(1), HOLD)  # fmt: skip
    assert card.p < 0.01  # skill on the holdout does not lift a test capped in training
    assert not card.loeo_run
    assert np.isnan(card.noise_line)
    out = sc.finish_holdout([card])
    assert out.loc[0, "grade"] == "U"
    assert out.loc[0, "gates"] == "capped by training"
    assert np.isnan(out.loc[0, "accuracy"])


def test_too_few_holdout_events_is_not_scored() -> None:
    s = _sample(True, 5)
    y = s.y.copy()
    y[DATES.year >= HOLD] = 0.0
    y[(pd.Timestamp("2010-01-01") <= DATES) & (pd.Timestamp("2010-03-01") > DATES)] = 1.0
    card = sc.holdout_card(_card(), sc.UsSample(s.dates, s.x, y, s.calm, s.flag, 12), WINDOWS,
                           FAST, np.random.default_rng(0), HOLD)  # fmt: skip
    assert card.status == "not enough events in the holdout"
    assert sc.finish_holdout([card]).loc[0, "grade"] == "U"


def test_lookahead_risk_caps_a_holdout_a_at_b() -> None:
    c = _card(lookahead_risk=True, n_events=12, auc10=0.9, bss10=0.2, j10=0.5, stability=1.0,
              replication=1.0, noise_line=10.0, p=0.001, loeo_run=True)  # fmt: skip
    out = sc.finish_holdout([c, _card(n_events=12, auc10=0.9, bss10=0.2, j10=0.5,
                                      stability=1.0, replication=1.0, noise_line=10.0,
                                      p=0.001, loeo_run=True)])  # fmt: skip
    assert list(out["grade"]) == ["B", "A"]
    weak_p = _card(n_events=12, auc10=0.9, bss10=0.2, j10=0.5, stability=1.0, replication=1.0,
                   noise_line=10.0, p=0.03)  # fmt: skip
    assert sc.finish_holdout([weak_p]).loc[0, "grade"] == "B"  # A needs holdout p < 0.01


def test_training_hurdles_read_only_tested_cards(tmp_path: Path) -> None:
    path = tmp_path / "cards.csv"
    pd.DataFrame({
        "indicator": ["a", "b", "c"], "score": ["bottoming", "rebound", "rebound"],
        "status": ["tested", "tested", "paid data"], "hurdle": [True, False, False],
    }).to_csv(path, index=False)  # fmt: skip
    assert scs.training_hurdles(path) == {("a", "bottoming"): True, ("b", "rebound"): False}


def _recession_sample() -> sc.UsSample:
    """A coincident indicator with the Recession Risk labels: 1 in the year before each start,
    unknown inside the recession, 0 elsewhere (spec/decisions.md 2026-12-23, repair 3)."""
    n = len(DATES)
    y = np.zeros(n)
    inside = np.zeros(n, bool)
    flag = np.zeros(n)
    # (start, weeks until the flag comes on); the two before 2000 are not the holdout's.
    for start, delay in (("1975-06-06", 30), ("1990-08-03", 40), ("2001-04-06", 4),
                         ("2008-01-04", 6), ("2020-03-06", 8)):  # fmt: skip
        k = int(DATES.searchsorted(pd.Timestamp(start)))
        y[k - 52 : k] = 1.0
        inside[k : k + 45] = True
        flag[k + delay : k + 45] = 1.0
    y[inside] = np.nan
    for false in ("1985-03-01", "2014-03-07"):
        k = int(DATES.searchsorted(pd.Timestamp(false)))
        flag[k : k + 5] = 1.0
    x: np.ndarray = (
        100.0 * pd.Series(_ar1(n, 0.95, np.random.default_rng(6))).rank(pct=True).to_numpy()
    )
    starts = inside & ~np.r_[False, inside[:-1]]
    return sc.UsSample(DATES, x, y, ~inside, flag, 12, "coincident", inside, starts)


def test_coincident_detection_counts_recessions_whose_weeks_have_no_label() -> None:
    card = sc.holdout_card(_card(score="recession_risk", timing="coincident"), _recession_sample(),
                           WINDOWS, FAST, np.random.default_rng(1), HOLD)  # fmt: skip
    assert card.status == "tested"
    assert card.n_events == 3
    assert card.detect_delay_weeks == pytest.approx(6.0)  # of 4, 6 and 8; not 30 or 40
    assert card.false_detection == pytest.approx(1 / 4)  # one of the four spells from 2000
    assert not np.isnan(card.noise_line)
