"""Training scorecards (phase 1 step 10): the scorecard machinery on synthetic data with known
answers, the gates and grades across tests, and the frozen-flag rule."""

import pickle
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from second_derivative.backtest import scorecards as scs
from second_derivative.backtest.scorecards import (
    Job,
    Prepared,
    _run_one,
    flag_from,
    frozen_settings,
    job_key,
    run_all,
    run_jobs,
)
from second_derivative.errors import ConfigError, DataError
from second_derivative.indicators.registry import load_indicators
from second_derivative.validation import panel as pn
from second_derivative.validation import scorecard as sc
from second_derivative.validation.international import load_international
from second_derivative.validation.markets import load_markets
from second_derivative.validation.metrics import auc
from second_derivative.validation.score import hurdle_p

FAST = sc.Settings(surrogates=199, boot_reps=40, noise_reps=12, noise_rep_surrogates=19,
                   alarm_reps=99, iaaft_iter=30)  # fmt: skip
DATES = pd.date_range("1950-01-06", "1999-12-31", freq="W-FRI")


def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.normal()
    e = rng.normal(size=n) * np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _pct(v: np.ndarray) -> np.ndarray:
    return 100.0 * (pd.Series(v).rank(pct=True).to_numpy())


def _sample(signal: bool, seed: int) -> sc.UsSample:
    """Events: weeks where a persistent hidden state is high (about 30%). A signal indicator
    is that state seen 4 weeks earlier plus noise; a null indicator is unrelated."""
    rng = np.random.default_rng(seed)
    n = len(DATES)
    state = _ar1(n + 4, 0.95, rng)
    y = (state[4:] > 0.5).astype(float)
    x = state[:-4] + 0.25 * rng.normal(size=n) if signal else _ar1(n, 0.95, rng)
    pct = _pct(x)
    calm = np.ones(n, dtype=bool)
    return sc.UsSample(DATES, pct, y, calm, (pct >= 80).astype(float), 12)


def _card(**kw: object) -> sc.Card:
    base: dict[str, object] = {
        "indicator": "x", "score": "correction_risk", "tier": "A", "primary": True,
        "timing": "leading", "lookahead_risk": False,
    }  # fmt: skip
    base.update(kw)
    return sc.Card(**base)  # type: ignore[arg-type]  # test helper


WINDOWS = (
    sc.Window("1973-01", pd.Timestamp("1971-01-01"), pd.Timestamp("1975-12-31")),
    sc.Window("1987-08", pd.Timestamp("1985-08-01"), pd.Timestamp("1989-07-31")),
    sc.Window("1998-07", pd.Timestamp("1996-07-01"), pd.Timestamp("1998-11-30")),
)


def test_a_real_signal_scores_and_a_null_does_not() -> None:
    rng = np.random.default_rng(1)
    good = sc.run_card(_card(), _sample(True, 2), None, WINDOWS, FAST, rng)
    bad = sc.run_card(_card(), _sample(False, 3), None, WINDOWS, FAST, rng)
    assert good.status == bad.status == "tested"
    assert good.auc_disc > 0.75
    assert good.p_disc_us < 0.01
    assert (good.replication, good.confirm_p) == (0.0, 1.0)  # nothing is held back to replicate
    assert good.auc10 > 0.6
    assert good.bss10 > 0
    assert good.loeo_run
    assert bad.p_disc_us > 0.01
    assert bad.auc10 < good.auc10
    assert not np.isnan(good.noise_line)
    g = sc.finish([good, bad])
    raw = g["raw"].to_numpy(dtype=float)
    assert raw[0] > float(g["noise_line"].iloc[0])
    assert raw[0] > raw[1]


def test_too_few_events_is_not_scored() -> None:
    s = _sample(True, 4)
    y = np.zeros(len(DATES))
    y[100:110] = 1.0  # one spell
    card = sc.run_card(_card(), sc.UsSample(s.dates, s.x, y, s.calm, s.flag, 12), None,
                       WINDOWS, FAST, np.random.default_rng(0))  # fmt: skip
    assert card.status == "not enough events before 2000"
    out = sc.finish([card])
    assert out.loc[0, "grade"] == "U"
    assert np.isnan(out.loc[0, "accuracy"])


def _measured(p: float, **kw: object) -> sc.Card:
    defaults: dict[str, object] = dict(
        p_hurdle=p, auc10=0.70, bss10=0.10, j10=0.40, stability=1.0, replication=1.0,
        n_events=10, noise_line=30.0, confirm_p=0.001,
    )  # fmt: skip
    defaults.update(kw)
    return _card(**defaults)


def test_finish_applies_one_bh_and_each_tiers_hurdle() -> None:
    a_pass = _measured(0.001, indicator="a1")
    a_miss = _measured(0.01, indicator="a2")  # above tier A's 0.0062
    b_ok_for_a = _measured(0.003, indicator="b1", tier="B")  # below A's hurdle, above B's
    frame = sc.finish([a_pass, a_miss, b_ok_for_a]).set_index("indicator")
    assert frame.loc["a1", "hurdle"]
    assert frame.loc["a1", "grade"] == "A"
    assert frame.loc["a1", "accuracy"] == pytest.approx(100.0)
    assert not frame.loc["a2", "hurdle"]
    assert frame.loc["a2", "grade"] == "U"
    assert frame.loc["a2", "accuracy"] == pytest.approx(20.0)  # capped at 20
    assert hurdle_p("B") < 0.003 < hurdle_p("A")
    assert not frame.loc["b1", "hurdle"]
    # One family of three, whatever the tier: p x 3 / rank.
    assert frame.loc["a1", "q"] == pytest.approx(0.001 * 3)
    assert frame.loc["b1", "q"] == pytest.approx(0.003 * 3 / 2)
    assert frame.loc["a2", "q"] == pytest.approx(0.01)


def test_bh_q_counts_every_test() -> None:
    # One p of 0.001 among 200 nulls at p = 0.5: q = 0.001 * 201 > 0.10 is false here, but
    # among 200 tests at p = 0.0005 each q stays small; the count matters.
    many = [_measured(0.5, indicator=f"n{i}") for i in range(200)]
    frame = sc.finish([_measured(0.001, indicator="x"), *many]).set_index("indicator")
    assert frame.loc["x", "q"] == pytest.approx(0.001 * 201)
    assert not frame.loc["x", "hurdle"]  # q 0.201 >= 0.10


def test_every_indicator_test_is_in_one_family_and_controls_are_not() -> None:
    """Owner, 2026-12-28: the 10% holds over everything tested, so hopeless tests of another
    score, tier or timing count against a finding."""
    others = [_measured(0.5, indicator=f"n{i}") for i in range(20)]
    others += [_measured(0.5, indicator=f"b{i}", tier="B", score="bear_risk") for i in range(20)]
    speed = {"timing": "coincident", "detect_delay_weeks": 4.0, "false_detection": 0.0}
    for i in range(20):
        others.append(_measured(0.5, indicator=f"d{i}", score="recession_risk", **speed))
    mine = _measured(0.004, indicator="x", score="recession_risk")
    controls = [
        _measured(0.9, indicator="c", score="recession_risk", control="negative"),
        _measured(0.001, indicator="p", score="recession_risk", control="positive"),
    ]
    frame = sc.finish([*others, mine, *controls]).set_index("indicator")
    assert frame.loc["x", "q"] == pytest.approx(0.004 * 61)
    assert not frame.loc["x", "hurdle"]
    assert frame.loc["c", "q"] == pytest.approx(0.9)
    assert frame.loc["p", "q"] == pytest.approx(0.001)
    alone = sc.finish([mine, *controls]).set_index("indicator")
    assert alone.loc["x", "hurdle"]


def test_the_other_runs_count_in_the_family() -> None:
    cards = [_measured(0.004, indicator="x"), _measured(0.03, indicator="y")]
    frame = sc.finish(cards, [0.5] * 98).set_index("indicator")
    assert frame.loc["x", "q"] == pytest.approx(0.004 * 100)
    assert len(frame) == 2  # they are counted, not reported
    # Small p values elsewhere loosen the bar, as Benjamini-Hochberg does.
    helped = sc.finish(cards, [0.0001] * 98).set_index("indicator")
    assert helped.loc["x", "q"] == pytest.approx(0.004 * 100 / 99)
    # Untested cards and controls take no place in it.
    extra = [_card(status="not enough events before 2000", indicator="u"),
             _measured(0.9, indicator="c", control="negative")]  # fmt: skip
    again = sc.finish([*extra, *cards], [0.5] * 98).set_index("indicator")
    assert again.loc["x", "q"] == pytest.approx(0.004 * 100)
    assert np.isnan(again.loc["u", "q"])


def test_coincident_is_the_same_as_graded_on_detection_speed() -> None:
    specs = load_indicators()
    detectors = {i for i, s in specs.items() if s.timing == "coincident"}
    assert detectors == {
        i for i, s in specs.items() if s.primary_target.statistic == "detection_speed"
    }
    assert len(detectors) == 6
    assert all(set(specs[i].feeds) == {"recession_risk"} for i in detectors)


def _early_signal() -> sc.UsSample:
    """A feature that follows its events in 1950-1969 and 1990-1999 and is noise in between."""
    good, bad = _sample(True, 2), _sample(False, 3)
    between = np.asarray((DATES.year >= 1970) & (DATES.year <= 1989))
    x = np.where(between, bad.x, good.x)
    return sc.UsSample(DATES, x, good.y, good.calm, (x >= 80).astype(float), 12)


def test_the_test_covers_every_year_from_1950_to_1999() -> None:
    s = _early_signal()
    card = sc.run_card(_card(), s, None, WINDOWS, FAST, np.random.default_rng(1))
    assert card.auc_disc == pytest.approx(auc(s.y, s.x))
    assert card.p_disc_us < 0.05
    assert card.n_events_disc > card.n_events > 0  # skill and event count stay on 1970-1999
    assert card.loeo_worst == max(  # the 1998 decline now counts
        ("1973-01", "1987-08", "1998-07"), key=lambda n: _p_without(s, n)
    )


def _p_without(s: sc.UsSample, name: str) -> float:
    w = next(w for w in WINDOWS if w.name == name)
    keep = ~np.asarray((w.start <= DATES) & (w.end >= DATES))
    whole = np.ones(len(DATES), dtype=bool)
    return sc.m3_windows(s, whole, [keep], FAST, np.random.default_rng(1))[0][1]


def test_no_training_card_is_graded_above_c() -> None:
    # A perfect card has nothing that replicates it before the holdout (repair 4).
    card = _card(p_hurdle=0.0001, auc10=0.9, bss10=0.3, j10=0.6, stability=1.0, n_events=20,
                 noise_line=10.0)  # fmt: skip
    frame = sc.finish([card])
    assert frame.loc[0, "accuracy"] == pytest.approx(90.0)
    assert frame.loc[0, "grade"] == "C"


def test_lookahead_risk_caps_at_b_and_gates_apply() -> None:
    frame = sc.finish([
        _measured(0.001, indicator="ebp", lookahead_risk=True),
        _measured(0.001, indicator="one", rests_on_one_episode=True),
        _measured(0.001, indicator="noisy", noise_line=101.0),
    ]).set_index("indicator")  # fmt: skip
    assert frame.loc["ebp", "grade"] == "B"
    assert "look-ahead" in str(frame.loc["ebp", "gates"])
    assert frame.loc["one", "accuracy"] == pytest.approx(49.0)
    assert frame.loc["one", "grade"] == "C"
    assert frame.loc["noisy", "grade"] == "U"


def test_mirror_fill_keeps_the_observed_run_and_fills_both_ends() -> None:
    col = np.array([np.nan, np.nan, np.nan, 1.0, 2.0, np.nan, 4.0, np.nan])
    out = sc._mirror_fill(col)
    assert not np.isnan(out).any()
    np.testing.assert_array_equal(out[3:7], [1.0, 2.0, 2.0, 4.0])  # inner gap carried forward
    # Reflection backwards from the start: 2, 2, 4 (the run read backwards from its 2nd value).
    np.testing.assert_array_equal(out[:3], [4.0, 2.0, 2.0])
    assert out[7] == 2.0  # reflection forwards, around the last value: run[-2]


def test_filled_columns_keep_the_correlation_with_the_other_columns() -> None:
    rng = np.random.default_rng(0)
    common = np.cumsum(rng.normal(size=600)) / 10
    truth = common[:, None] * [1.0, 2.0, -1.0] + rng.normal(0, 0.05, (600, 3)) + [0.0, 5.0, 1.0]
    x = truth.copy()
    x[:240, 1] = np.nan
    x[:400, 2] = np.nan
    x[450, 2] = np.nan  # an inner gap
    out = sc.fill_columns(x)
    known = ~np.isnan(x)
    np.testing.assert_array_equal(out[known], x[known])
    assert not np.isnan(out).any()
    for j, first in ((1, 240), (2, 400)):
        # The filled months follow the common movement, as the true ones did.
        assert abs(np.corrcoef(out[:first, j], truth[:first, j])[0, 1]) > 0.8
        old = sc._mirror_fill(x[:, j])[:first]
        assert np.corrcoef(old, truth[:first, j])[0, 1] < 0.8
    # The order of the columns does not matter to a column's own filling.
    np.testing.assert_allclose(sc.fill_columns(x[:, [2, 0, 1]]), out[:, [2, 0, 1]])


def test_filled_columns_without_anything_to_learn_from_are_mirrored() -> None:
    col = np.array([np.nan, np.nan, 1.0, 3.0, 2.0, 4.0])
    np.testing.assert_array_equal(sc.fill_columns(col[:, None])[:, 0], sc._mirror_fill(col))
    flat = np.full(6, 7.0)
    np.testing.assert_array_equal(sc.fill_columns(np.c_[flat, col])[:, 1], sc._mirror_fill(col))
    # A constant column stays exactly constant: its AUC must stay exactly 0.5.
    constant = np.array([np.nan, np.nan, 0.1, 0.1, 0.1, 0.1])
    moving = np.arange(6.0) ** 2
    assert np.unique(sc.fill_columns(np.c_[moving, constant])[:, 1]).tolist() == [0.1]
    with pytest.raises(DataError, match="empty column"):
        sc.fill_columns(np.c_[moving, np.full(6, np.nan)])


def test_detection_delay_and_false_detections() -> None:
    n = 120
    dates = pd.date_range("1970-01-02", periods=n, freq="W-FRI")
    in_event = np.zeros(n, bool)
    in_event[20:40] = True
    in_event[80:90] = True
    starts = in_event & ~np.r_[False, in_event[:-1]]
    flag = np.zeros(n)
    flag[24:35] = 1.0  # 4 weeks after the first start
    flag[60:62] = 1.0  # a false detection
    flag[86:88] = 1.0  # the second event, 6 weeks after its start
    s = sc.UsSample(dates, np.zeros(n), np.zeros(n), np.ones(n, bool), flag, 12, "coincident",
                    in_event, starts)  # fmt: skip
    delay, false = sc.detection(s, np.ones(n, bool))
    assert delay == pytest.approx(5.0)  # median of 4 and 6
    assert false == pytest.approx(1 / 3)  # one of three spells has no event week
    # An event never flagged within a year counts as 52 weeks.
    flag[86:88] = 0.0
    delay2, _ = sc.detection(s, np.ones(n, bool))
    assert delay2 == pytest.approx(np.median([4.0, 52.0]))
    assert sc.detection_quality(13.0, 0.5) == pytest.approx(0.25)


def test_a_recession_before_the_first_reading_is_not_a_missed_one() -> None:
    n = 120
    in_event = np.zeros(n, bool)
    in_event[20:40] = in_event[80:90] = True
    starts = in_event & ~np.r_[False, in_event[:-1]]
    flag = np.full(n, np.nan)
    flag[50:] = 0.0
    flag[83:95] = 1.0
    dates = pd.date_range("1970-01-02", periods=n, freq="W-FRI")
    s = sc.UsSample(dates, flag, np.zeros(n), np.ones(n, bool), flag, 12, "coincident",
                    in_event, starts)  # fmt: skip
    every = np.ones(n, bool)
    assert sc.detection(s, every) == (3.0, 0.0)  # it was 27.5: the first one counted as 52
    flag[78:81] = np.nan  # a gap once it has begun reading is no excuse
    assert sc.detection(s, every)[0] == 3.0


def _recession_common() -> scs.Common:
    """Shared inputs with six made-up recessions of 40 weeks and both recession labels."""
    n = len(DATES)
    rec = np.zeros(n, bool)
    leading, detection = np.zeros(n), np.zeros(n)
    for at in (300, 700, 1100, 1500, 1900, 2300):
        rec[at : at + 40] = True
        leading[at - 52 : at], leading[at : at + 40] = 1.0, np.nan
        detection[at : at + 26], detection[at + 26 : at + 92] = 1.0, np.nan
    every = np.ones(n, bool)
    return scs.Common(
        [d.date() for d in DATES],
        pd.DataFrame({"recession_risk": leading, scs.DETECTION: detection}, index=DATES),
        pd.DataFrame({"recession_risk": ~rec, scs.DETECTION: every}, index=DATES),
        rec, rec & ~np.r_[False, rec[:-1]], (), [], pd.Series(dtype="float64"),
    )  # fmt: skip


def test_a_coincident_indicator_is_tested_on_detection_from_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A perfect detector, two weeks late, says nothing about the year before: it fails the
    leading label and passes on detection."""
    common = _recession_common()
    noise = np.random.default_rng(5).normal(0, 0.1, len(DATES))
    value = pd.Series(np.roll(common.in_recession, 2) + noise, index=DATES)
    pct = pd.Series(_pct(value.to_numpy()), index=DATES)
    f = SimpleNamespace(value=value, pct=pct, tested=pct, path="once")
    monkeypatch.setattr(scs, "weekly_feature", lambda *_: f)
    specs = load_indicators()
    args = (load_international(), load_markets())
    cards = {}
    for i in ("sahm", "ebp"):  # the same readings, coincident and leading
        spec = specs[i].model_copy(update={"feeds": {"recession_risk": 1}})
        s = scs.prepare(None, common, spec, *args).samples["recession_risk"]  # type: ignore[arg-type]
        label = scs.DETECTION if i == "sahm" else "recession_risk"
        np.testing.assert_array_equal(s.y, common.labels[label])
        np.testing.assert_array_equal(s.calm, common.calm[label])
        card = _card(indicator=i, score="recession_risk", timing=s.timing)
        cards[i] = sc.run_card(card, s, None, (), FAST, np.random.default_rng(6))
    assert cards["sahm"].auc_disc > 0.9
    assert cards["sahm"].p_hurdle <= hurdle_p("A")
    assert cards["sahm"].detect_delay_weeks == pytest.approx(2.0)
    assert cards["sahm"].hit_rate > 0.9
    assert not np.isnan(cards["sahm"].noise_line)
    assert cards["ebp"].p_hurdle > 0.2
    wrong = specs["sahm"].model_copy(update={"feeds": {"bear_risk": 1}})
    with pytest.raises(ConfigError, match="detection label"):
        scs.prepare(None, common, wrong, *args)  # type: ignore[arg-type]


def test_loeo_reports_the_worst_window_and_skips_windows_outside_scope() -> None:
    dates = pd.date_range("1970-01-02", "1999-12-31", freq="W-FRI")
    scope = np.asarray(dates.year <= 1989)
    calls: list[int] = []

    first_1987 = int(np.flatnonzero(dates >= pd.Timestamp("1987-01-01"))[0])

    def test(keeps: list[np.ndarray], names: list[str]) -> list[float]:
        calls.extend(int((~k).sum()) for k in keeps)
        return [0.2 if not k[first_1987] else 0.01 for k in keeps]

    rests, worst, p = sc.loeo(test, dates, WINDOWS, scope)
    assert rests
    assert worst == "1987-08"
    assert p == 0.2
    assert len(calls) == 2  # the 1998 window misses 1970-1989


def test_flag_uses_the_yaml_threshold_only_in_the_scores_direction() -> None:
    specs = load_indicators()
    trend = specs["spx_trend"]  # threshold: below the 200-day average (above: false)
    value = pd.Series([-0.05, 0.02, np.nan, -0.01])
    pct = pd.Series([10.0, 60.0, np.nan, 95.0])
    # Correction Risk sign -1 matches "below": the threshold flag.
    np.testing.assert_array_equal(flag_from(trend, -1, value, pct), [1.0, 0.0, np.nan, 1.0])
    # Rebound sign +1 is the other way: oriented percentile >= 80.
    np.testing.assert_array_equal(flag_from(trend, 1, value, pct), [0.0, 0.0, np.nan, 1.0])


def test_pooled_p_finds_a_shared_signal() -> None:
    rng = np.random.default_rng(5)
    months = pd.date_range("1970-01-01", periods=360, freq="MS")
    xs, ys = [], []
    for _ in range(4):
        state = _ar1(362, 0.8, rng)
        ys.append((state[2:] > 0.6).astype(float))
        xs.append(_pct(state[:-2] + 0.3 * rng.normal(size=360)))
    x, y = np.column_stack(xs), np.column_stack(ys)
    masks = np.ones_like(y, dtype=bool)
    masks[240:, 0] = False  # a sample that stops early
    masks[:120, 3] = False  # a late starter
    pool = sc.Pool(("US", "AA", "BB", "CC"), months, x, y, masks)
    auc_p, p = sc.pooled_p(pool, masks, FAST, rng)
    assert auc_p > 0.7
    assert p < 0.01
    null = sc.Pool(pool.codes, months, np.column_stack([_pct(_ar1(360, 0.8, rng))
                                                         for _ in range(4)]), y, masks)  # fmt: skip
    assert sc.pooled_p(null, masks, FAST, rng)[1] > 0.01


def test_the_pooled_test_and_the_sector_noise_line_use_the_filled_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the surrogates are made from: a late sample follows the others before it starts."""
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(size=(300, 3)), axis=0) + np.cumsum(rng.normal(size=300))[:, None]
    x[:150, 1] = np.nan
    y = (rng.random((300, 3)) < 0.3).astype("float64")
    days = pd.date_range("1970-01-02", periods=300, freq="W-FRI")
    seen = []

    def watched(filled: np.ndarray, reps: int, *_: object, **__: object) -> np.ndarray:
        seen.append(filled)
        return np.repeat(filled[None], reps, axis=0)

    monkeypatch.setattr(sc, "iaaft", watched)
    monkeypatch.setattr(pn, "iaaft", watched)
    pool = sc.Pool(("US", "AA", "BB"), days, x, y, ~np.isnan(x))
    next(sc._pool_draws(pool, FAST, rng))
    flag = np.where(np.isnan(x), np.nan, 0.0)
    panel = pn.Panel(pool.codes, days, x, y, y == 0, flag, 12, ((), (), ()))
    next(iter(pn._noise_panels(panel, FAST, rng)))
    assert len(seen) == 2
    for filled in seen:
        np.testing.assert_array_equal(filled, sc.fill_columns(x))


def test_the_pool_holds_every_sample_from_1950_to_1999(monkeypatch: pytest.MonkeyPatch) -> None:
    """The US counts in the 1950s and 1990s, a market from its own first month (repair 4)."""
    grid = [d.date() for d in DATES]
    ends = [d for i, d in enumerate(grid) if i + 1 == len(grid) or grid[i + 1].month != d.month]
    idx = pd.DatetimeIndex(ends)
    pct = pd.Series(np.linspace(0, 100, len(ends)), index=idx)
    late = pct.where(idx >= pd.Timestamp("1960-01-01"))
    share = pd.Series(100.0, index=pd.date_range("1958-01-01", "2002-12-01", freq="MS"))
    monkeypatch.setattr(scs, "weekly_feature", lambda *_: SimpleNamespace(tested=late))
    monkeypatch.setattr(scs, "asof", lambda *_: pd.DataFrame({"value": share}))
    common = SimpleNamespace(month_ends=ends, us_crs_monthly=pd.Series(0.0, index=idx))
    us = load_indicators()["curve_10y3m"]
    intl = load_international()
    pool = scs.build_pool(None, common, us, pct, intl, load_markets())  # type: ignore[arg-type]
    assert pool.codes[1:] == tuple(intl.indicators[us.id].markets)
    assert pool.masks[:, 0].all()
    assert (idx[0].year, idx[-1].year) == (1950, 1999)
    for j in range(1, len(pool.codes)):
        assert list(idx[pool.masks[:, j]]) == [d for d in idx if d.year >= 1960]


def test_a_pool_makes_the_pooled_p_the_hurdle() -> None:
    rng = np.random.default_rng(6)
    s = _sample(True, 7)
    months = pd.date_range("1970-01-01", periods=360, freq="MS")
    ends = [DATES[DATES.to_period("M") == m.to_period("M")][-1] for m in months]
    pos = DATES.get_indexer(pd.DatetimeIndex(ends))
    x = np.column_stack([s.x[pos], _pct(_ar1(360, 0.8, rng))])
    y = np.column_stack([s.y[pos], (rng.random(360) < 0.3).astype(float)])
    masks = np.ones_like(y, dtype=bool)
    masks[240:, 0] = False
    pool = sc.Pool(("US", "AA"), months, x, y, masks)
    card = sc.run_card(_card(), s, pool, WINDOWS, FAST, rng)
    assert card.pooled
    assert card.p_hurdle == card.p_pooled
    assert card.p_hurdle != card.p_disc_us
    assert set(card.market_aucs) == {"AA"}


def test_frozen_settings_come_from_the_frozen_hurdles_file(tmp_path: Path) -> None:
    # The scorecards must run at the Monte Carlo sizes M7 froze (config/hurdles.yaml).
    settings, by_tier = frozen_settings()
    frozen = yaml.safe_load(Path("config/hurdles.yaml").read_text(encoding="utf-8"))
    assert by_tier == {k: int(v) for k, v in frozen["surrogates"].items()}
    assert settings.boot_reps == frozen["bootstrap_reps"]
    assert by_tier["A"] >= 10_000
    unfrozen = tmp_path / "h.yaml"
    unfrozen.write_text("frozen: false\nsurrogates: {A: 10}\nbootstrap_reps: 5\n", "utf-8")
    with pytest.raises(ConfigError, match="not frozen"):
        frozen_settings(unfrozen)
    broken = tmp_path / "b.yaml"
    broken.write_text("frozen: true\nbootstrap_reps: 5\n", "utf-8")
    with pytest.raises(ConfigError):
        frozen_settings(broken)


def test_run_all_needs_a_frozen_count_for_every_tier() -> None:
    spec = load_indicators()["cape"]
    prepared = Prepared(spec=spec, samples={}, pool=None, path="test")
    common = SimpleNamespace(windows=())
    with pytest.raises(ConfigError, match="tier A"):
        run_all({"cape": prepared}, {"cape": spec}, common, FAST, 1, 1, {"B": 10})  # type: ignore[arg-type]


def test_a_short_discovery_sample_skips_m2_instead_of_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sc, "DISCOVERY_YEARS", (1950, 1989))
    # An indicator starting in 1986 has about 200 discovery weeks: fewer than M2's two
    # 104-week minimum shifts, so M2 is not run (p_m2 n/a) and the card is still measured.
    s = _sample(True, 3)
    x = s.x.copy()
    x[pd.Timestamp("1986-02-01") > DATES] = np.nan
    short = sc.UsSample(DATES, x, s.y, s.calm, np.where(np.isnan(x), np.nan, s.flag), 12)
    card = sc.run_card(_card(), short, None, WINDOWS, FAST, np.random.default_rng(1))
    assert card.status == "tested"
    assert np.isnan(card.p_m2)
    assert not np.isnan(card.p_hurdle)
    full = sc.run_card(_card(), s, None, WINDOWS, FAST, np.random.default_rng(1))
    assert not np.isnan(full.p_m2)  # a full sample still gets M2


def test_a_card_that_cannot_be_scored_is_listed_not_fatal() -> None:
    s = _sample(True, 4)
    bad = sc.UsSample(DATES, s.x, s.y, s.calm, s.flag, 12, timing="coincident")  # no events
    job = Job(_card(control="negative"), bad, None, WINDOWS, FAST, 1)
    out = _run_one(job)
    assert out.status.startswith("could not be scored:")
    assert out.control == "negative"
    assert np.isnan(out.auc_train)  # nothing half-measured is kept


def _jobs() -> list[Job]:
    return [Job(_card(indicator=f"x{i}"), _sample(i % 2 == 0, 10 + i), None, WINDOWS, FAST, i)
            for i in range(3)]  # fmt: skip


def test_an_interrupted_run_resumes_with_identical_cards(tmp_path: Path) -> None:
    # A run that stops part way (memory, power) must not lose finished tests, and a resumed
    # run must give exactly the cards a clean run gives.
    jobs = _jobs()
    clean = run_jobs(jobs, 2)
    ckpt = tmp_path / "ckpt"
    run_jobs(jobs[:2], 2, ckpt)  # "interrupted" after two tests
    assert len(list(ckpt.glob("*.pkl"))) == 2
    assert not list(ckpt.glob("*.tmp"))
    resumed = run_jobs(jobs, 2, ckpt)
    assert [c.indicator for c in resumed] == ["x0", "x1", "x2"]  # job order kept
    for a, b in zip(clean, resumed, strict=True):
        assert a.auc_train == b.auc_train
        assert a.p_hurdle == b.p_hurdle
        assert a.status == b.status


def test_a_saved_card_is_used_only_for_identical_inputs(tmp_path: Path) -> None:
    jobs = _jobs()
    run_jobs(jobs[:1], 1, tmp_path)
    # Reused: a marker written into the saved card comes back without re-running.
    (saved,) = tmp_path.glob("*.pkl")
    card = pickle.loads(saved.read_bytes())  # noqa: S301  # test reads its own file
    card.status = "from disk"
    saved.write_bytes(pickle.dumps(card))
    assert run_jobs(jobs[:1], 1, tmp_path)[0].status == "from disk"
    # Not reused when anything the result depends on changes: seed, settings, data, card.
    j = jobs[0]
    x = j.sample.x.copy()
    x[100] += 1.0
    changed = [
        replace(j, seed=j.seed + 1),
        replace(j, settings=replace(FAST, boot_reps=FAST.boot_reps + 1)),
        replace(j, sample=replace(j.sample, x=x)),
        replace(j, card=_card(indicator="x0", score="bear_risk")),
    ]
    for c in changed:
        assert job_key(c) != job_key(j)
        assert run_jobs([c], 1, tmp_path)[0].status != "from disk"
    # Equal inputs built separately share a key.
    assert job_key(_jobs()[0]) == job_key(j)


def _fails_on_x1(job: Job) -> sc.Card:
    if job.card.indicator == "x1":
        raise ValueError("boom")
    return _run_one(job)


def test_a_failing_test_does_not_discard_the_others(tmp_path: Path) -> None:
    """Regression (step-4 run, 2026-12-03): one test's crash used to stop the run and lose
    every test still running. The others must finish and be saved, then the run fails loudly."""
    jobs = _jobs()
    with pytest.raises(DataError, match=r"1 tests failed: job 1: ValueError\('boom'\)"):
        run_jobs(jobs, 2, tmp_path, runner=_fails_on_x1)
    saved = {p.stem for p in tmp_path.glob("*.pkl")}
    assert saved == {job_key(jobs[0]), job_key(jobs[2])}


def test_a_corrupt_saved_file_fails_loudly(tmp_path: Path) -> None:
    j = _jobs()[0]
    (tmp_path / f"{job_key(j)}.pkl").write_bytes(pickle.dumps({"not": "a card"}))
    with pytest.raises(DataError, match="not a saved scorecard"):
        run_jobs([j], 1, tmp_path)
