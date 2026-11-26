"""Graveyard and phase-2 gate reports (phase 2 step 6; spec/10 §10b.10(f), CLAUDE.md §13)."""

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from second_derivative.backtest import graveyard_report as gy
from second_derivative.backtest import phase2_gate_report as p2
from second_derivative.indicators.registry import load_indicators
from second_derivative.scores.config import load_categories, load_scores

# ---- graveyard


def spec(tier: str = "A", primary: str = "correction_risk", name: str = "x") -> Any:
    """A stand-in for IndicatorSpec with the fields the graveyard reads."""
    return SimpleNamespace(name=name, tier=tier, hypothesis=f"hyp {name}",
                           primary_target=SimpleNamespace(score=primary))  # fmt: skip


def row(ind: str, score: str, grade: str = "U", status: str = "tested", gates: str = "",
        control: str = "", hurdle: bool = False, accuracy: float = 10.0,
        events: int = 9) -> dict[str, Any]:  # fmt: skip
    return {"indicator": ind, "score": score, "tier": "A", "status": status,
            "control": control, "grade": grade, "gates": gates, "hurdle": hurdle,
            "accuracy": accuracy, "n_events": events, "auc_train": 0.61,
            "p_hurdle": 0.2}  # fmt: skip


def frame(*rows: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def by_id(lines: list[gy.Line]) -> dict[str, gy.Line]:
    return {x.indicator: x for x in lines}


def test_kept_means_a_grade_on_any_score_and_shows_that_test() -> None:
    f = frame(
        row("k", "correction_risk", "U", gates="no evidence of skill"),
        row("k", "rebound", "A", hurdle=True, accuracy=72.0, events=15),
        row("k", "bottoming", "C", hurdle=True, accuracy=30.0),
    )
    k = by_id(gy.lines(f, {"k": spec()}))["k"]
    assert k.verdict == "kept"
    assert (k.score, k.grade, k.events, k.accuracy) == ("rebound", "A", 15, 72.0)
    assert k.reason == ""
    assert k.others == "Correction Risk U, Bottoming C"


def test_rejected_shows_its_primary_target_and_first_failed_gate() -> None:
    f = frame(
        row("r", "bear_risk", gates="indistinguishable from noise"),
        row("r", "correction_risk",
            gates="no evidence of skill; indistinguishable from noise; rests on one episode"),
        row("q", "correction_risk", gates="rests on one episode"),
        row("z", "correction_risk", gates=""),
    )  # fmt: skip
    ls = by_id(gy.lines(f, {"r": spec(), "q": spec(), "z": spec()}))
    assert ls["r"].verdict == "rejected"
    assert ls["r"].score == "correction_risk"  # primary, not the first row
    assert ls["r"].reason == "No better than chance at its tier's bar"
    assert ls["r"].detail == "AUC 0.61, discovery p 0.200"
    assert ls["r"].others == "Bear Risk U"
    assert ls["q"].reason == "Rested on one past episode"
    assert ls["z"].reason == gy.LOW_SCORE  # grade U without a failed gate: score below 25


def test_rejected_falls_back_to_a_tested_score_when_the_primary_was_not_tested() -> None:
    f = frame(
        row("r", "correction_risk", status="not enough events before 2000"),
        row("r", "bear_risk", gates="indistinguishable from noise"),
    )
    r = by_id(gy.lines(f, {"r": spec()}))["r"]
    assert r.verdict == "rejected"
    assert (r.score, r.reason) == ("bear_risk", "Accuracy Score below the noise line")


def test_not_tested_gives_the_reason_and_yamls_missing_from_the_run_are_listed() -> None:
    f = frame(row("n", "correction_risk", status="paid data: not licensed", grade="U"))
    ls = by_id(gy.lines(f, {"n": spec(), "new": spec()}))
    assert ls["n"].verdict == "not tested"
    assert ls["n"].reason == "paid data: not licensed"
    assert ls["n"].grade == "-"
    assert math.isnan(ls["n"].accuracy)
    assert (ls["new"].verdict, ls["new"].reason) == ("not tested", gy.NOT_IN_RUN)


def test_controls_never_appear_among_the_indicators() -> None:
    f = frame(
        row("super_bowl", "correction_risk", control="negative"),
        row("i", "correction_risk", "A", hurdle=True, control="positive"),  # a control row
    )
    ls = gy.lines(f, {"super_bowl": spec(tier="N"), "i": spec()})
    assert [x.indicator for x in ls] == ["i"]
    assert ls[0].verdict == "not tested"  # its only row is a control's


def test_tier_counts_and_the_false_discovery_bound() -> None:
    f = frame(
        row("a", "correction_risk", "A", hurdle=True),
        row("a", "bear_risk", "U", hurdle=True),
        row("b", "correction_risk", "U"),
        row("c", "correction_risk", status="no data"),
        row("d", "correction_risk", "U"),
        row("p", "correction_risk", "U", hurdle=True, control="negative"),
    )
    specs = {"a": spec("B"), "b": spec("B"), "c": spec("B"), "d": spec("C")}
    tiers = {t.tier: t for t in gy.tier_counts(gy.lines(f, specs), f)}
    assert list(tiers) == ["B", "C"]
    b = tiers["B"]
    assert (b.registered, b.kept, b.rejected, b.not_tested) == (3, 1, 1, 1)
    assert (b.tests, b.passed_hurdle) == (3, 2)  # the control's pass is not counted
    assert b.expected_false == pytest.approx(0.2)
    assert tiers["C"].passed_hurdle == 0


def test_controls_must_do_what_they_are_for() -> None:
    f = frame(
        row("neg_ok", "correction_risk", control="negative"),
        row("neg_bad", "correction_risk", control="negative"),
        row("neg_bad", "bear_risk", control="negative", hurdle=True),
        row("pos_ok", "correction_risk", control="positive", hurdle=True),
        row("pos_bad", "correction_risk", control="positive", hurdle=True),
        row("pos_bad", "bear_risk", control="positive"),
        row("skip", "correction_risk", control="negative", status="too few events"),
        row("ind", "correction_risk"),
    )
    cl = {c.indicator: c for c in gy.control_lines(f)}
    assert set(cl) == {"neg_ok", "neg_bad", "pos_ok", "pos_bad"}
    assert cl["neg_ok"].ok
    assert cl["pos_ok"].ok
    assert not cl["neg_bad"].ok
    assert not cl["pos_bad"].ok
    assert (cl["pos_ok"].must, cl["neg_ok"].must) == ("pass", "fail")
    assert cl["pos_bad"].tests == 2
    assert cl["pos_bad"].passed == 1


def test_a_positive_control_with_no_test_is_not_counted_as_passing() -> None:
    assert not gy.ControlLine("p", "positive control", "pass", 0, 0).ok


def test_waiting_counts_only_market_candidates_without_a_yaml() -> None:
    reg = pd.DataFrame({
        "id": ["a", "b", "c", "s", "pl"],
        "section": ["8.4", "8.4", "8.1", "9b", "8.4"],
        "build_wave": ["wave 2", "wave 2", "phase 2", "phase 3b", "control (every run)"],
    })  # fmt: skip
    w = gy.waiting(reg, {"c": spec()})
    assert w.to_dict() == {"wave 2": 2}


def test_reading_the_csv_keeps_empty_text_cells_as_empty_strings(tmp_path: Path) -> None:
    p = tmp_path / "cards.csv"
    frame(row("a", "correction_risk"), row("b", "correction_risk", control="negative")).to_csv(
        p, index=False
    )
    f = gy.read_scorecards(p)
    assert f.control.tolist() == ["", "negative"]
    assert f.gates.tolist() == ["", ""]


def test_report_lists_each_rejection_with_its_hypothesis_and_flags_a_failed_control() -> None:
    f = frame(
        row("r", "correction_risk", gates="no evidence of skill"),
        row("k", "rebound", "A", hurdle=True),
        row("neg", "correction_risk", control="negative", hurdle=True),
    )
    ls = gy.lines(f, {"r": spec(name="rname"), "k": spec(primary="rebound")})
    text = gy.build_report(ls, gy.tier_counts(ls, f), gy.control_lines(f), 3,
                           pd.Series({"wave 2": 4}), "src",
                           datetime(2026, 11, 26, tzinfo=UTC))  # fmt: skip
    assert "| `r` rname | hyp rname | Published research | Correction Risk |" in text
    assert "No better than chance" in text
    assert "| Kept | 1 |" in text
    assert "| Rejected | 1 |" in text
    assert "| `neg` | " in text
    assert "| **no** |" in text
    assert "0 of 1 failed as they must" in text
    assert "3 control tests could not run" in text
    assert "| wave 2 | 4 |" in text


def test_the_real_scorecards_give_a_complete_graveyard() -> None:
    """Every pre-registered non-control YAML gets exactly one line; the kept ones are exactly
    the indicators with a grade in the scorecards."""
    specs = load_indicators()
    f = gy.read_scorecards(Path("reports/scorecards_v2.csv"))
    ls = gy.lines(f, specs)
    assert len(ls) == sum(s.tier != "N" for s in specs.values())
    graded = set(f[(f.control == "") & (f.status == "tested") & (f.grade != "U")].indicator)
    assert {x.indicator for x in ls if x.verdict == "kept"} == graded
    assert all(c.ok for c in gy.control_lines(f))


# ---- phase-2 gate


def runs(days: dict[date, list[tuple[str, str]]]) -> pd.DataFrame:
    rows = [{"day": d, "job": j, "status": s, "run_id": f"{d}{j}", "datasets": 1,
             "rows_written": 0, "alert": "none"}
            for d, v in sorted(days.items()) for j, s in v]  # fmt: skip
    return pd.DataFrame(rows)


def green_days(start: date, n: int) -> dict[date, list[tuple[str, str]]]:
    out: dict[date, list[tuple[str, str]]] = {}
    for i in range(n):
        d = start + timedelta(days=i)
        if d.weekday() < 5:
            out[d] = [("daily", "green")]
        elif d.weekday() == 5:
            out[d] = [("weekly", "green")]
    return out


FIRST = date(2026, 11, 26)  # a Thursday: the first run


def test_health_with_no_runs_is_not_met() -> None:
    c, v = p2.health_check(pd.DataFrame(), None)
    assert not c.met
    assert v is None


def test_fourteen_green_days_meet_the_health_part() -> None:
    c, v = p2.health_check(runs(green_days(FIRST, 14)), None)
    assert c.met, c.detail
    assert v is not None
    assert v.end == FIRST + timedelta(days=13)


def test_too_few_days_say_when_the_gate_can_first_pass() -> None:
    c, _ = p2.health_check(runs(green_days(FIRST, 5)), None)
    assert not c.met
    assert "earliest window that can be green ends 2026-12-09" in c.detail
    assert "last red run" not in c.detail


def test_a_red_run_moves_the_earliest_window_past_it() -> None:
    days = green_days(FIRST, 20)
    days[date(2026, 11, 30)] = [("daily", "red"), ("daily", "green")]
    c, v = p2.health_check(runs(days), date(2026, 12, 9))
    assert not c.met
    assert v is not None
    assert "last red run was on 2026-11-30" in c.detail
    assert "ends 2026-12-14" in c.detail
    # ...and the window after it is green.
    assert p2.health_check(runs(days), date(2026, 12, 14))[0].met


def test_a_red_run_after_the_window_does_not_count_against_it() -> None:
    days = green_days(FIRST, 20)
    days[date(2026, 12, 14)] = [("daily", "red")]
    assert p2.health_check(runs(days), date(2026, 12, 9))[0].met


def test_every_score_is_checked_and_the_real_config_meets_the_score_part() -> None:
    specs = load_indicators()
    checks = p2.score_checks(load_scores(specs, load_categories()))
    assert len(checks) == 5
    assert all(c.met for c in checks)


def test_a_probability_display_would_need_its_record() -> None:
    cfg: Any = SimpleNamespace(**{s: SimpleNamespace(display="percentile") for s in p2.EVIDENCE})
    cfg.rebound = SimpleNamespace(display="probability")
    checks = p2.score_checks(cfg)
    assert [c.met for c in checks] == [True, True, True, True, False]
    assert "reports/scores_v1.md" in checks[-1].detail


def test_the_report_is_met_only_when_every_part_is() -> None:
    r = runs(green_days(FIRST, 14))
    health, v = p2.health_check(r, None)
    ok = [health, p2.Check("Graveyard report produced", True, "x")]
    now = datetime(2026, 12, 9, tzinfo=UTC)
    assert "## Result: MET" in p2.build_report(ok, v, r, now)
    bad = [*ok, p2.Check("something", False, "why")]
    text = p2.build_report(bad, v, r, now)
    assert "## Result: NOT MET" in text
    assert "| something | **no** | why |" in text
    assert "| 2026-12-05 | weekly | green |" in text  # the window's runs are listed


def test_grade_c_alone_keeps_an_indicator() -> None:
    f = frame(row("c", "correction_risk", "C", hurdle=True, accuracy=30.0))
    assert gy.lines(f, {"c": spec()})[0].verdict == "kept"


def test_control_rows_sharing_an_indicator_id_stay_out_of_the_tier_counts() -> None:
    f = frame(
        row("a", "correction_risk", "U"),
        row("a", "recession_risk", "U", hurdle=True, control="negative"),
    )
    (t,) = gy.tier_counts(gy.lines(f, {"a": spec()}), f)
    assert (t.tests, t.passed_hurdle) == (1, 0)


def test_a_red_run_after_the_window_is_not_named_as_the_last_red_run() -> None:
    days = green_days(FIRST, 5)
    days[date(2026, 12, 14)] = [("daily", "red")]
    c, _ = p2.health_check(runs(days), date(2026, 11, 30))
    assert not c.met
    assert "last red run" not in c.detail
    assert "ends 2026-12-09" in c.detail
