"""`sd holdout-run` and the holdout components (phase 4 steps 2 and 4)."""

import subprocess
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from second_derivative import cli
from second_derivative.analog import gate as gt
from second_derivative.backtest import baselines as bl
from second_derivative.backtest import holdout_run as hr
from second_derivative.backtest import portfolio_gate as pg
from second_derivative.backtest import scores_report as sr
from second_derivative.backtest.window import DRY_RUN, holdout
from second_derivative.volatility import gate as vg


def test_the_real_run_refuses_without_the_frozen_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.txt").write_text("a\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)  # noqa: S603
    subprocess.run([*git, "add", "-A"], check=True)  # noqa: S603
    subprocess.run([*git, "commit", "-q", "-m", "x", "--no-gpg-sign"], check=True)  # noqa: S603
    monkeypatch.chdir(repo)
    monkeypatch.setattr(cli, "_holdout_component", lambda *a: pytest.fail("computed"))
    assert cli.main(["holdout-run"]) == 1
    assert "no tag frozen-v1" in capsys.readouterr().out
    assert not (repo / "reports").exists()


def test_the_dry_run_never_opens_the_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    seen = []

    def fake(
        component: str,
        window: object,
        workers: int,
        command: str,
        dry_run: bool = False,
        scratch: object = None,
    ) -> str:
        seen.append((component, window, command))
        return "# fake\n"

    monkeypatch.setattr(cli, "_holdout_component", fake)
    monkeypatch.setattr(
        "second_derivative.backtest.holdout.open_holdout", lambda *a, **k: pytest.fail("opened")
    )
    assert cli.main(["holdout-run", "--dry-run"]) == 0
    assert seen == [(c, DRY_RUN, "uv run sd holdout-run --dry-run") for c in cli.HOLDOUT_BUILT]
    assert (tmp_path / "holdout_dry" / "market_scores.md").read_text() == "# fake\n"
    assert "| market_scores |" in (tmp_path / "holdout_dry" / "run_times.md").read_text()


def test_market_scores_report_shows_the_window_and_its_sample() -> None:
    dates = pd.DatetimeIndex(bl.grid(DRY_RUN))
    rng = np.random.default_rng(1)
    risk = rng.normal(size=len(dates))
    labels = pd.DataFrame({
        "correction_risk": (risk + rng.normal(size=len(dates)) > 0.8).astype(float),
        "bear_risk": (risk + rng.normal(size=len(dates)) > 1.6).astype(float),
        "recession_risk": (rng.normal(size=len(dates)) > 1.2).astype(float),
    }, index=dates)  # fmt: skip
    vol = 1 / (1 + np.exp(-risk))
    features = pd.DataFrame({
        "vol_touch_prob": vol, "vol_touch_prob_20": vol / 3, "spx_drawdown": -0.05 * vol,
        "spx_trend": rng.normal(size=len(dates)), "baa_spread_level": 1 + risk,
        "curve_10y3m": rng.normal(size=len(dates)),
    }, index=dates)  # fmt: skip
    study = bl.run_study(features, labels, rng, boot_reps=10, window=DRY_RUN)
    ms = hr.MarketScores(DRY_RUN, study, ["nfci"], [], pd.DataFrame())
    when = datetime(2026, 12, 20, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    text = hr.market_scores_report(ms, when, "snap", "uv run sd holdout-run --dry-run")
    assert text.startswith("# Market scores on the dry run window")
    assert (
        "labels as known on 1999-12-31; one frozen fit on the weeks whose label closed "
        "before 1975." in text
    )
    assert "## Correction Risk, dry run 1975-1999" in text
    assert "## Bear Risk, dry run 1975-1999" in text
    assert "training 1970-1999" not in text
    assert "`nfci`" in text
    assert "stated the base rate" not in text
    features.loc["1985-01-01":"1985-03-01", "baa_spread_level"] = np.nan
    study = bl.run_study(features, labels, rng, boot_reps=10, window=DRY_RUN)
    text = hr.market_scores_report(replace(ms, gate=study), when, "snap", "x")
    assert (
        "base rate: `baa_spread_level:correction_risk` 9, `baa_spread_level:bear_risk` 9." in text
    )


def test_a_forecast_that_could_not_be_scored_keeps_its_row() -> None:
    # The dry run of 2026-12-31 dropped Bottoming's composite without a word.
    def f(name: str) -> sr.Forecast:
        return sr.Forecast(name, 100, "1970-01-02", 3, 0.2, 0.7, 0.4, 0.5, 0.5, 0.1, 0.2, 0.2)

    def rows(graded: tuple[str, ...], *names: str) -> list[str]:
        run = None  # not read by the table
        res = sr.ScoreResult("bottoming", run, graded, tuple(map(f, names)))  # type: ignore[arg-type]
        return hr._forecast_rows([res])[2:]

    assert len(rows((), "simple", "composite")) == 2
    assert not any("not scored" in r for r in rows((), "simple", "composite"))
    missing = [r for r in rows(("a",), "simple") if "not scored" in r]
    assert [r.split(" | ")[1] for r in missing] == ["composite", "graded"]
    nothing = [r.split(" | ")[1] for r in rows(()) if "not scored" in r]
    assert nothing == ["simple", "composite"]
    header = hr._forecast_rows([])[0]
    assert all(r.count("|") == header.count("|") for r in missing)


def test_decades_cover_the_window_without_overlap() -> None:
    from datetime import date

    d = hr.decades(2000, date(2027, 1, 8))
    assert d == [
        (pd.Timestamp("2000-01-01"), pd.Timestamp("2010-01-01")),
        (pd.Timestamp("2010-01-01"), pd.Timestamp("2020-01-01")),
        (pd.Timestamp("2020-01-01"), pd.Timestamp("2027-01-09")),
    ]
    assert hr.decades(1995, date(1999, 12, 31)) == [
        (pd.Timestamp("1995-01-01"), pd.Timestamp("2000-01-01"))
    ]


@pytest.mark.parametrize(
    ("accuracy", "expected"),
    [(70.0, "A"), (69.99, "B"), (50.0, "B"), (49.9, "C"), (25.0, "C"), (24.9, "U"), (0.0, "U")],
)
def test_letter_cut_offs(accuracy: float, expected: str) -> None:
    assert hr.letter(accuracy, beats_both=True) == expected


@pytest.mark.parametrize(
    ("accuracy", "expected"), [(100.0, "C"), (50.0, "C"), (25.0, "C"), (24.9, "U"), (0.0, "U")]
)
def test_a_forecast_that_loses_to_a_simple_method_gets_a_c_at_most(
    accuracy: float, expected: str
) -> None:
    assert hr.letter(accuracy, beats_both=False) == expected


def test_volatility_report_needs_both_benchmarks_beaten_in_the_same_window() -> None:
    grade = vg.Grade(9, 0.2, 1.0, 0.3, 0.3, 0.8, 1.0, 90.0, "C")
    beaten = {9: (True, True), 30: (True, False), 93: (False, True)}
    dm = pd.DataFrame([{"window": d, "published": "vol_implied", "against": b, "p": 0.01,
                        "beats": won} for d, both in beaten.items()
                       for b, won in zip(vg.BENCHMARKS, both, strict=True)])  # fmt: skip
    v = hr.Volatility(2000, date(2026, 12, 31), dict.fromkeys(beaten, "vol_implied"),
                      dict.fromkeys(beaten, 100), dm, pd.DataFrame({"window": [9]}),
                      dict.fromkeys(beaten, grade), pd.DataFrame({"n": [1]}), 1)  # fmt: skip
    when = datetime(2026, 12, 31, tzinfo=ZoneInfo("America/New_York"))
    text = hr.volatility_report(v, when, "snap", "cmd")
    rows = [r.split(" | ") for r in text.split("## Grade")[1].splitlines() if r.startswith("| ")]
    letters = {r[0].strip("| "): (r[-2], r[-1].strip("| ")) for r in rows[1:4]}
    assert letters == {"9": ("True", "A"), "30": ("False", "C"), "93": ("False", "C")}


def test_tables_write_p_values_and_signed_numbers_apart() -> None:
    frame = pd.DataFrame({"p": [0.0004, 0.2], "p_holm": [0.0008, 1.0], "bss": [-0.05, 0.0002],
                          "beats": [True, False]})  # fmt: skip
    rows = hr._frame_rows(frame)
    assert rows[0] == "| p | p_holm | bss | beats |"
    assert rows[2] == "| <0.001 | <0.001 | -0.050 | True |"
    assert rows[3] == "| 0.200 | 1.000 | 0.000 | False |"


def test_portfolio_origins_are_the_windows_month_ends() -> None:
    days = pd.bdate_range("1970-01-01", "2003-06-30")
    dry = hr.portfolio_origins(days, DRY_RUN)
    assert dry[0] == pd.Timestamp("1975-01-31")
    assert dry[-1] == pd.Timestamp("1999-12-31")  # the label date, ending its month
    hold = hr.portfolio_origins(days, holdout(date(2003, 3, 20)))
    assert hold[0] == pd.Timestamp("2000-01-31")
    assert hold[-1] == pd.Timestamp("2003-02-28")  # March is not over on the label date
    assert len(hold) == 38


def _portfolio_frame(hit_rate: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in ("a", "idx"):
        for h in pg.HORIZON_MONTHS:
            for o in pd.date_range("2000-01-31", periods=120, freq="ME"):
                y = rng.random()
                q90 = y - 0.01 if rng.random() < hit_rate else y + 0.01
                for v in (pg.ENGINE, pg.VOL):
                    rows.append({"series": s, "variant": v, "origin": o, "horizon": h,
                                 "realised": y, "q10": q90 - 0.3, "q50": q90 - 0.1,
                                 "q90": q90, "q95": q90 + 0.05,
                                 "pinball": pg.pinball(y, [q90 - 0.3, q90 - 0.1, q90])
                                 + (0.001 * rng.random() if v == pg.VOL else 0.0)})  # fmt: skip
    return pd.DataFrame(rows)


@pytest.mark.parametrize(("hit_rate", "verdict"), [(0.10, "met"), (0.35, "not met")])
def test_portfolio_report_states_the_coverage_verdict(hit_rate: float, verdict: str) -> None:
    frame = _portfolio_frame(hit_rate, 5)
    w = holdout(date(2026, 12, 18))
    p = hr.Portfolio(w, frame, {"a": "A", "idx": "Index"}, ("a",), ["idx 2000-01-31: skipped"],
                     pg.verdict(frame, ["a"]))  # fmt: skip
    when = datetime(2026, 12, 20, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    text = hr.portfolio_report(p, when, "snap", "uv run sd holdout-run")
    assert text.startswith("# Portfolio drawdown forecasts on the holdout window")
    assert f"**Coverage rule: {verdict}.**" in text
    assert "of 8 deciding tests do not reject" in text  # 1 portfolio x 4 horizons x 2 tests
    assert "- `idx`: Index (reported, not deciding)" in text
    assert "idx 2000-01-31: skipped" in text
    assert "with every return known on 2026-12-18" in text
    if verdict == "not met":
        assert "a 1m Kupiec (Holm p" in text


def test_analogs_report_states_both_parts_and_the_setting() -> None:
    weeks = pd.date_range("2000-01-07", periods=60, freq="W-FRI")
    frame = pd.DataFrame({"fold": ["f1"] * 30 + ["f2"] * 30, "fallback": [True] * 6 + [False] * 54},
                         index=weeks)  # fmt: skip
    res = gt.GateResult(
        weeks=frame, choices=pd.DataFrame(), coverage80=0.78, coverage80_interval=(0.70, 0.86),
        coverage50=0.48, base_coverage80=0.80, loss_analog=0.021, loss_base=0.019,
        dm_mean=0.002, dm_stat=1.1, dm_p=0.86, coverage_pass=True, skill_pass=False,
    )  # fmt: skip
    a = hr.Analogs(holdout(date(2026, 12, 18)), res, 64, [(weeks[0], "no candidate episode")],
                   0.12, 0.5, 25.0)  # fmt: skip
    when = datetime(2026, 12, 20, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    text = hr.analogs_report(a, when, "snap", "uv run sd holdout-run")
    assert text.startswith("# Analog forecasts on the holdout window")
    assert "**Coverage: met.** The 80% range held 78.0%" in text
    assert "**Skill: not met.**" in text
    assert "blend 0.5, minimum similarity 25 (the engine as shown)" in text
    assert "Test weeks: 60 of 64 (1 skipped), 2 folds; 10.0% fell back" in text
    assert "- no candidate episode: 1" in text


def test_scorecards_report_lists_full_cards_controls_and_capped_tests() -> None:
    from second_derivative.validation import scorecard as sc

    def card(ind: str, full: bool, control: str = "", **kw: object) -> sc.HoldoutCard:
        base: dict[str, object] = {
            "indicator": ind, "score": "rebound", "tier": "C", "timing": "leading",
            "lookahead_risk": False, "hurdle_passed": full, "full": full, "control": control,
            "n_events": 9, "auc": 0.7, "auc_lo": 0.6, "auc_hi": 0.8, "p": 0.004, "auc10": 0.65,
            "bss10": 0.05, "j10": 0.2, "stability": 1.0, "replication": 1.0, "noise_line": 20.0,
            "loeo_run": True,
        }  # fmt: skip
        base.update(kw)
        return sc.HoldoutCard(**base)  # type: ignore[arg-type]  # test helper

    frame = sc.finish_holdout([
        card("coppock_curve", True), card("placebo_random_walk_01", False, "negative", p=0.3),
        card("control_noisy_outcome", True, "positive"), card("dgs10_level", False),
        card("aaii", False, status="AAII survey not ingested"),
    ])  # fmt: skip
    cards = hr.Scorecards(holdout(date(2026, 12, 18)), frame, {"A": 10000, "C": 50000}, 2000)
    when = datetime(2026, 12, 20, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    text = hr.scorecards_report(cards, when, "snap", "uv run sd holdout-run")
    assert text.startswith("# Indicator scorecards on the holdout window")
    assert "Full cards: 1 indicators, grades `coppock_curve` (rebound) " in text
    assert "Positive controls (must earn a grade): 1 of 1 graded." in text
    assert "Negative controls: 0.0% with holdout p < 0.05 (1 tested" in text
    assert "| `dgs10_level` | rebound | 9 |" in text  # descriptive, capped by training
    assert "- `aaii` (rebound): AAII survey not ingested" in text
    assert hr.DETECTION_NOTE not in text
    late = sc.finish_holdout([card("sahm", False, score="recession_risk", timing="coincident")])
    text = hr.scorecards_report(replace(cards, frame=late), when, "snap", "cmd")
    assert hr.DETECTION_NOTE in text
