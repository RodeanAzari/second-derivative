"""`reports/graveyard_v1.md`: the graveyard (spec/10 §10b.10(f); spec/12 screen 15; phase 2
step 6).

Built from the training scorecards already run (`reports/scorecards_v2.csv`) and the
pre-registered YAMLs: nothing is retested here. One line per pre-registered indicator:
- **kept**: at least one score it feeds gave it a grade (A, B or C) and so a weight (§10b.6);
- **rejected**: tested and grade U on every score tested;
- **not tested**: no test ran (no data before 2000, too few events, paid data).
Each rejection shows the hypothesis written before the test and the first gate it failed, in
plain words. Controls are listed apart, with what they must do.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd

from second_derivative.backtest.scorecards_report import SCORE_NAMES, control_kind
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.provenance import git_hash
from second_derivative.validation.score import FDR_Q

Verdict = Literal["kept", "rejected", "not tested"]
TIER_NAMES = {
    "A": "Published research",
    "B": "Plausible",
    "C": "Long shot",
    "P": "Combination",
    "M": "Meta-indicator",
}
# The gates of `validation.score.accuracy_score`, in the order they are applied, in plain words.
REASONS = {
    "no evidence of skill": "No better than chance at its tier's bar",
    "indistinguishable from noise": "Accuracy Score below the noise line",
    "rests on one episode": "Rested on one past episode",
}
LOW_SCORE = "Accuracy Score below 25"
NOT_IN_RUN = "not in the scorecard run"


@dataclass(frozen=True)
class Line:
    indicator: str
    name: str
    tier: str
    hypothesis: str
    verdict: Verdict
    score: str  # the test shown: best-graded if kept, else the primary target if tested
    grade: str
    events: int
    accuracy: float
    reason: str
    detail: str
    others: str  # the other scores tested, with their grades


TEXT_COLUMNS = ("indicator", "score", "tier", "status", "control", "grade", "gates")


def read_scorecards(path: Path) -> pd.DataFrame:
    """Return the scorecard table written by `sd scorecards`, empty text cells as ""."""
    frame = pd.read_csv(path, dtype={c: "string" for c in TEXT_COLUMNS})
    return frame.assign(**{c: frame[c].fillna("").astype(str) for c in TEXT_COLUMNS})


def _num(v: object) -> float:
    return float("nan") if v is None or v == "" else float(str(v))


def plain_reason(row: pd.Series) -> str:
    """Return why a test was graded U (or not run), in plain words: its first failed gate."""
    if row.status != "tested":
        return str(row.status)
    gates = [g.strip() for g in str(row.gates or "").split(";") if g.strip()]
    if not gates:
        return LOW_SCORE
    return REASONS.get(gates[0], gates[0])


def _detail(row: pd.Series) -> str:
    if row.status != "tested":
        return ""
    auc, p = _num(row.auc_train), _num(row.p_hurdle)
    p_text = "<0.001" if p < 0.001 else f"{p:.3f}"
    return f"AUC {auc:.2f}, discovery p {p_text}" if not math.isnan(auc) else ""


def _pick(rows: pd.DataFrame, verdict: Verdict, primary: str) -> pd.Series:
    """Return the test to show: the best graded one if kept, else the primary target's."""
    if verdict == "kept":
        graded = rows[(rows.status == "tested") & (rows.grade != "U")]
        return graded.sort_values("accuracy", ascending=False).iloc[0]
    pool = rows[rows.status == "tested"] if verdict == "rejected" else rows
    own = pool[pool.score == primary]
    return own.iloc[0] if not own.empty else pool.iloc[0]


def lines(frame: pd.DataFrame, specs: Mapping[str, IndicatorSpec]) -> list[Line]:
    """Return one line per pre-registered indicator that is not a control, sorted by id.
    `frame` is the scorecard table (`reports/scorecards_v2.csv`), one row per indicator and
    score; a YAML with no row there is listed as not tested."""
    out: list[Line] = []
    for sid, spec in sorted(specs.items()):
        if spec.tier == "N":
            continue
        rows = frame[(frame.indicator == sid) & (frame.control == "")]
        if rows.empty:
            out.append(Line(sid, spec.name, spec.tier, spec.hypothesis, "not tested",
                            spec.primary_target.score, "-", 0, float("nan"), NOT_IN_RUN, "",
                            ""))  # fmt: skip
            continue
        tested = rows[rows.status == "tested"]
        verdict: Verdict = (
            "kept" if (tested.grade != "U").any() else "rejected" if not tested.empty
            else "not tested"
        )  # fmt: skip
        shown = _pick(rows, verdict, spec.primary_target.score)
        others = ", ".join(
            f"{SCORE_NAMES[str(r.score)]} {r.grade}"
            for r in tested.itertuples()
            if r.score != shown.score
        )
        out.append(Line(
            sid, spec.name, spec.tier, spec.hypothesis, verdict, str(shown.score),
            str(shown.grade) if shown.status == "tested" else "-",
            int(_num(shown.n_events)) if shown.status == "tested" else 0,
            _num(shown.accuracy) if shown.status == "tested" else float("nan"),
            "" if verdict == "kept" else plain_reason(shown), _detail(shown), others,
        ))  # fmt: skip
    return out


@dataclass(frozen=True)
class TierCount:
    tier: str
    registered: int
    kept: int
    rejected: int
    not_tested: int
    tests: int
    passed_hurdle: int

    @property
    def expected_false(self) -> float:
        """Return the expected number of false discoveries among the tests that passed the hurdle
        if their false share is the family's limit, FDR_Q. The limit holds over all market and
        sector tests together, so for one tier this is a guide, not a bound."""
        return FDR_Q * self.passed_hurdle


def tier_counts(ls: list[Line], frame: pd.DataFrame) -> list[TierCount]:
    """Return the per-tier counts of §10b.10(f), in tier order."""
    tested = frame[(frame.control == "") & (frame.status == "tested")]
    out = []
    for tier in TIER_NAMES:
        mine = [x for x in ls if x.tier == tier]
        if not mine:
            continue
        t = tested[tested.indicator.isin({x.indicator for x in mine})]
        out.append(TierCount(
            tier, len(mine), sum(x.verdict == "kept" for x in mine),
            sum(x.verdict == "rejected" for x in mine),
            sum(x.verdict == "not tested" for x in mine), len(t),
            int(t.hurdle.astype(bool).sum()),
        ))  # fmt: skip
    return out


@dataclass(frozen=True)
class ControlLine:
    indicator: str
    kind: str
    must: Literal["fail", "pass"]
    tests: int
    passed: int  # tests that passed the hurdle

    @property
    def ok(self) -> bool:
        """Return whether the control did what it must: negatives never pass, positives
        always do."""
        return self.passed == 0 if self.must == "fail" else self.passed == self.tests > 0


def control_lines(frame: pd.DataFrame) -> list[ControlLine]:
    """Return one line per control indicator with what it must do and what it did."""
    out = []
    ctl = frame[(frame.control != "") & (frame.status == "tested")]
    for sid, rows in ctl.groupby("indicator", sort=True):
        must: Literal["fail", "pass"] = "pass" if rows.control.iloc[0] == "positive" else "fail"
        kind = "positive control" if must == "pass" else control_kind(str(sid))
        out.append(
            ControlLine(str(sid), kind, must, len(rows), int(rows.hurdle.astype(bool).sum()))
        )
    return out


def waiting(registry: pd.DataFrame, specs: Mapping[str, IndicatorSpec]) -> pd.Series:
    """Return, by build wave, the market indicators listed in the registry with no YAML yet
    (sector indicators, §9b, are phase 3b, and the controls built into every run, are left
    out)."""
    market = registry[~registry.section.astype(str).str.startswith("9b")]
    todo = market[~market.id.isin(set(specs)) & ~market.build_wave.str.startswith("control")]
    return todo.build_wave.value_counts().sort_index()


def _cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def _acc(v: float) -> str:
    return "-" if math.isnan(v) else f"{v:.0f}"


def build_report(
    ls: list[Line],
    tiers: list[TierCount],
    controls: list[ControlLine],
    controls_untested: int,
    todo: pd.Series,
    source: str,
    generated_at: datetime,
) -> str:
    """Return the report text. `source` names the scorecard run the results come from."""
    kept = [x for x in ls if x.verdict == "kept"]
    rejected = [x for x in ls if x.verdict == "rejected"]
    untested = [x for x in ls if x.verdict == "not tested"]
    passed = sum(t.passed_hurdle for t in tiers)
    neg = [c for c in controls if c.must == "fail"]
    pos = [c for c in controls if c.must == "pass"]
    out = [
        "# Graveyard v1: indicators tested and rejected (phase 2 step 6)",
        "",
        "Generated by `uv run sd phase2-gate`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Results from: {source}",
        "",
        "Every indicator pre-registered so far (spec/10 §10b.10(a): tier, family, hypothesis and "
        "parameters written before any test), with what happened to it on the training data "
        "(pre-2000; the holdout is not opened). Nothing is retested here. **Kept** = graded A, "
        "B or C on at least one score it feeds. A grade gives no weight in the composite scores, "
        "which count every tested indicator equally within its category, and for a coincident "
        "indicator it means detecting a recession under way, not warning of one. "
        "**Rejected** = tested and grade U on every score tested. **Not tested** = no test "
        "could run. A rejection for too few events is retried as events accumulate; a "
        "rejection for no skill is not retried with new settings (§10b.10(a)).",
        "",
        "## Counts",
        "",
        "| | Indicators |",
        "|---|---:|",
        f"| Pre-registered | {len(ls)} |",
        f"| Kept | {len(kept)} |",
        f"| Rejected | {len(rejected)} |",
        f"| Not tested | {len(untested)} |",
        f"| Expected kept by luck (tests that passed the hurdle x q {FDR_Q}, a limit over "
        f"market and sector tests together) | about {FDR_Q * passed:.1f} |",
        "",
        "| Tier | Kind | Pre-registered | Kept | Rejected | Not tested | Tests run | Passed the "
        "hurdle | Expected false among them |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    out += [
        f"| {t.tier} | {TIER_NAMES[t.tier]} | {t.registered} | {t.kept} | {t.rejected} | "
        f"{t.not_tested} | {t.tests} | {t.passed_hurdle} | at most {t.expected_false:.1f} |"
        for t in tiers
    ]
    out += ["", "## Kept", "",
            "| Indicator | Kind | Score | Grade | Accuracy | Events | Other scores |",
            "|---|---|---|---|---:|---:|---|"]  # fmt: skip
    out += [
        f"| `{x.indicator}` | {TIER_NAMES[x.tier]} | {SCORE_NAMES[x.score]} | {x.grade} | "
        f"{_acc(x.accuracy)} | {x.events} | {x.others or '-'} |"
        for x in kept
    ]
    out += ["", "## Rejected", "",
            "Shown on its primary target (the score it was registered to predict, §10c.2). "
            "Accuracy is 0-100; U = no weight.", "",
            "| Indicator | What we expected, written before the test | Kind | Score | Events "
            "| Accuracy | Why it was rejected | Other scores |",
            "|---|---|---|---|---:|---:|---|---|"]  # fmt: skip
    out += [
        f"| `{x.indicator}` {_cell(x.name)} | {_cell(x.hypothesis)} | {TIER_NAMES[x.tier]} | "
        f"{SCORE_NAMES[x.score]} | {x.events} | {_acc(x.accuracy)} | {x.reason}"
        f"{'. ' + x.detail if x.detail else ''} | {x.others or '-'} |"
        for x in rejected
    ]
    out += ["", "## Not tested", "", "| Indicator | Kind | Why |", "|---|---|---|"]
    out += [f"| `{x.indicator}` | {TIER_NAMES[x.tier]} | {_cell(x.reason)} |" for x in untested]
    out += ["", "## Controls (meant to fail, or meant to pass)", "",
            f"Never used in a score. Negative controls: {sum(c.ok for c in neg)} of {len(neg)} "
            f"failed as they must. Positive controls: {sum(c.ok for c in pos)} of {len(pos)} "
            f"passed as they must. {controls_untested} control tests could not run (why: "
            "`reports/scorecards_v2.md`). If a negative control ever passed, the testing would "
            "be broken, not the market.", "",
            "| Control | Kind | Must | Tests | Passed the hurdle | As required |",
            "|---|---|---|---:|---:|---|"]  # fmt: skip
    out += [
        f"| `{c.indicator}` | {c.kind} | {c.must} | {c.tests} | {c.passed} | "
        f"{'yes' if c.ok else '**no**'} |"
        for c in controls
    ]
    out += ["", "## Not yet pre-registered", "",
            "Listed in `research/indicator_registry.csv` with no YAML yet, so neither tested nor "
            "counted above (sector indicators, phase 3b, left out). Why a wave-1 entry is "
            "still here is recorded in `spec/decisions.md`.", "",
            "| Build wave | Indicators |", "|---|---:|"]  # fmt: skip
    out += [f"| {wave} | {n} |" for wave, n in todo.items()]
    out += [
        "",
        "## Limits",
        "",
        "- Training grades only. The frozen test (phase 4) decides the published grades; an "
        "indicator kept here can still fail it.",
        "- The expected number kept by luck is 10% of the tests that passed the hurdle. That limit "
        "holds over all market and sector tests together, so for the market alone or one tier it "
        "is a guide; kept indicators also had to clear the other gates.",
    ]
    return "\n".join(out) + "\n"
