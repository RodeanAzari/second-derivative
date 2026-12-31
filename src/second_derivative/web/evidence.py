"""The evidence pages (spec/12 screens 3, 11 and 15): every market indicator written down before
testing, what its test before 2000 said, and where it stands now.

`record` puts the last scorecard run (`reports/scorecards_v2.csv`) in the app's folder; nothing is
retested, and no test on weeks after 1999 is made or shown (spec/decisions.md 2026-12-26).
"""

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
from fastapi import HTTPException
from markupsafe import Markup

from second_derivative.backtest import graveyard_report as gy
from second_derivative.backtest.holdout import report_hash
from second_derivative.backtest.readouts_report import NAMES
from second_derivative.backtest.recession import CURVE
from second_derivative.errors import DataError
from second_derivative.indicators.registry import store_series_id
from second_derivative.indicators.schema import IndicatorSpec, Threshold
from second_derivative.ingest.config import DatasetConfig
from second_derivative.validation.score import FDR_Q
from second_derivative.web import charts, pages
from second_derivative.web.build import EVIDENCE, OWN_SCORES
from second_derivative.web.pages import (
    CATEGORIES,
    RANGES,
    RESTING,
    AppData,
    declines,
    num,
    ordinal,
)

# The report's words for the first gate would deny a chance of luck of 0.004 printed beside them.
REASONS = gy.REASONS | {"no evidence of skill": "Did not clear the bar against luck"}
Verdict = Literal["all", "kept", "rejected", "not tested"]
DASH = num(None)
VERDICTS: tuple[Verdict, ...] = ("all", "kept", "rejected", "not tested")
# What a market scorecard depends on besides its data: a change to any of these since the run
# makes its grades out of date. A change to a web page does not.
SCORECARD_INPUTS = (
    "src/second_derivative/validation",
    "src/second_derivative/indicators",
    "src/second_derivative/store",
    "src/second_derivative/conventions",
    "src/second_derivative/analog/events.py",
    *(f"src/second_derivative/backtest/{m}.py" for m in (
        "scorecards", "family", "simulated", "simulated_run", "controls", "features", "labels",
        "baselines", "window")),
    "config/indicators",
    *(f"config/{c}.yaml" for c in (
        "hurdles", "international", "market_labels", "markets", "publication_lags")),
)  # fmt: skip
# Scorecard run -> a later commit whose `SCORECARD_INPUTS` were shown to give the same cards, so
# only what changed after it counts. The run of 2026-12-30: `calibration_fit` alone had changed,
# and no card calls it (spec/decisions.md 2026-12-31).
SAME_CARDS = {
    "bc44dfec5c61fc7ca6b2b85cd2990405464b95be": "d400674caadea1152f852e1b3ea7b551ab5d6e08",
}
UNDER_WAY = "Recession under way"


class Test(TypedDict):
    """One indicator tested against one score on years before 2000; `None` where not measured."""

    score: str
    tested: bool
    reasons: list[str]  # why it gave no grade
    held: str  # what held down the mark of a graded one, "" if nothing did
    delay: float | None  # weeks into a recession until it was seen, for a detection test
    false_found: float | None
    grade: str
    events: int
    accuracy: float | None
    raw: float | None
    noise: float | None
    auc: float | None
    auc_lo: float | None
    auc_hi: float | None
    p: float | None
    hit_rate: float | None
    false_alarm: float | None
    decades: list[tuple[str, float]]


class Item(TypedDict):
    """One indicator as `record` writes it."""

    id: str
    name: str
    category: str
    kind: str
    hypothesis: str
    evidence: str
    citation: str
    verdict: str
    score: str
    signs: dict[str, int]
    frequency: str
    timing: str
    lookahead: bool
    inputs: list[tuple[str, int | None]]
    warnings: list[str]
    tests: list[Test]


class Record(TypedDict):
    """`evidence.json`."""

    run: str
    code: str
    stale: bool
    lucky: float
    controls: dict[str, tuple[int, int]]
    untested_controls: int
    indicators: list[Item]


def _known(x: object) -> float | None:
    v = float(str(x)) if x is not None and str(x) not in ("", "<NA>") else float("nan")
    return None if np.isnan(v) else v


def _reasons(row: pd.Series) -> list[str]:
    """Return why a test gave no grade, in plain words: every gate it failed, or why it was not
    run (the part in brackets is for the code's authors)."""
    if row.status != "tested":
        words = re.sub(r"\s*\(.*\)$", "", str(row.status))
        return [words[:1].upper() + words[1:]]
    return [] if row.grade != "U" else _gates(row) or [gy.LOW_SCORE]


def _gates(row: pd.Series) -> list[str]:
    """Return the gates a tested row failed, in plain words."""
    gates = [] if pd.isna(row.gates) else [g.strip() for g in str(row.gates).split(";")]
    return [REASONS.get(g, g) for g in gates if g]


def _test(row: pd.Series) -> Test:
    pairs = [p.split("=") for p in str(row.decade_aucs).split("; ") if "=" in p]
    tested = bool(row.status == "tested")
    return {
        "score": str(row.score), "tested": tested, "reasons": _reasons(row),
        "held": "; ".join(_gates(row)) if tested and row.grade != "U" else "",
        "delay": _known(row.detect_delay_weeks), "false_found": _known(row.false_detection),
        "grade": str(row.grade) if tested else "", "events": int(row.n_events),
        "accuracy": _known(row.accuracy), "raw": _known(row.raw), "noise": _known(row.noise_line),
        "auc": _known(row.auc_train), "auc_lo": _known(row.auc_lo), "auc_hi": _known(row.auc_hi),
        "p": _known(row.p_hurdle), "hit_rate": _known(row.hit_rate),
        "false_alarm": _known(row.false_alarm), "decades": [(k, float(v)) for k, v in pairs],
    }  # fmt: skip


def applied_lags(
    spec: IndicatorSpec, datasets: Sequence[DatasetConfig]
) -> list[tuple[str, int | None]]:
    """Return each series the indicator reads and the publication lag in days the store applies to
    it (`config/publication_lags.yaml`), None if the series is not downloaded. The lag written in
    the indicator's own file is not used by the engine and differs for a few."""
    lags = {}
    for d in datasets:
        for name in (d.dataset, *d.members):
            lags[f"{d.source}:{name}"] = d.lag_days
    out: dict[str, int | None] = {}
    for ref in spec.refs():
        sid = store_series_id(ref)
        found = [k for k in lags if sid is not None and f"{sid}:".startswith(f"{k}:")]
        out[f"{ref.provider}:{ref.series}"] = lags[max(found, key=len)] if found else None
    return list(out.items())


def _warning(t: Threshold) -> str:
    side = "at or above" if t.above else "at or below"
    return f"{t.name}: {side} {t.value:g} {t.unit}".replace("_", " ")


def _unchanged(commit: str) -> bool:
    """Return whether `SCORECARD_INPUTS` are the same in the working tree as at `commit`, or as at
    the later commit `SAME_CARDS` gives for it; False too when git does not know the commit."""
    same = subprocess.run(  # noqa: S603  # a hash read from our own report, and constant paths
        ["git", "diff", "--quiet", SAME_CARDS.get(commit, commit), "--", *SCORECARD_INPUTS],  # noqa: S607
        capture_output=True, check=False,
    )  # fmt: skip
    return same.returncode == 0


def record(
    csv: Path, report: Path, specs: Mapping[str, IndicatorSpec], datasets: Sequence[DatasetConfig]
) -> Record:
    """Return the last scorecard run as the pages show it. `csv` and `report` are its two files."""
    frame = gy.read_scorecards(csv)
    text = report.read_text(encoding="utf-8")
    code, when = report_hash(text), re.search(r"^- Generated: (\d{4}-\d\d-\d\d)", text, re.M)
    if code is None or when is None:
        raise DataError(f"{report}: no date or code hash")
    lines = gy.lines(frame, specs)
    items: list[Item] = []
    for x in lines:
        spec = specs[x.indicator]
        rows = frame[(frame.indicator == x.indicator) & (frame.control == "")]
        tests = [_test(r) for _, r in rows.iterrows()]
        tests.sort(key=lambda t: t["score"] != x.score)
        items.append({
            "id": x.indicator, "name": x.name, "category": CATEGORIES[spec.category],
            "kind": gy.TIER_NAMES[x.tier], "hypothesis": x.hypothesis, "evidence": spec.evidence,
            "citation": spec.citation, "verdict": x.verdict, "score": x.score,
            "signs": {str(k): v for k, v in spec.feeds.items()},
            "frequency": spec.source.frequency, "timing": spec.timing,
            "lookahead": spec.lookahead_risk, "inputs": applied_lags(spec, datasets),
            "warnings": [_warning(t) for t in spec.thresholds],
            "tests": tests,
        })  # fmt: skip
    controls = gy.control_lines(frame)
    done = {must: (sum(c.ok for c in controls if c.must == must),
                   sum(c.must == must for c in controls)) for must in ("fail", "pass")}  # fmt: skip
    return {
        "run": when.group(1), "code": code, "stale": not _unchanged(code),
        "lucky": FDR_Q * sum(t.passed_hurdle for t in gy.tier_counts(lines, frame)),
        "controls": done,
        "untested_controls": int(((frame.control != "") & (frame.status != "tested")).sum()),
        "indicators": items,
    }  # fmt: skip


def _read(folder: Path) -> Record | None:
    path = folder / EVIDENCE
    if not path.exists():
        return None
    out: Record = json.loads(path.read_text(encoding="utf-8"))
    return out


def percentiles(d: AppData, x: Item) -> pd.Series | None:
    """Return the indicator's weekly percentile up to the last published week, turned so that 100
    is most of what the score it is shown with measures (as on the score pages), or None if no
    score holds it."""
    col = f"pct:{x['id']}"
    for s in OWN_SCORES:
        if col in d.scores[s]:
            pct = d.scores[s].loc[: d.weeks[-1], col].astype("float64")
            return 100.0 - pct if x["signs"][x["score"]] == -1 else pct
    return None


def _colour(x: Item, pct: float) -> str:
    kind = charts.state_class(pct)
    return "calm" if kind == "risk" and x["score"] in RESTING else kind


def _capped(t: Test) -> str:
    """Return the accuracy before a failed test held it down, or "" if it was not held."""
    a, raw = t["accuracy"], t["raw"]
    return num(raw, 0) if a is not None and raw is not None and round(raw) > round(a) else ""


def _notes(r: Record) -> dict[str, object]:
    return {"run": r["run"], "stale": r["stale"]}


def _target(x: Item, score: str) -> str:
    """Return what the indicator was tested on. One meant to move with the event is tested on
    seeing a recession that has begun, not on warning of one (spec/decisions.md 2026-12-27)."""
    if x["timing"] == "coincident" and score == "recession_risk":
        return UNDER_WAY
    return NAMES[score]


def index(d: AppData, folder: Path, show: Verdict, find: str) -> dict[str, object] | None:
    """Return the list page: the indicators with verdict `show` whose id, name or hypothesis holds
    `find`, best first; None before the first update. The counts are of the whole list."""
    r = _read(folder)
    if r is None:
        return None
    find = find.strip()
    every = r["indicators"]
    order: dict[str, int] = {v: i for i, v in enumerate(VERDICTS)}
    rows = []
    for x in every:
        text = " ".join((x["id"], x["name"], x["hypothesis"])).lower()
        if show not in ("all", x["verdict"]) or find.lower() not in text:
            continue
        t = x["tests"][0] if x["tests"] else None
        pct = percentiles(d, x)
        now = float("nan") if pct is None else float(pct.iloc[-1])
        tested = t is not None and t["tested"]
        best = (t["accuracy"] or 0.0, t["raw"] or 0.0) if t is not None and tested else (-1.0, 0.0)
        rows.append({
            "id": x["id"], "name": x["name"], "hypothesis": x["hypothesis"], "kind": x["kind"],
            "score": _target(x, x["score"]),
            "events": t["events"] if t is not None and tested else DASH,
            "accuracy": num(t["accuracy"] if t is not None else None, 0),
            "capped": _capped(t) if t is not None else "",
            "grade": t["grade"] if t is not None and tested else DASH,
            "pct": num(now, 0), "colour": _colour(x, now),
            "reason": (t["reasons"][0] if t["reasons"] else _passed("Kept", t)) if t is not None
            else gy.NOT_IN_RUN.capitalize(),
            "sort": (order[x["verdict"]], -best[0], -best[1], x["name"]),
        })  # fmt: skip
    rows.sort(key=lambda row: row["sort"])
    counts = [(v, len(every) if v == "all" else sum(x["verdict"] == v for x in every))
              for v in VERDICTS]  # fmt: skip
    return _notes(r) | {
        "rows": rows, "counts": counts, "show": show, "find": find, "of": len(every),
        "lucky": num(r["lucky"]), "controls": r["controls"],
        "untested_controls": r["untested_controls"],
    }  # fmt: skip


def _passed(words: str, t: Test) -> str:
    return f"{words}, but {t['held'][:1].lower()}{t['held'][1:]}" if t["held"] else words


def _detected(x: Item) -> str:
    """Return how fast and how falsely a detection test's flag came on, or ""."""
    for t in x["tests"]:
        if _target(x, t["score"]) == UNDER_WAY and t["delay"] is not None:
            return (f"Its flag came on {t['delay']:.0f} weeks into a recession at the median, and "
                    f"{num(100 * (t['false_found'] or 0.0), 0, unit='%')} of the times it was on "
                    "there was none.")  # fmt: skip
    return ""


def _trust(x: Item) -> str:
    """Return how much to trust the indicator, in words, from its test before 2000."""
    t = x["tests"][0] if x["tests"] else None
    if t is None or not t["tested"]:
        why = t["reasons"][0] if t is not None else gy.NOT_IN_RUN.capitalize()
        return f"Not known, it could not be tested. {why}."
    mark = f"{num(t['accuracy'], 0)} of 100"
    if x["verdict"] == "kept":
        what = _target(x, t["score"])
        limit = " It says when one has begun, not that one is coming." if what == UNDER_WAY else ""
        held = f", held from {_capped(t)}" if _capped(t) else ""
        passed = _passed("It passed its test", t)
        return f"Grade {t['grade']}, {mark}{held}, for {what}. {passed}.{limit}"
    held = f" Its mark was {_capped(t)} before that held it down." if _capped(t) else ""
    return f"Not proven, {mark}. {t['reasons'][0]}.{held}"


def _chance(p: float | None) -> str:
    return DASH if p is None else "<0.001" if p < 0.001 else f"{p:.3f}"


def detail(d: AppData, folder: Path, indicator: str, span: str | None) -> dict[str, object] | None:
    """Return one indicator's page, None before the first update. An unknown id is a 404.
    Without a `span`, a fast indicator opens on two years: sixty would be a solid block."""
    r = _read(folder)
    if r is None:
        return None
    x = next((i for i in r["indicators"] if i["id"] == indicator), None)
    if x is None:
        raise HTTPException(404)
    span = span or ("2y" if x["frequency"] in ("daily", "weekly") else "max")
    score, pct = NAMES[x["score"]], percentiles(d, x)
    seen = None if pct is None else pct.dropna()
    figure: Markup | None = None
    now = "Not known: no score uses it, so its history is not kept."
    colour = "none"
    if pct is not None and seen is not None and seen.empty:
        now = "Not known: it has had no usable value yet."
    elif pct is not None and seen is not None:
        last, since = float(pct.iloc[-1]), seen.index[0].year
        colour = _colour(x, last)
        now = ("No usable value this week." if np.isnan(last)
               else f"At the {ordinal(last)} percentile of its weeks since {since}.")  # fmt: skip
        n = RANGES[span]
        t = pct.loc[seen.index[0] :].to_frame("level")
        t = t if n is None else t.iloc[-(n + 1) :]
        prices = d.spx.reindex(t.index, method="ffill")
        figure = charts.one_trace(t, prices, declines(d, d.weeks[-1]), x["name"], colour)
    tests = [{
        "score": _target(x, t["score"]), "tested": t["tested"], "grade": t["grade"] or DASH,
        "accuracy": num(t["accuracy"], 0), "capped": _capped(t), "noise": num(t["noise"], 0),
        "events": t["events"] if t["tested"] else DASH, "auc": num(t["auc"], 2),
        "range": f"{num(t['auc_lo'], 2)} to {num(t['auc_hi'], 2)}" if t["auc_lo"] else "",
        "p": _chance(t["p"]),
        "hits": num(None if t["hit_rate"] is None or _target(x, t["score"]) == UNDER_WAY
                    else 100 * t["hit_rate"], 0, unit="%"),
        "false": num(None if t["false_alarm"] is None else 100 * t["false_alarm"], 0, unit="%"),
        "decades": [(k, num(v, 2)) for k, v in t["decades"]],
        "why": "; ".join(t["reasons"]) or _passed("Passed", t),
    } for t in x["tests"]]  # fmt: skip
    held = [s for s in x["signs"] if s in OWN_SCORES
            and any(m["id"] == x["id"] for m in d.members[s])]  # fmt: skip
    return _notes(r) | {
        "x": x, "score": score, "now": now, "trust": _trust(x), "detected": _detected(x),
        "figure": figure,
        "colour": colour, "turned": x["signs"][x["score"]] == -1, "span": span,
        "ranges": list(RANGES), "tests": tests, "quiet": x["score"] in RESTING,
        "level": DASH if pct is None else num(float(pct.iloc[-1]), 0),
        "used": [pages.NAMES[s] for s in held if s != pages.CHANCE or x["id"] == CURVE],
        "matching": bool(held),
    }  # fmt: skip
