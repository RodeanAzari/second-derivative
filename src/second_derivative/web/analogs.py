"""The analogs page (spec/12 screen 4): the past weeks most like this one and what followed them,
as history. The matches are computed by `sd ui-data` (`build.analog_record`), for this week only."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
from markupsafe import Markup

from second_derivative.analog.forecast import NO_SKILL
from second_derivative.backtest.readouts_report import NAMES
from second_derivative.web import charts
from second_derivative.web.build import ANALOGS, OWN_SCORES
from second_derivative.web.pages import CATEGORIES, AppData, num

ScoreId = Literal["correction_risk", "recession_risk", "bottoming", "rebound"]
WEEKS = 52  # drawn on each side of the aligned week
TIERS = {"pullback": "Pullback", "correction": "Correction", "bear": "Bear market"}
TAGS = {
    "rate_shock": "rate shock", "credit": "credit", "oil": "oil", "theme_bubble": "theme bubble",
    "exogenous_shock": "outside shock", "policy": "policy", "recession": "recession",
}  # fmt: skip


class Match(TypedDict):
    """One match as `build.analog_record` writes it."""

    episode: str
    part: bool
    peak: str
    depth: float
    tier: str
    tags: list[str]
    week: str
    from_peak: int
    from_low: int
    similarity: float
    fall: float
    weeks_to_low: int
    weeks_seen: int
    cut: bool
    record_end: str
    differs: list[tuple[str, float]]


def weeks(n: int) -> str:
    """Return "1 week" or "12 weeks"."""
    return f"{n} week" if n == 1 else f"{n} weeks"


def clock(from_peak: int, from_low: int) -> str:
    """Return where a week stood in its episode, from its weeks after the peak and the low."""
    if from_peak < 0:
        return f"{weeks(-from_peak)} before the peak"
    if from_low > 0:
        return f"{weeks(from_low)} after the low"
    if from_low == 0:
        return "The week of the low"
    return "The week of the peak" if from_peak == 0 else f"Week {from_peak} of the fall"


def verdict(matches: Sequence[Match]) -> str:
    """Return one sentence on where in their declines the matches stood."""
    n = len(matches)
    before = sum(m["from_peak"] < 0 for m in matches)
    after = sum(m["from_low"] > 0 for m in matches)
    count, words = max(
        (after, "came after a decline's low"), (before, "came before a decline's peak"),
        (n - before - after, "came during a decline"), key=lambda x: x[0],
    )  # fmt: skip
    return f"{'All' if count == n else count} of the {n} closest past weeks {words}"


def followed(m: Match) -> tuple[str, str]:
    """Return what followed a match, and how much of the next year its record holds."""
    if m["weeks_seen"] == 0:
        return "Not known", "the record ends that week"
    fall = (
        "No lower close"
        if m["fall"] < 0.0005
        else f"Fell {100 * m['fall']:.1f}% further, low {weeks(m['weeks_to_low'])} later"
    )
    seen = f"{weeks(m['weeks_seen'])} seen"
    return fall, seen + (", then the record ends" if m["cut"] else "")


def difference(feature: str, gap: float) -> tuple[str, str]:
    """Return a category score's name and how this week's percentile compares with the match's."""
    score, _, category = feature.partition(".")
    size = f"{abs(gap):.0f} points"
    return f"{CATEGORIES[category]} ({NAMES[score]})", f"{size} {'higher' if gap > 0 else 'lower'}"


def paths_chart(d: AppData, matches: Sequence[Match], pick: int, score: str) -> Markup:
    """Return the score's path around this week and around each match, aligned at the matched
    week: solid up to it, dashed after it, and never past the end of an episode's record."""
    values = d.scores[score]["score"]
    weeks_at = list(values.index)
    x = charts.linear(-WEEKS, WEEKS, charts.LEFT, charts.RIGHT)
    y = charts.linear(0, 100, 310, 20)

    def line(week: str, end: str, kind: str) -> Markup:
        at = weeks_at.index(pd.Timestamp(week))
        last = weeks_at.index(pd.Timestamp(end))
        out = Markup("")
        for a, b, extra in ((max(at - WEEKS, 0), at, ""), (at, min(at + WEEKS, last), " after")):
            part = values.iloc[a : b + 1]
            xs = [x(i - at) for i in range(a, b + 1)]
            out += charts.el("path", d=charts.path(xs, [y(v) for v in part]),
                             class_=f"line {kind}{extra}")  # fmt: skip
        return out

    out = charts.grid(y, (0, 25, 50, 75, 100), lambda v: f"{v:.0f}")
    out += charts.el("rect", x=x(0), y=20, width=charts.RIGHT - x(0), height=290, class_="ahead")
    for i, m in enumerate(matches):
        if i != pick:
            out += line(m["week"], m["record_end"], "past")
    out += line(matches[pick]["week"], matches[pick]["record_end"], "pick")
    now = f"{d.weeks[-1]:%Y-%m-%d}"
    level = float(values.loc[d.weeks[-1]])
    kind = "calm" if score in ("bottoming", "rebound") else charts.state_class(level)
    out += line(now, now, f"level {kind}")
    out += charts.el("line", x1=x(0), x2=x(0), y1=20, y2=310, class_="cursor")
    for k in range(-WEEKS, WEEKS + 1, 13):
        text = "Matched week" if k == 0 else f"{charts.signed(k, 0)} wk"
        out += charts.el("text", text, x=f"{x(k):.1f}", y=330, text_anchor="middle",
                         class_="axis num")  # fmt: skip
    if not np.isnan(level):
        out += charts.el("circle", cx=x(0), cy=f"{y(level):.1f}", r=4, class_=f"dot {kind}")
    return charts.svg(
        340, f"{NAMES[score]} around this week and around each matched week", out, 830
    )


def falls_chart(falls: Sequence[float], benchmark: Sequence[float]) -> Markup:
    """Return the further decline after the matches beside that after every past episode week:
    80% range (line), 50% range (box) and median (tick)."""
    top = charts.nice_range(0, 100 * max(falls[-1], benchmark[-1], 0.01))[1]
    x = charts.linear(0, top, 125, 460)
    out = Markup("")
    for k in range(5):
        v = k * top / 4
        out += charts.el("line", x1=x(v), x2=x(v), y1=10, y2=130, class_="grid")
        out += charts.el("text", f"{v:g}%", x=x(v), y=152, text_anchor="middle", class_="axis num")
    for mid, name, q in ((40, "These matches", falls), (100, "Every past week", benchmark)):
        q10, q25, q50, q75, q90 = (x(100 * v) for v in q)
        out += charts.el("text", name, x=0, y=mid + 5, class_="ptitle")
        out += charts.el("line", x1=q10, x2=q90, y1=mid, y2=mid, class_="whisker")
        out += charts.el("rect", x=q25, y=mid - 13, width=max(q75 - q25, 1), height=26,
                         class_="box")  # fmt: skip
        out += charts.el("line", x1=q50, x2=q50, y1=mid - 17, y2=mid + 17, class_="median")
    return charts.svg(160, "Further decline after the matches and after every past week", out,
                      480, "chart small")  # fmt: skip


def view(d: AppData, folder: Path, score: ScoreId, pick: int) -> dict[str, object] | None:
    """Return what the page shows with match number `pick` (from 1) highlighted, or None when
    the app's files were last built before this page existed."""
    path = folder / ANALOGS
    if not path.exists():
        return None
    a = json.loads(path.read_text(encoding="utf-8"))
    matches: list[Match] = a["matches"]
    if not matches:
        return {"matches": [], "notice": NO_SKILL}
    i = min(pick, len(matches)) - 1
    rows = []
    for k, m in enumerate(matches):
        fell, seen = followed(m)
        rows.append({
            "n": k + 1, "week": m["week"], "peak": f"{pd.Timestamp(m['peak']):%b %Y} peak",
            "depth": num(-100 * m["depth"], 0, True, "%"), "tier": TIERS[m["tier"]],
            "part": m["part"], "tags": ", ".join(TAGS[t] for t in m["tags"]),
            "similarity": num(m["similarity"]), "clock": clock(m["from_peak"], m["from_low"]),
            "followed": fell, "seen": seen,
        })  # fmt: skip

    def span(q: Sequence[float], lo: int, hi: int) -> str:
        return f"{100 * q[lo]:.1f} to {100 * q[hi]:.1f}%"

    level = float(d.scores[score]["score"].loc[d.weeks[-1]])
    return {
        "matches": rows, "pick": rows[i], "notice": NO_SKILL, "verdict": verdict(matches),
        "score": score, "scores": [(s, NAMES[s]) for s in OWN_SCORES],
        "kind": "calm" if score in ("bottoming", "rebound") else charts.state_class(level),
        "paths": paths_chart(d, matches, i, score),
        "falls": falls_chart(a["falls"], a["benchmark"]),
        "ranges": [
            (name, num(100 * q[2], unit="%"), span(q, 1, 3), span(q, 0, 4))
            for name, q in (("These matches", a["falls"]), ("Every past week", a["benchmark"]))
        ],
        "cut": sum(m["cut"] for m in matches), "none": sum(m["weeks_seen"] == 0 for m in matches),
        "differs": [difference(f, g) for f, g in matches[i]["differs"]],
        "reading": [
            ("Past declines compared", num(float(a["candidates"]), 0)),
            ("Best similarity", num(a["best"])), ("Typical similarity", num(a["typical"])),
        ],
    }  # fmt: skip
