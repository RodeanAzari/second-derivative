"""What each page of the web app shows, read from the files `sd ui-data` writes.

Every function takes the week it stands on and reads only that week and earlier ones, so the
dashboard and the time machine are the same code (§19.1). The one exception, `followed`, says
what came after, and only the time machine's closed panel calls it. Nothing here compares a
score with an outcome: no test is computed on any week (spec/decisions.md 2026-12-25).
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from markupsafe import Markup

from second_derivative.analog.events import Decline, declines_from_highs
from second_derivative.backtest import readouts_report as rr
from second_derivative.backtest.labels import CORRECTION, add_months, drawdown_label
from second_derivative.backtest.readouts_report import SCORES
from second_derivative.errors import DataError
from second_derivative.indicators.normalize import expanding_percentile
from second_derivative.scores.readout import base_rate_as_of
from second_derivative.web import charts
from second_derivative.web.build import MEMBERS, META, OWN_SCORES, RECESSION, read_frame

RANGES = {"6m": 26, "1y": 52, "2y": 104, "5y": 260, "10y": 520, "max": None}
HEAT_WEEKS = 16
REST_DEPTH = 0.10  # Bottoming and Rebound rest above this fall from the high (spec/12)
# The pages' names. Correction Risk's rank showed no skill at predicting falls, so it is shown as
# what it is, how unusual conditions are (owner, spec/decisions.md 2026-12-29).
INDEX = "Conditions index"
NAMES = {**rr.NAMES, "correction_risk": INDEX}
# Recession Risk is a chance from the yield curve alone (owner, spec/decisions.md 2026-12-29).
# The average of its indicators only finds similar past weeks, and goes by another name there.
CHANCE = "recession_risk"
MATCHED = {**NAMES, CHANCE: "Recession conditions"}
CAVEAT = "one input, not yet tested after 1999"
RESTING = ("bottoming", "rebound")
EVENTS = {
    "correction_risk": "S&P 500 down 10% or Nasdaq down 15% within 12 months",
    "recession_risk": "a recession starting within 12 months",
    "bottoming": "the low of a decline being near",
    "rebound": "a recovery from a decline holding",
}
CATEGORIES = {
    "credit": "Credit and conditions", "liquidity": "Liquidity and funding",
    "monetary": "Rates, inflation, energy", "valuation": "Valuation and capex",
    "earnings": "Earnings", "leverage": "Leverage and positioning",
    "breadth": "Breadth and trend", "sentiment": "Sentiment and volatility",
    "theme": "Theme stress", "macro": "Macro and labor",
    "consumer_global": "Consumer and global", "insiders": "Insiders",
}  # fmt: skip
FRAGILE = {
    "calm": "Calm: neither the slow vulnerabilities nor the fast triggers are high.",
    "fragile": "Fragile: slow vulnerabilities are high, but the fast triggers are not.",
    "triggered": "Triggered: fast signals are high, without high vulnerabilities behind them.",
    "fragile_and_triggered": "Fragile and triggered: both slow and fast signals are high.",
}


class NoData(DataError):
    """The app's folder lacks a file this version of the app needs."""


@dataclass(frozen=True)
class AppData:
    """The app's files, read once."""

    meta: Mapping[str, object]
    readouts: Mapping[str, pd.DataFrame]
    scores: Mapping[str, pd.DataFrame]
    prices: pd.DataFrame
    usrec: pd.Series
    recession: pd.DataFrame
    members: Mapping[str, list[dict[str, object]]]

    @cached_property
    def weeks(self) -> pd.DatetimeIndex:
        """Return the weeks on which Correction Risk is published."""
        level = self.readouts["correction_risk"]["level"]
        return pd.DatetimeIndex(level.index[level.notna()])

    @cached_property
    def spx(self) -> pd.Series:
        """Return the S&P 500's daily closes."""
        return self.prices["spx"].dropna()

    @cached_property
    def categories(self) -> dict[str, pd.DataFrame]:
        """Return each score's category levels as percentiles of their own history so far."""
        out = {}
        for s, frame in self.scores.items():
            cats = frame.filter(like="cat:")
            out[s] = cats.apply(expanding_percentile).rename(columns=lambda c: str(c)[4:])
        return out

    @cached_property
    def fall_rates(self) -> pd.DataFrame:
        """Return, on each week, the share (%) of the weeks known by then that were followed by
        a fall of 10% (Nasdaq: 15%) within 1, 3 and 12 months (columns)."""
        normal = self.readouts["correction_risk"]["normal_level"]
        weeks = pd.DatetimeIndex(normal.index)
        ndx = self.prices["ndx"].dropna()
        rates = {}
        for h in (1, 3):
            labels = drawdown_label(self.spx, ndx, CORRECTION, h).reindex(weeks)
            over = pd.Series(add_months(weeks, h), index=weeks)
            rates[h] = base_rate_as_of(labels, over)
        return pd.DataFrame({**rates, 12: normal})

    def table(self, score: str) -> pd.DataFrame:
        """Return the weekly read-outs of `score` as the pages show it."""
        return self.recession if score == CHANCE else self.readouts[score]

    def week(self, day: date | None) -> pd.Timestamp:
        """Return the last published week at or before `day` (the first one if `day` is earlier)."""
        if day is None:
            return self.weeks[-1]
        i = int(self.weeks.searchsorted(pd.Timestamp(day), side="right")) - 1
        return self.weeks[max(i, 0)]


def load(folder: Path) -> AppData:
    """Read the app's files from `folder`."""
    if not all((folder / f).exists() for f in (META, RECESSION)):
        raise NoData(f"{folder}: no app data; run `uv run sd ui-data`")
    return AppData(
        json.loads((folder / META).read_text(encoding="utf-8")),
        {s: read_frame(folder / "readouts" / f"{s}.parquet") for s in SCORES},
        {s: read_frame(folder / "scores" / f"{s}.parquet") for s in OWN_SCORES},
        read_frame(folder / "prices.parquet"),
        read_frame(folder / "usrec.parquet")["usrec"],
        read_frame(folder / RECESSION),
        json.loads((folder / MEMBERS).read_text(encoding="utf-8")),
    )


def ordinal(x: float) -> str:
    """Return 89 as "89th"."""
    n = round(x)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def num(x: object, digits: int = 1, sign: bool = False, unit: str = "") -> str:
    """Return a number for display, or a dash when it is unknown."""
    if not isinstance(x, int | float | np.floating) or np.isnan(x):
        return "\u2013"
    return (charts.signed(float(x), digits) if sign else f"{x:,.{digits}f}") + unit


def percent(x: float) -> str:
    """Return a chance in whole percent, never as certain or impossible."""
    return "<1%" if x < 1 else ">99%" if x > 99 else num(x, 0, unit="%")


def state(
    score: str, level: float, below_high: float, normal: float = charts.NORMAL
) -> tuple[str, str]:
    """Return a score's state in words and its colour class (spec/12 "Colour follows state")."""
    if np.isnan(level):
        return "Not published", "none"
    if score in RESTING and below_high < REST_DEPTH - 1e-12:
        return "Resting", "none"
    # Bottoming and Rebound are never drawn in the risk colour.
    risk = "calm" if score in RESTING else "risk"
    if level >= normal + charts.STEP:
        return "Elevated", risk
    return ("Below normal" if level <= normal - charts.STEP else "Near normal"), "calm"


def verdict(row: pd.Series, past: bool) -> str:
    """Return one sentence on the Conditions index from its level, slope and acceleration."""
    level, slope, accel = (float(row[k]) for k in ("level", "slope_13w", "acceleration"))
    is_, has = ("was", "had") if past else ("is", "has")
    if np.isnan(level):
        return f"The {INDEX} {is_} not published this week."
    where = ("well above" if level >= 80 else "above" if level >= charts.ELEVATED
             else "below" if level <= 40 else "near")  # fmt: skip
    first = f"The {INDEX} {is_} {where} its normal level"
    if np.isnan(slope) or slope == 0:
        return first + "."
    move = "risen" if slope > 0 else "fallen"
    pace = (
        ""
        if np.isnan(accel)
        else ", faster than before"
        if accel * slope > 0
        else ", but more slowly than before"
    )
    joint = "and" if (slope > 0) == (level >= charts.NORMAL) else "but"
    return f"{first}, {joint} {has} {move} over 13 weeks{pace}."


def _row(frame: pd.DataFrame, week: pd.Timestamp) -> "pd.Series[float]":
    """Return one week's row (`week` is on the frame's index)."""
    return frame.loc[:week].iloc[-1]


def declines(d: AppData, week: pd.Timestamp) -> list[Decline]:
    """Return the S&P 500's falls of 10% or more from a high, as known on `week`."""
    return declines_from_highs(d.spx.loc[:week], min_depth=0.10)


def market(d: AppData, week: pd.Timestamp) -> dict[str, object]:
    """Return the S&P 500's level and its distance from its high on `week`."""
    spx = d.spx.loc[:week]
    below = 1.0 - float(spx.iloc[-1]) / float(spx.max())
    words = "at its high" if below < 0.0005 else f"{100 * below:.1f}% below its high"
    return {"level": f"{spx.iloc[-1]:,.0f}", "below": below, "words": words}


def score_row(d: AppData, score: str, week: pd.Timestamp) -> dict[str, object]:
    """Return one row of the All scores table."""
    t = d.table(score).loc[:week]
    r = t.iloc[-1]
    level, chance = float(r["level"]), score == CHANCE
    normal = float(r["normal_level"]) if chance else charts.NORMAL
    word, kind = state(score, level, float(str(market(d, week)["below"])), normal)
    rests = word == "Resting"
    return {
        "id": score, "name": NAMES[score], "event": EVENTS[score],
        "level": percent(level) if chance else num(level), "note": CAVEAT if chance else "",
        "vs": "\u2013" if rests else num(level - normal, sign=True),
        "d1": num(r["change_1w"], sign=True), "d4": num(r["change_4w"], sign=True),
        "d13": num(r["change_13w"], sign=True), "slope": num(r["slope_13w"], 2, True),
        "accel": num(r["acceleration"], 2, True), "state": word, "kind": kind,
        "base": num(r["normal_level"], 0, unit="%"),
        "spark": charts.sparkline(t["level"].iloc[-26:], kind, normal),
    }  # fmt: skip


def reading(d: AppData, score: str, week: pd.Timestamp) -> list[tuple[str, str]]:
    """Return the reading table of one score: (what, value) rows."""
    r = _row(d.readouts[score], week)
    streak, tops = float(r["streak"]), float(r["percentile_pre_top"])
    level = float(r["level"])
    rests = state(score, level, float(str(market(d, week)["below"])))[0] == "Resting"
    above = np.nan if rests else level - charts.NORMAL
    rows = [
        ("Above or below normal (50)", num(above, sign=True)),
        ("Change, 1 week", num(r["change_1w"], sign=True)),
        ("Change, 4 weeks", num(r["change_4w"], sign=True)),
        ("Change, 13 weeks", num(r["change_13w"], sign=True)),
        ("Slope, 13 weeks", num(r["slope_13w"], 2, True, " /wk")),
        ("Acceleration, against 13 weeks earlier", num(r["acceleration"], 2, True, " /wk")),
        ("Weeks falling in a row" if streak < 0 else "Weeks rising in a row", num(abs(streak), 0)),
        ("Against the year before past market tops",
         "\u2013" if np.isnan(tops) else ordinal(tops)),
        ("How often the event followed, any week", num(r["normal_level"], 0, unit="%")),
    ]  # fmt: skip
    if score == "correction_risk":
        rows.pop()  # it stands beside the score with its shorter horizons (`falls`)
    rows.append(("Coverage of inputs, by weight", num(100 * float(r["coverage"]), 0, unit="%")))
    return rows


def chance_reading(d: AppData, week: pd.Timestamp) -> list[tuple[str, str]]:
    """Return the reading table of Recession Risk: (what, value) rows."""
    r = _row(d.recession, week)
    return [
        ("How often the event followed, any week", num(r["normal_level"], 0, unit="%")),
        ("Above or below that, points", num(r["level"] - r["normal_level"], sign=True)),
        ("Change, 4 weeks", num(r["change_4w"], sign=True)),
        ("Change, 13 weeks", num(r["change_13w"], sign=True)),
        ("Slope, 13 weeks", num(r["slope_13w"], 2, True, " /wk")),
        ("Acceleration, against 13 weeks earlier", num(r["acceleration"], 2, True, " /wk")),
        ("10-year minus 3-month Treasury yield", num(r["curve"], 2, True, " points")),
    ]


def falls(d: AppData, week: pd.Timestamp) -> list[tuple[str, str]]:
    """Return how often a fall followed within each horizon, as known on `week`."""
    r = _row(d.fall_rates, week)
    deep = _row(d.readouts["bear_risk"], week)["normal_level"]
    rows = [(f"Within {h} month{'s' if h > 1 else ''}", num(r[h], 0, unit="%")) for h in (1, 3, 12)]
    return [*rows, ("Twice as deep, within 12 months", num(deep, 0, unit="%"))]


def moved(d: AppData, score: str, week: pd.Timestamp) -> list[dict[str, object]]:
    """Return each category's points in this week's change, largest rise first."""
    r = _row(d.readouts[score], week).filter(like="moved_").astype("float64").dropna()
    pct = _row(d.categories[score], week)
    top = max(float(r.abs().max()) if len(r) else 0.0, 1e-9)
    out: list[dict[str, object]] = []
    for k, v in r.sort_values(ascending=False).items():
        cat = str(k).removeprefix("moved_")
        zero = abs(v) < 0.05
        w = 0 if zero else max(round(48 * abs(v) / top), 1)
        out.append({"name": CATEGORIES[cat], "points": num(0.0 if zero else v, sign=True),
                    "kind": "none" if zero else "risk" if v > 0 else "calm",
                    "x": 50 if v > 0 else 50 - w, "w": w, "pct": num(pct[cat], 0)})  # fmt: skip
    return out


def heat(d: AppData, score: str, week: pd.Timestamp) -> dict[str, object]:
    """Return the category stress rows: a step of 0 to 4 per week, by fifths of the percentile."""
    frame = d.categories[score].loc[:week].iloc[-HEAT_WEEKS:]
    rows = []
    for cat in frame.iloc[-1].sort_values(ascending=False).index:
        steps = [(None if np.isnan(v) else min(int(v // 20), 4)) for v in frame[cat]]
        rows.append(
            {"name": CATEGORIES[str(cat)], "cells": steps, "last": num(frame[cat].iloc[-1], 0)}
        )
    return {"rows": rows, "first": f"{frame.index[0]:%b %-d}", "last": f"{frame.index[-1]:%b %-d}"}


def indicators(d: AppData, score: str, week: pd.Timestamp) -> list[dict[str, object]]:
    """Return the indicators behind a score: percentile (100 = most risk), its change over four
    weeks and its share of the score, largest share first."""
    t = d.scores[score].loc[:week]
    now = t.iloc[-1]
    before = t.iloc[-5] if len(t) > 4 else now * np.nan
    # A category's weight is shared by the members that had a value; the parts add up to `raw`.
    total = float(now["raw"])
    out = []
    for m in d.members[score]:
        # The files hold the indicator's own percentile; the score turns those whose low values
        # are the warning (scores/composite.py `build`).
        turned = m["sign"] == -1
        own_pct, own_before = float(now[f"pct:{m['id']}"]), float(before[f"pct:{m['id']}"])
        pct, was = (100.0 - own_pct, 100.0 - own_before) if turned else (own_pct, own_before)
        part = float(now[f"part:{m['id']}"])
        kind = "none" if np.isnan(pct) else "risk" if pct >= charts.ELEVATED else "calm"
        out.append({
            "id": m["id"], "name": m["name"], "category": CATEGORIES[str(m["category"])],
            "pct": num(pct, 0), "d4": num(pct - was, 0, True), "turned": turned,
            "share": num(100 * part / total, 0, unit="%"), "kind": kind,
            "bar": 0 if np.isnan(pct) else round(pct), "sort": -1.0 if np.isnan(part) else part,
        })  # fmt: skip
    return sorted(out, key=lambda r: -float(str(r["sort"])))


def figure(d: AppData, score: str, week: pd.Timestamp, span: str, full: bool = True) -> Markup:
    """Return the score's figure over the `span` up to `week`."""
    n = RANGES[span]
    t = d.table(score).loc[:week]
    t = t.loc[t["level"].first_valid_index() :]
    t = t if n is None else t.iloc[-(n + 1) :]
    index = d.spx.reindex(t.index, method="ffill")
    past = declines(d, week)
    if not full:
        return charts.one_trace(t, index, past, NAMES[score])
    return charts.three_trace(
        t, index, past, NAMES[score], EVENTS[score] if score == CHANCE else None
    )


def fragile(d: AppData, score: str, week: pd.Timestamp) -> dict[str, str] | None:
    """Return the fragile-or-triggered split of the Conditions index, or None."""
    r = _row(d.readouts[score], week)
    state_ = str(r.get("fragile_state"))
    if state_ not in FRAGILE:
        return None
    return {"words": FRAGILE[state_], "slow": num(r["vulnerability"], 0),
            "fast": num(r["trigger"], 0)}  # fmt: skip


def snapshot(d: AppData, week: pd.Timestamp, span: str, past: bool) -> dict[str, object]:
    """Return everything the dashboard shows on `week`."""
    r = _row(d.readouts["correction_risk"], week)
    level = float(r["level"])
    rows = [score_row(d, s, week) for s in OWN_SCORES]
    return {
        "week": week, "span": span, "ranges": list(RANGES), "market": market(d, week),
        "verdict": verdict(r, past), "level": num(level), "kind": charts.state_class(level),
        "rank": ordinal(level), "since": d.weeks[0].year, "rows": rows,
        "recession": next(x for x in rows if x["id"] == "recession_risk"),
        "reading": reading(d, "correction_risk", week), "falls": falls(d, week),
        "figure": figure(d, "correction_risk", week, span),
        "moved": moved(d, "correction_risk", week), "change": num(r["change_1w"], sign=True),
        "heat": heat(d, "correction_risk", week), "fragile": fragile(d, "correction_risk", week),
        "coverage": num(100 * float(r["coverage"]), 0, unit="%"),
    }  # fmt: skip


def past_declines(d: AppData) -> list[tuple[str, str]]:
    """Return (week before the peak, words) for each decline of 10% or more, newest first."""
    out = []
    for x in declines_from_highs(d.spx, min_depth=0.10):
        if x.peak >= d.weeks[0]:
            words = f"{x.peak:%b %Y} peak, S&P {charts.signed(-100 * x.depth, 0)}%"
            out.append((f"{d.week(x.peak.date()):%Y-%m-%d}", words))
    return out[::-1]


def followed(d: AppData, week: pd.Timestamp) -> dict[str, object]:
    """Return what the S&P 500 and the economy did in the 12 months after `week`."""
    end = week + pd.DateOffset(months=12)
    c = d.spx.loc[week:end]
    start = float(c.iloc[0])
    worst = float(c.min()) / start - 1.0

    def hit(depth: float) -> str:
        below = c[c <= start * (1.0 - depth) + 1e-9]
        return (
            f"yes, by {below.index[0]:%-d %B %Y}"
            if len(below)
            else ("not yet" if d.spx.index[-1] < end else "no")
        )

    rec = d.usrec.loc[:end]
    starts = rec.index[(rec == 1) & (rec.shift(1) == 0)]
    after = [s for s in starts if s > week]
    return {
        "whole": d.spx.index[-1] >= end,
        "rows": [
            ("Down 10% or more from this date", hit(0.10)),
            ("Down 20% or more from this date", hit(0.20)),
            ("First month of a recession", f"{after[0]:%B %Y}" if after else "none dated"),
            ("Worst point against this date", num(100 * worst, 0, True, "%")),
            ("S&P 500 at the end", num(100 * (float(c.iloc[-1]) / start - 1.0), 0, True, "%")),
        ],
        "chart": charts.what_followed(c, 0.9 * start),
    }  # fmt: skip
