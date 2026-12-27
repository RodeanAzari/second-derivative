"""The Volatility pages of the web app: outlook and level calculator (spec/20.6 to 20.8).

They show the last reading the daily job logged, with the surfaces it saved, and compute no
forecast of their own: what the owner sees is what the record holds. Reduced as spec/20.6 says
while the published model is `vol_implied`: no usual size, percentile or words for the gap.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from markupsafe import Markup

from second_derivative import livelog
from second_derivative.errors import DataError
from second_derivative.volatility import daily as vd
from second_derivative.volatility import touch as vt
from second_derivative.web import charts
from second_derivative.web.build import VOLATILITY, read_frame

WINDOWS = {9: "About 1 week", 30: "1 month", 93: "3 months"}
SESSIONS_A_YEAR = 252  # config/volatility.yaml
LEVEL_CHIPS = (-20.0, -10.0, -7.0, -5.0, -3.0, 3.0, 5.0, 10.0)
YEARS_SHOWN = 2
DASH = "\u2013"
SOURCE = "Option prices, less their usual premium,"


@dataclass(frozen=True)
class Window:
    """One window of the logged reading, in volatility points."""

    days: int
    forecast: float
    low: float | None
    high: float | None
    range_shown: bool
    implied: float | None
    index: str
    stand_in: bool


@dataclass(frozen=True)
class VolData:
    """The last logged reading, its surfaces, and the daily history behind the charts."""

    as_of: date
    windows: tuple[Window, ...]
    model: vt.Surface
    option: vt.Surface | None
    history: pd.DataFrame  # implied_<days> and realised_<days>, one row per session
    logged: pd.Series  # every logged 30-day forecast
    close: float
    closes: pd.Series


def _points(variance: object) -> float | None:
    return None if variance is None else 100.0 * float(np.sqrt(float(str(variance))))


def _windows(entry: Mapping[str, livelog.JsonValue]) -> tuple[Window, ...]:
    out = []
    payload = cast(dict[str, livelog.JsonValue], entry["payload"])
    for w in cast(list[dict[str, livelog.JsonValue]], payload["windows"]):
        implied = cast(dict[str, livelog.JsonValue] | None, w["implied"])
        forecast = _points(w["median_variance"])
        if forecast is None:
            raise DataError(f"live log: no forecast in the reading of {entry['as_of']}")
        out.append(
            Window(
                days=int(str(w["calendar_days"])),
                forecast=forecast,
                low=_points(w["low_variance"]),
                high=_points(w["high_variance"]),
                # The first entry (2026-12-18) predates this field; no range was withheld then.
                range_shown=bool(w.get("range_shown", True)),
                implied=None if implied is None else float(str(implied["value_pct"])),
                index="" if implied is None else str(implied["series"]).split(":")[1],
                stand_in=implied is not None and bool(implied["stand_in"]),
            )
        )
    return tuple(out)


def load(data_dir: Path, folder: Path, spx: pd.Series) -> VolData | None:
    """Return the last logged reading, or None before the first one. Raise `DataError` if the
    log's chain is broken or the saved surface is not the one the log names."""
    entries = [e for e in livelog.read(livelog.log_path(data_dir)) if e["kind"] == vd.LIVE_KIND]
    if not entries:
        return None
    last = max(entries, key=lambda e: str(e["as_of"]))
    as_of = date.fromisoformat(str(last["as_of"]))
    path = vd.surface_path(data_dir, as_of)
    vd.check_surface(path, last)
    windows = _windows(last)
    stand_in = "; the 30-day VIX stands in for a missing index"
    note = vt.OPTION_NOTE + (stand_in if any(w.stand_in for w in windows) else "")
    model, option = vd.load_surfaces(path, as_of, note)
    logged = pd.Series(
        {pd.Timestamp(str(e["as_of"])): next(w.forecast for w in _windows(e) if w.days == 30)
         for e in entries}
    ).sort_index()  # fmt: skip
    closes = spx.loc[: pd.Timestamp(as_of)]
    history = read_frame(folder / VOLATILITY)
    return VolData(as_of, windows, model, option, history, logged,
                   float(closes.iloc[-1]), closes)  # fmt: skip


def _num(x: float | None, digits: int = 1, sign: bool = False) -> str:
    if x is None or np.isnan(x):
        return DASH
    return charts.signed(x, digits) if sign else f"{x:,.{digits}f}"


def chance(p: float) -> str:
    """Return a chance in percent; a simulated 0 or 1 is not a certainty."""
    if np.isnan(p):
        return DASH
    if p < 0.001:
        return "under 0.1%"
    return "over 99.9%" if 0.999 < p < 1.0 else f"{100 * p:.1f}%" if p < 0.1 else f"{100 * p:.0f}%"


def _realised(v: VolData, days: int) -> float:
    known = v.history[f"realised_{days}"].loc[: pd.Timestamp(v.as_of)]
    return float(known.iloc[-1]) if len(known) else float("nan")


def verdict(w: Window, realised: float) -> str:
    """Return the next month against the last one, and against option prices. It says where the
    figure comes from: the forecast has no tested skill beyond option prices."""
    diff = w.forecast - realised
    if np.isnan(realised):
        first = f"The 30-day volatility forecast is {w.forecast:.1f}%."
    elif abs(diff) < 1.0:
        first = f"{SOURCE} point to a month about as rough as the last one."
    else:
        first = (
            f"{SOURCE} point to a {'rougher' if diff > 0 else 'calmer'} month than the last one."
        )
    if w.implied is None:
        return first
    gap = w.implied - w.forecast
    where = "above" if gap >= 0 else "below"
    return f"{first} As quoted, they sit {abs(gap):.1f} points {where} that."


def outlook(v: VolData, newest_close: date) -> dict[str, object]:
    """Return what the outlook page shows."""
    rows = []
    for w in v.windows:
        span = (f"{w.low:.1f} to {w.high:.1f}" if w.low is not None and w.high is not None
                else "withheld" if not w.range_shown else DASH)  # fmt: skip
        rows.append({
            "name": WINDOWS[w.days], "sub": f"{w.days} days, to {v.as_of + timedelta(w.days)}",
            "forecast": _num(w.forecast), "range": span, "realised": _num(_realised(v, w.days)),
            "implied": _num(w.implied), "index": w.index + (" (stand-in)" if w.stand_in else ""),
            "gap": _num(None if w.implied is None else w.implied - w.forecast, sign=True),
        })  # fmt: skip
    month = next(w for w in v.windows if w.days == 30)
    main = next(r for r, w in zip(rows, v.windows, strict=True) if w.days == 30)
    daily = month.forecast / float(np.sqrt(SESSIONS_A_YEAR))
    return {
        "as_of": v.as_of, "late": newest_close if newest_close > v.as_of else None, "rows": rows,
        "verdict": verdict(month, _realised(v, 30)), "level": main["forecast"],
        "withheld": any(not w.range_shown for w in v.windows),
        "reading": [
            ("Likely range (80%)", main["range"]),
            ("Realised, last 30 days", main["realised"]),
            (f"Implied, what options price ({month.index or 'no index'})", main["implied"]),
            ("Gap, implied minus forecast", main["gap"]),
            ("A typical day at this level", f"about \u00b1{daily:.1f}%"),
        ],
        "figure": history_chart(v, month),
    }  # fmt: skip


def history_chart(v: VolData, month: Window) -> Markup:
    """Return two years of implied and realised 30-day volatility, every logged forecast, and
    the forecast for the next 30 days with its likely range."""
    end = pd.Timestamp(v.as_of)
    h = v.history.loc[end - pd.DateOffset(years=YEARS_SHOWN) : end]
    implied, realised = h["implied_30"], h["realised_30"]
    now, top, bottom = 700.0, 34.0, 310.0
    tops = [implied.max(), realised.max(), month.high or 0.0, month.forecast, 10.0]
    hi = charts.nice_range(0, float(np.nanmax(tops)))[1]
    y = charts.linear(0, hi, bottom, top)
    x = charts.linear(h.index[0].toordinal(), end.toordinal(), charts.LEFT, now)
    xs = [x(d.toordinal()) for d in h.index]
    el = charts.el
    out = charts.grid(y, [hi * k / 4 for k in range(5)], lambda t: f"{t:g}")
    out += el("text", "Volatility, annualised %", x=charts.LEFT, y=20, class_="ptitle")
    out += el("rect", x=now, y=top, width=charts.RIGHT - now, height=bottom - top, class_="ahead")
    if month.low is not None and month.high is not None:
        out += el("rect", x=now, y=f"{y(month.high):.1f}", width=charts.RIGHT - now,
                  height=f"{y(month.low) - y(month.high):.1f}", class_="range")  # fmt: skip
    out += el("path", d=charts.path(xs, [y(t) for t in realised]), class_="line index")
    out += el("path", d=charts.path(xs, [y(t) for t in implied]), class_="line implied")
    for day, value in v.logged.loc[h.index[0] : end].items():
        out += el("circle", cx=f"{x(pd.Timestamp(str(day)).toordinal()):.1f}",
                  cy=f"{y(float(value)):.1f}", r=2.2, class_="dot slope")  # fmt: skip
    out += el("text", "next 30 days", x=750, y=top + 16, text_anchor="middle", class_="axis")
    tags = [("forecast", month.forecast, "slope")]
    if month.implied is not None:
        tags.append(("implied", month.implied, "accel"))
    if len(realised) and not np.isnan(realised.iloc[-1]):
        tags.append(("last 30 d", float(realised.iloc[-1]), "indexed"))
    for _, value, kind in tags[:2]:
        out += el("line", x1=now, x2=charts.RIGHT, y1=f"{y(value):.1f}", y2=f"{y(value):.1f}",
                  class_=f"line {'slope' if kind == 'slope' else 'implied'}")  # fmt: skip
    out += charts.tags(
        [(y(value), f"{value:.1f}", name, kind) for name, value, kind in tags], top, bottom
    )
    for t, label in charts.date_ticks(h.index[0], end):
        px = x(t.toordinal())
        if charts.LEFT + 12 <= px <= now - 20:
            out += el("line", x1=f"{px:.1f}", x2=f"{px:.1f}", y1=bottom, y2=bottom + 4,
                      class_="tick")  # fmt: skip
            out += el("text", label, x=f"{px:.1f}", y=bottom + 19, text_anchor="middle",
                      class_="axis num")  # fmt: skip
    label = f"30-day volatility of the S&P 500, two years to {v.as_of}: implied, realised, forecast"
    return charts.svg(336, label, out)


def quantiles(s: vt.Surface, probs: tuple[float, ...]) -> np.ndarray:
    """Return the levels (percent from the last close) the close is below with each probability,
    one row per date, from the surface's chances of finishing beyond each level. NaN where the
    quantile lies outside the surface's levels."""
    levels = s.levels_pct
    keep = levels != 0
    out = np.full((len(s.dates), len(probs)), np.nan)
    for j in range(len(s.dates)):
        below = np.where(levels < 0, s.finish[:, j], 1.0 - s.finish[:, j])[keep]
        below = np.maximum.accumulate(below)
        for k, p in enumerate(probs):
            if below[0] <= p <= below[-1]:
                out[j, k] = np.interp(p, below, levels[keep])
    return out


def fan_chart(v: VolData, level: float, on: date) -> Markup:
    """Return where the index could close: the model's middle half and 80%, the option-priced
    80% as an outline, and the chosen level and date."""
    top, bottom, el = 34.0, 330.0, charts.el
    past = v.closes.iloc[-28:]
    model = quantiles(v.model, (0.1, 0.25, 0.75, 0.9))
    option = quantiles(v.option, (0.1, 0.9)) if v.option is not None else None
    reach = [abs(level), float(np.nanmax(np.abs(model)))]
    reach.append(float(np.nanmax(np.abs(100 * (past / v.close - 1.0)))))
    if option is not None:
        reach.append(float(np.nanmax(np.abs(option))))
    span = 5.0 * float(np.ceil((max(reach) + 0.5) / 5.0))
    y = charts.linear(-span, span, bottom, top)
    x = charts.linear(past.index[0].toordinal(), v.model.dates[-1].toordinal(), charts.LEFT,
                      charts.RIGHT)  # fmt: skip
    start = pd.Timestamp(v.as_of)
    xs = [x(start.toordinal()), *(x(d.toordinal()) for d in v.model.dates)]

    def edge(q: np.ndarray) -> list[float]:
        return [y(0.0), *(y(float(t)) for t in q)]

    def area(low: np.ndarray, high: np.ndarray, kind: str) -> Markup:
        up, down = edge(high), edge(low)
        points = [*zip(xs, up, strict=True), *reversed(list(zip(xs, down, strict=True)))]
        points = [(a, b) for a, b in points if not np.isnan(b)]
        d = "M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in points) + "Z"
        return el("path", d=d, class_=kind)

    step = 5 if span <= 15 else 10
    marks = [float(m) for m in range(-int(span // step) * step, int(span) + 1, step)]
    out = charts.grid(y, marks, lambda m: f"{v.close * (1 + m / 100):,.0f}")
    for m in marks:
        out += el("text", "0%" if m == 0 else charts.signed(m, 0) + "%", x=charts.RIGHT + 8,
                  y=f"{y(m) + 4:.1f}", class_="axis num")  # fmt: skip
    out += area(model[:, 0], model[:, 3], "range") + area(model[:, 1], model[:, 2], "range")
    if option is not None:
        for k in range(2):
            out += el("path", d=charts.path(xs, edge(option[:, k])), class_="line implied")
    before = [y(100 * (float(c) / v.close - 1.0)) for c in past]
    out += el("path", d=charts.path([x(d.toordinal()) for d in past.index], before),
              class_="line index")  # fmt: skip
    out += el("line", x1=f"{xs[0]:.1f}", x2=f"{xs[0]:.1f}", y1=top, y2=bottom, class_="cursor")
    out += el("text", "last close", x=f"{xs[0] - 6:.1f}", y=top + 12, text_anchor="end",
              class_="axis")  # fmt: skip
    px, py = x(on.toordinal()), y(level)
    out += el("line", x1=f"{xs[0]:.1f}", x2=charts.RIGHT, y1=f"{py:.1f}", y2=f"{py:.1f}",
              class_="chosen")  # fmt: skip
    out += el("line", x1=f"{px:.1f}", x2=f"{px:.1f}", y1=top, y2=bottom, class_="chosen")
    out += el("circle", cx=f"{px:.1f}", cy=f"{py:.1f}", r=4.5, class_="dot chosenpoint")
    label = f"{v.close * (1 + level / 100):,.0f} by {on:%-d %b}"
    left = px > 640
    out += el("text", label, x=f"{px + (-10 if left else 10):.1f}", y=f"{py - 9:.1f}",
              text_anchor="end" if left else "start", class_="axis chosenlabel")  # fmt: skip
    for t in pd.date_range(past.index[0], v.model.dates[-1], freq="MS"):
        tx = x(t.toordinal())
        if tx >= charts.LEFT + 12:
            out += el("line", x1=f"{tx:.1f}", x2=f"{tx:.1f}", y1=bottom, y2=bottom + 4,
                      class_="tick")  # fmt: skip
            out += el("text", f"{t:%-d %b}", x=f"{tx:.1f}", y=bottom + 19, text_anchor="middle",
                      class_="axis num")  # fmt: skip
    return charts.svg(356, f"Where the S&P 500 could close, to {v.model.dates[-1].date()}", out)


def _session(v: VolData, day: date) -> date:
    """Return the last session on the surface on or before `day`."""
    inside = v.model.dates[v.model.dates <= pd.Timestamp(day)]
    return (inside[-1] if len(inside) else v.model.dates[0]).date()


def calculator(v: VolData, level: float, unit: str, by: date | None) -> dict[str, object]:
    """Return the level calculator's page for a level (percent from the last close, or index
    points) and a date. A level or date outside the surface is moved to its nearest end, and
    the page says so."""
    first, last = v.model.dates[0].date(), v.model.dates[-1].date()
    low, high = float(v.model.levels_pct[0]), float(v.model.levels_pct[-1])
    asked = 100.0 * (level / v.close - 1.0) if unit == "points" else level
    pct = min(max(asked, low), high)
    day = by or v.as_of + timedelta(days=30)
    on = _session(v, day)
    notes = []
    if pct != asked:
        notes.append(f"Levels run from {low:.0f}% to +{high:.0f}% of the last close; "
                     f"showing {charts.signed(pct, 0)}%.")  # fmt: skip
    if by is not None and on != by:
        why = (
            "is outside the 93 days covered" if not first <= by <= last else "is not a trading day"
        )
        notes.append(f"{by} {why}; showing {on}.")
    mt, mf = vt.lookup(v.model, pct, on)
    ot, of = vt.lookup(v.option, pct, on) if v.option is not None else (np.nan, np.nan)
    side = "below" if pct < 0 else "above"
    points = f"{v.close * (1 + pct / 100):,.0f}"
    head = (
        "This is the last close: any later close is on one side of it or the other."
        if pct == 0
        else f"A close at or {side} {points} by {on:%-d %B}: {chance(mt)} from the model."
    )
    dates = [(WINDOWS[d], vt.last_session_within(v.model, d)) for d in vt.GRID_CALENDAR_DAYS]
    grid = [
        {"level": f"{charts.signed(m, 0)}%", "q": m, "points": f"{v.close * (1 + m / 100):,.0f}",
         "cells": [{"by": d, "m": chance(vt.lookup(v.model, m, d)[0]),
                    "o": chance(vt.lookup(v.option, m, d)[0]) if v.option is not None else DASH,
                    "on": m == pct and d == on} for _, d in dates]}
        for m in vt.GRID_LEVELS_PCT
    ]  # fmt: skip
    return {
        "as_of": v.as_of, "close": f"{v.close:,.0f}", "level": f"{pct:g}", "by": on,
        "first": first, "last": last, "notes": notes, "headline": head,
        "touch": (chance(mt), chance(ot)), "finish": (chance(mf), chance(of)),
        "reading": [
            ("Level in index points", points),
            ("Options minus model, touching",
             DASH if np.isnan(ot) else charts.signed(100 * (ot - mt)) + " points"),
            ("Trading days to the date", str(int((v.model.dates <= pd.Timestamp(on)).sum()))),
        ],
        "levels": [(f"{charts.signed(c, 0)}%", c, c == pct) for c in LEVEL_CHIPS],
        "dates": [(name, d, d == on) for name, d in dates], "grid": grid,
        "figure": fan_chart(v, pct, on), "option_note": v.option.note if v.option else "",
    }  # fmt: skip
