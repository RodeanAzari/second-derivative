"""Charts of the web app as inline SVG (spec/12 "Charts"): drawn on the server from the weekly
series, unsmoothed, on labelled axes. Colours and type come from the stylesheet's classes."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from markupsafe import Markup, escape

from second_derivative.analog.events import Decline

NORMAL = 50.0  # the middle of a percentile (config/regime.yaml `normal_level`)
STEP = 10.0  # spec/12 "Colour follows state"
ELEVATED = NORMAL + STEP
LEFT, RIGHT, WIDTH = 50.0, 800.0, 920.0
LOG_DAYS = 11 * 366  # longer charts show the index on a log axis
ROUND = (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
Scale = Callable[[float], float]


def el(tag: str, text: str | None = None, /, **attrs: object) -> Markup:
    """Return one escaped SVG element."""
    body = "".join(f' {k.rstrip("_").replace("_", "-")}="{escape(v)}"' for k, v in attrs.items())
    return Markup(f"<{tag}{body}/>") if text is None else Markup(f"<{tag}{body}>") + text + Markup(  # noqa: S704
        f"</{tag}>"
    )  # fmt: skip


def linear(lo: float, hi: float, a: float, b: float) -> Scale:
    """Return the map of [lo, hi] onto pixels [a, b]."""
    span = hi - lo if hi > lo else 1.0
    return lambda v: a + (v - lo) / span * (b - a)


def path(xs: Sequence[float], ys: Sequence[float]) -> str:
    """Return SVG path data through the points, broken where a value is missing."""
    out, pen = [], "M"
    for x, y in zip(xs, ys, strict=True):
        if np.isnan(y):
            pen = "M"
            continue
        out.append(f"{pen}{x:.1f} {y:.1f}")
        pen = "L"
    return " ".join(out)


def signed(x: float, digits: int = 1) -> str:
    """Return a number with its sign, using a real minus sign."""
    text = f"{x:+.{digits}f}"
    return text[1:] if float(text) == 0 else text.replace("-", "\u2212")


def nice_range(lo: float, hi: float, ticks: int = 4) -> tuple[float, float]:
    """Return round axis ends that hold [lo, hi] with `ticks` equal round steps."""
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / ticks
    base = 10.0 ** np.floor(np.log10(raw))
    for mult in (1.0, 1.25, 2.0, 2.5, 5.0, 10.0, 12.5, 20.0):
        step = mult * base
        start = np.floor(lo / step) * step
        if start + ticks * step >= hi - 1e-9:
            return float(start), float(start + ticks * step)
    raise ValueError("no round axis")


def date_ticks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, str]]:
    """Return 4 to 9 labelled dates between `start` and `end`."""
    days = (end - start).days
    if days <= 800:
        step = 1 if days <= 200 else 2 if days <= 400 else 3
        months = pd.date_range(start, end, freq="MS")
        return [(m, f"{m:%b %Y}" if m.month <= step else f"{m:%b}")
                for m in months if (m.month - 1) % step == 0]  # fmt: skip
    years = days / 365.25
    every = 1 if years <= 9 else 5 if years <= 40 else 10
    return [(pd.Timestamp(y, 1, 1), str(y)) for y in range(start.year + 1, end.year + 1)
            if y % every == 0]  # fmt: skip


def _tag(y: float, text: str, kind: str, top: float, bottom: float) -> Markup:
    y = min(max(y, top + 11), bottom - 11)
    box = el("rect", x=806, y=f"{y - 11:.1f}", width=54, height=22, rx=1, class_=f"tag {kind}")
    return box + el("text", text, x=833, y=f"{y + 4.5:.1f}", text_anchor="middle",
                     class_=f"tagtext {kind}")  # fmt: skip


def tags(items: Sequence[tuple[float, str, str, str]], top: float, bottom: float) -> Markup:
    """Return a named value tag at the right edge for each (pixel, value, name, kind), moved
    apart where they would cover each other."""
    order = sorted(items, key=lambda t: t[0])
    ys: list[float] = []
    for y, *_ in order:
        ys.append(max(y, ys[-1] + 24 if ys else top + 11))
    limit = bottom - 11
    for i in range(len(ys) - 1, -1, -1):
        ys[i] = min(ys[i], limit)
        limit = ys[i] - 24
    out = Markup("")
    for y, (_, value, name, kind) in zip(ys, order, strict=True):
        out += _tag(y, value, kind, top, bottom)
        out += el("text", name, x=866, y=f"{y + 4:.1f}", class_="axis")
    return out


@dataclass(frozen=True)
class Frame:
    """The time axis shared by stacked plots."""

    dates: pd.DatetimeIndex

    @property
    def x(self) -> Scale:
        """Return the map from a date's ordinal to pixels."""
        return linear(self.dates[0].toordinal(), self.dates[-1].toordinal(), LEFT, RIGHT)

    @property
    def xs(self) -> list[float]:
        """Return each date's pixel."""
        return [self.x(d.toordinal()) for d in self.dates]

    def _spans(self, declines: Sequence[Decline]) -> list[tuple[Decline, float, float]]:
        """Return each decline in view with the pixels of its peak and low."""
        out = []
        for d in declines:
            a = max(self.x(d.peak.toordinal()), LEFT)
            b = min(self.x(d.trough.toordinal()), RIGHT)
            if b > LEFT and a < RIGHT:
                out.append((d, a, b))
        return out

    def bands(self, declines: Sequence[Decline], top: float, bottom: float) -> Markup:
        """Return each decline shaded from its peak to its low."""
        out = Markup("")
        for _, a, b in self._spans(declines):
            out += el("rect", x=f"{a:.1f}", y=top, width=f"{max(b - a, 1.5):.1f}",
                       height=bottom - top, class_="band")  # fmt: skip
        return out

    def depths(self, declines: Sequence[Decline], top: float) -> Markup:
        """Return each decline's depth in words, drawn after the lines so that it stays legible."""
        out, last = Markup(""), -1e9
        for d, a, b in self._spans(declines):
            mid = min(max((a + b) / 2, LEFT + 32), RIGHT - 32)
            if mid - last > 68:
                out += el("text", f"S&P {signed(-100 * d.depth, 0)}%", x=f"{mid:.1f}", y=top + 14,
                           text_anchor="middle", class_="axis")  # fmt: skip
                last = mid
        return out

    def dates_axis(self, y: float) -> Markup:
        """Return the dated labels under the last plot."""
        out = Markup("")
        for t, label in date_ticks(self.dates[0], self.dates[-1]):
            px = self.x(t.toordinal())
            if LEFT + 12 <= px <= RIGHT + 1:
                out += el("line", x1=f"{px:.1f}", x2=f"{px:.1f}", y1=y, y2=y + 4, class_="tick")
                out += el("text", label, x=f"{px:.1f}", y=y + 19, text_anchor="middle",
                           class_="axis num")  # fmt: skip
        return out


def grid(y: Scale, values: Sequence[float], fmt: Callable[[float], str]) -> Markup:
    """Return horizontal rules at `values`, labelled on the left axis."""
    out = Markup("")
    for v in values:
        out += el("line", x1=LEFT, x2=RIGHT, y1=f"{y(v):.1f}", y2=f"{y(v):.1f}", class_="grid")
        out += el("text", fmt(v), x=LEFT - 8, y=f"{y(v) + 4:.1f}", text_anchor="end",
                   class_="axis num")  # fmt: skip
    return out


def svg(
    height: float, label: str, body: Markup, width: float = WIDTH, kind: str = "chart"
) -> Markup:
    """Return a whole chart, described by `label` for screen readers."""
    return el("svg", body, viewBox=f"0 0 {width:.0f} {height:.0f}", role="img", aria_label=label,
               class_=kind)  # fmt: skip


def index_name(f: Frame) -> str:
    """Return the words for the index axis."""
    logs = (f.dates[-1] - f.dates[0]).days > LOG_DAYS
    return "S&P 500, right axis (log)" if logs else "S&P 500, right axis"


def state_class(level: float, normal: float = NORMAL) -> str:
    """Return the colour class of a score's level: risk, calm, or none when unpublished."""
    return "none" if np.isnan(level) else "risk" if level >= normal + STEP else "calm"


def _level_plot(
    f: Frame, level: pd.Series, index: pd.Series, kind: str, top: float, bottom: float,
    normal: pd.Series | None = None,
) -> Markup:  # fmt: skip
    """Draw the level; `normal` is its normal level per week, by default the middle, 50."""
    y = linear(0, 100, bottom, top)
    usual = np.full(len(level), NORMAL) if normal is None else normal.to_numpy(dtype="float64")
    lo, hi = float(index.min()), float(index.max())
    logs = (f.dates[-1] - f.dates[0]).days > LOG_DAYS
    if logs:  # over decades a straight axis hides every early fall
        scale = linear(np.log(lo), np.log(hi), bottom, top)
        marks = [float(v) for v in ROUND if lo <= v <= hi]
    else:
        lo, hi = nice_range(lo, hi)
        scale = linear(lo, hi, bottom, top)
        marks = [lo + k * (hi - lo) / 4 for k in range(5)]

    def y2(v: float) -> float:
        return scale(float(np.log(v)) if logs else v)

    out = grid(y, (0, 25, 50, 75, 100), lambda v: f"{v:.0f}")
    for v in marks:
        out += el("text", f"{v:,.0f}", x=866, y=f"{y2(v) + 4:.1f}", class_="axis num index")
    edge = path(f.xs, [y(v + STEP) for v in usual])
    out += el("path", d=f"{edge} L{RIGHT} {top} L{LEFT} {top} Z", class_="zone")
    out += el("path", d=path(f.xs, [y(v) for v in usual]), class_="normal")
    out += el("path", d=path(f.xs, [y2(v) for v in index]), class_="line index")
    out += el("path", d=path(f.xs, [y(v) for v in level]), class_=f"line level {kind}")
    first, now = float(usual[0]), float(usual[-1])
    out += el(
        "text",
        f"Normal {'now ' if round(first) != round(now) else ''}{now:.0f}",
        x=58,
        y=f"{y(first) + 15:.1f}",
        class_="axis ref",
    )
    out += el("text", f"Elevated from {now + STEP:.0f}", x=58, y=f"{y(first + STEP) - 6:.1f}",
               class_="axis risk")  # fmt: skip
    last = float(level.iloc[-1])
    if not np.isnan(last):
        out += el("circle", cx=RIGHT, cy=f"{y(last):.1f}", r=4, class_=f"dot {kind}")
        out += _tag(y(last), f"{last:.1f}", kind, top - 11, bottom + 11)
    return out


def _signed_plot(
    f: Frame, line: pd.Series, bars: pd.Series | None, kind: str, top: float, bottom: float
) -> Markup:
    both = np.concatenate([line.to_numpy(), bars.to_numpy() if bars is not None else []])
    # A few very large weeks would flatten the rest: they are cut at the edge.
    cap = float(np.nanquantile(np.abs(both), 0.985)) if np.isfinite(both).any() else 1.0
    cap = max(cap, float(np.nanmax(np.abs(line))) if line.notna().any() else 0.0, 0.1)
    cap = nice_range(0, cap, 2)[1]
    y = linear(-cap, cap, bottom, top)
    digits = 0 if cap >= 10 else 1
    out = grid(y, (-cap, 0.0, cap), lambda v: "0" if v == 0 else signed(v, digits))
    xs = f.xs
    if bars is not None:
        w = max((RIGHT - LEFT) / len(xs) * 0.62, 0.6)
        for side, name in ((1, "up"), (-1, "down")):  # one path a side: 4,000 bars stay small
            d = "".join(
                f"M{x:.1f} {y(0):.1f}V{y(float(np.clip(v, -cap, cap))):.1f}"
                for x, v in zip(xs, bars, strict=True)
                if v * side > 0
            )
            out += el("path", d=d, stroke_width=f"{w:.1f}", class_=f"bar {name}")
    out += el("line", x1=LEFT, x2=RIGHT, y1=f"{y(0):.1f}", y2=f"{y(0):.1f}", class_="zero")
    out += el("path", d=path(xs, [y(v) for v in line]), class_=f"line {kind}")
    last = float(line.iloc[-1])
    if not np.isnan(last):
        out += _tag(y(last), signed(last, 2), kind, top - 11, bottom + 11)
    return out


def three_trace(
    table: pd.DataFrame, index: pd.Series, declines: Sequence[Decline], name: str,
    chance_of: str | None = None,
) -> Markup:  # fmt: skip
    """Return the dashboard's figure: the score's level with the S&P 500, its slope (weekly
    change and 13-week trend) and its acceleration, one row of `table` per week. A score that
    is the `chance_of` something is drawn in percent against its own `normal_level`."""
    f = Frame(pd.DatetimeIndex(table.index))
    normal = table["normal_level"] if chance_of else None
    usual = NORMAL if normal is None else float(normal.iloc[-1])
    kind = state_class(float(table["level"].iloc[-1]), usual)
    title = f"Chance of {chance_of}, %" if chance_of else "Level, percentile of its own history"
    out = f.bands(declines, 34, 310) + f.bands(declines, 358, 450)
    out += f.bands(declines, 498, 590)
    out += el("text", title, x=LEFT, y=20, class_="ptitle")
    out += el("text", index_name(f), x=RIGHT, y=20, text_anchor="end", class_="axis index")
    out += _level_plot(f, table["level"], index, kind, 34, 310, normal) + f.depths(declines, 34)
    out += el("text", "Slope: weekly change (bars) and 13-week trend (line), points a week",
               x=LEFT, y=346, class_="ptitle")  # fmt: skip
    out += _signed_plot(f, table["slope_13w"], table["change_1w"], "slope", 358, 450)
    out += el("text", "Acceleration: the slope now minus the slope 13 weeks earlier",
               x=LEFT, y=486, class_="ptitle")  # fmt: skip
    out += _signed_plot(f, table["acceleration"], None, "accel", 498, 590)
    out += el("line", x1=RIGHT, x2=RIGHT, y1=34, y2=590, class_="cursor")
    out += f.dates_axis(590)
    d = f.dates
    return svg(616, f"{name}: level, slope and acceleration, weekly from {d[0]:%B %Y} to "
                     f"{d[-1]:%B %Y}", out)  # fmt: skip


def one_trace(
    table: pd.DataFrame, index: pd.Series, declines: Sequence[Decline], name: str,
    kind: str | None = None,
) -> Markup:  # fmt: skip
    """Return the level plot alone, in the colour of `kind` (by default its last level's)."""
    f = Frame(pd.DatetimeIndex(table.index))
    out = f.bands(declines, 34, 310)
    out += el("text", index_name(f), x=RIGHT, y=20, text_anchor="end", class_="axis index")
    kind = kind or state_class(float(table["level"].iloc[-1]))
    out += _level_plot(f, table["level"], index, kind, 34, 310) + f.depths(declines, 34)
    out += f.dates_axis(310)
    return svg(336, f"{name}: level, weekly", out)


def what_followed(closes: pd.Series, floor: float) -> Markup:
    """Return the S&P 500 after a date, with the level 10% below the start marked."""
    f = Frame(pd.DatetimeIndex(closes.index))
    lo, hi = nice_range(min(float(closes.min()), floor), float(closes.max()))
    y = linear(lo, hi, 290, 20)
    out = grid(y, [lo + k * (hi - lo) / 4 for k in range(5)], lambda v: f"{v:,.0f}")
    out += el("line", x1=LEFT, x2=RIGHT, y1=f"{y(floor):.1f}", y2=f"{y(floor):.1f}", class_="elev")
    out += el("path", d=path(f.xs, [y(v) for v in closes]), class_="line slope")
    out += el(
        "text", "10% below the starting level", x=58, y=f"{y(floor) + 18:.1f}", class_="axis risk"
    )
    out += f.dates_axis(290)
    return svg(316, "S&P 500 over the following 12 months", out)


def sparkline(level: pd.Series, kind: str, normal: float = NORMAL) -> Markup:
    """Return a small line of the level with the dashed normal line."""
    f = linear(0, max(len(level) - 1, 1), 2, 138)
    y = linear(0, 100, 28, 2)
    out = el("line", x1=2, x2=138, y1=y(normal), y2=y(normal), class_="normal thin")
    out += el("path", d=path([f(i) for i in range(len(level))], [y(v) for v in level]),
               class_=f"line {kind} thinline")  # fmt: skip
    return el("svg", out, viewBox="0 0 140 30", class_="spark", aria_hidden="true")
