"""The model portfolios page (spec/12 screen 26, §19.3; spec/decisions.md 2026-12-26): the last
outlook in the live log, each portfolio's accuracy before 2000 and past declines replayed."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict, cast

import pandas as pd
from fastapi import HTTPException

from second_derivative import livelog
from second_derivative.errors import DataError
from second_derivative.portfolio.daily import LIVE_KIND
from second_derivative.portfolio.margin import HOUSE_STRESS, MAINTENANCE
from second_derivative.web import charts
from second_derivative.web.build import PORTFOLIOS
from second_derivative.web.pages import num
from second_derivative.web.volatility import chance

BIG = 0.20  # a decline this deep is listed first (spec/09's bear tier)
PERIODS = {"1m": "1 month", "3m": "3 months", "6m": "6 months", "1y": "1 year"}
SHORT = {
    "us_6040": "US 60/40", "us_equity": "US stocks", "growth_heavy": "Growth heavy",
    "us_equity_150": "US stocks at 1.5\u00d7",
}  # fmt: skip


class Horizon(TypedDict):
    """One horizon of a logged outlook (fractions; drawdowns positive)."""

    drawdown_quantiles: dict[str, float]
    prob_drawdown_at_least: dict[str, float]


class Margin(TypedDict):
    """The margin outlook: requirement -> value, or -> horizon -> probability."""

    fall_to_warning: dict[str, float]
    fall_to_liquidation: dict[str, float]
    prob_liquidation: dict[str, dict[str, float]]


class Outlook(TypedDict):
    """One portfolio in a logged reading (`portfolio.daily.outlooks`)."""

    id: str
    history_start: str
    history_end: str
    horizons: dict[str, Horizon]
    margin: Margin | None


class Reading(TypedDict):
    """A logged reading."""

    bill_pct: float
    loan_spread_pct_points: float
    portfolios: list[Outlook]


class Replay(TypedDict):
    """One past decline replayed."""

    peak: str
    trough: str
    index: float
    worst: float
    sold_out: dict[str, int | None]


class Background(TypedDict):
    """What stands beside one portfolio's outlook (`portfolio.daily.background`)."""

    id: str
    name: str
    note: str
    exceeded: dict[str, tuple[int, int]]
    replays: list[Replay]


def drop(x: float) -> str:
    """Return a fall (a positive fraction) as a whole negative percentage."""
    return num(-100 * x, 0, True, "%")


def years(r: Replay) -> str:
    """Return a decline's years: "2007\u201309", or "2022" when it began and ended in one."""
    a, b = r["peak"][:4], r["trough"][:4]
    return a if a == b else f"{a}\u2013{b[2:]}"


def compared(items: Sequence[Background]) -> list[str]:
    """Return the peaks of the two declines in the first table: the deepest one that every
    portfolio covers, and the latest of 20% or more (one peak if they are the same)."""
    covered = set.intersection(*({r["peak"] for r in b["replays"]} for b in items))
    both = [r for r in items[0]["replays"] if r["peak"] in covered and r["index"] >= BIG]
    if not both:
        return []
    deepest, latest = max(both, key=lambda r: r["index"]), max(both, key=lambda r: r["peak"])
    return sorted({deepest["peak"], latest["peak"]})


def forced_selling(replays: Sequence[Replay]) -> str:
    """Return in how many replayed declines the account would have been sold out."""
    n = len(replays)

    def count(m: float) -> int:
        return sum(r["sold_out"][str(m)] is not None for r in replays)

    normal, strict = count(MAINTENANCE), count(HOUSE_STRESS)
    if not strict and not normal:
        return (
            f"The broker would not have sold it out in any of the {n} declines replayed, because "
            "the loan is cut back to its set share at every month's end, which sells stock after "
            "each falling month. A loan left alone would reach a forced sale sooner."
        )
    return (
        f"The broker would have sold it out in {normal} of the {n} declines replayed, and in "
        f"{strict} under the stricter requirement."
    )


def margin_rows(m: Margin) -> list[dict[str, object]]:
    """Return the falls that bring the warning and the forced sale, and its chance."""
    names = ((MAINTENANCE, "Usual requirement"), (HOUSE_STRESS, "If the broker tightens it"))
    return [
        {
            "name": name, "share": f"{100 * req:.0f}%",
            "warning": drop(m["fall_to_warning"][str(req)]),
            "sale": drop(m["fall_to_liquidation"][str(req)]),
            "chances": [(PERIODS[h], chance(m["prob_liquidation"][str(req)][h])) for h in PERIODS],
        }
        for req, name in names
    ]  # fmt: skip


def view(
    data_dir: Path, folder: Path, spx: pd.Series, pick: str | None
) -> dict[str, object] | None:
    """Return what the page shows with portfolio `pick` in detail (the first if None), or None
    before the first reading. A portfolio that is not in the reading is a 404. Raise `DataError`
    for a forecast without its accuracy or a log whose chain is broken."""
    path = folder / PORTFOLIOS
    entries = [e for e in livelog.read(livelog.log_path(data_dir)) if e["kind"] == LIVE_KIND]
    if not path.exists() or not entries:
        return None
    last = max(entries, key=lambda e: str(e["as_of"]))
    reading = cast(Reading, last["payload"])
    beside = json.loads(path.read_text(encoding="utf-8"))
    items: Mapping[str, Background] = {b["id"]: b for b in beside["portfolios"]}
    outlooks = {o["id"]: o for o in reading["portfolios"]}
    if missing := outlooks.keys() - items.keys():
        raise DataError(f"no accuracy beside the forecasts of {sorted(missing)}")
    chosen = next(iter(outlooks)) if pick is None else pick
    if chosen not in outlooks:
        raise HTTPException(404)
    o, b = outlooks[chosen], items[chosen]

    worst = max(x["horizons"]["1y"]["drawdown_quantiles"]["0.95"] for x in outlooks.values())
    edge = charts.nice_range(0, 100 * worst)[1]
    peaks = compared([items[i] for i in outlooks])
    replayed = {i: {r["peak"]: r for r in items[i]["replays"]} for i in outlooks}
    rows = []
    for i, x in outlooks.items():
        year = x["horizons"]["1y"]
        q = year["drawdown_quantiles"]
        at = [100 * 100 * q[k] / edge for k in ("0.5", "0.9", "0.95")]
        hits, n = items[i]["exceeded"]["1y"]
        rows.append({
            "id": i, "short": SHORT.get(i, i), "name": items[i]["name"],
            "falls": [drop(q[k]) for k in ("0.5", "0.9", "0.95")],
            "bar": [f"{v:.1f}" for v in (at[0], at[2] - at[0], at[1] - 0.4)],
            "big": chance(year["prob_drawdown_at_least"]["0.2"]),
            "replays": [drop(replayed[i][p]["worst"]) for p in peaks],
            "exceeded": f"{100 * hits / n:.0f}%", "of": n,
        })  # fmt: skip

    def past(big: bool) -> list[tuple[str, str, str]]:
        return [
            (f"{pd.Timestamp(r['peak']):%b %Y} to {pd.Timestamp(r['trough']):%b %Y}",
             drop(r["index"]), drop(r["worst"]))
            for r in reversed(b["replays"]) if (r["index"] >= BIG) == big
        ]  # fmt: skip

    newest = f"{spx.index[-1]:%Y-%m-%d}"
    as_of = str(last["as_of"])
    return {
        "as_of": as_of, "late": newest if newest > as_of else None, "rows": rows,
        "edge": f"{edge:.0f}", "past_names": [years(replayed[chosen][p]) for p in peaks],
        "pick": chosen, "short": SHORT.get(chosen, chosen), "name": b["name"], "note": b["note"],
        "start": o["history_start"], "end": o["history_end"],
        "stale": o["history_end"] < as_of, "tests": beside["tests"], "rejected": beside["rejected"],
        "periods": [
            {
                "name": name,
                "falls": [drop(h["drawdown_quantiles"][k]) for k in ("0.5", "0.9", "0.95")],
                "chances": [chance(h["prob_drawdown_at_least"][k]) for k in ("0.1", "0.2")],
            }
            for name, h in ((PERIODS[k], o["horizons"][k]) for k in PERIODS)
        ],
        "deep": past(True), "mild": past(False),
        "margin": None if o["margin"] is None else margin_rows(o["margin"]),
        "sold": forced_selling(b["replays"]) if o["margin"] is not None else "",
        "bill": num(reading["bill_pct"], 2, unit="%"),
        "spread": f"{reading['loan_spread_pct_points']:g}",
    }  # fmt: skip
