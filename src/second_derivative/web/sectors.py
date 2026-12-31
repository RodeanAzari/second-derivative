"""The sectors page: the 15 sectors in order of risk against the market (spec/decisions.md
2026-12-29, "Sector risk ranking"). An order only: never a chance or a forecast of return."""

import json
from pathlib import Path
from typing import TypedDict

import pandas as pd

from second_derivative.web import charts
from second_derivative.web.build import SECTORS
from second_derivative.web.pages import num, ordinal

OVERDUE = 120  # days: the source is read 75 days late and posts about monthly


class Sector(TypedDict):
    """One sector in `sectors.json` (`build.sector_record`)."""

    id: str
    name: str
    loose: bool
    place: int
    tied: bool
    before: list[int | None]
    volatility: float
    below: float
    path: list[float | None]


def _moved(now: int, was: int | None) -> str:
    """Return a past place with how far the sector has moved up the order since."""
    if was is None:
        return "\u2013"
    step = was - now
    way = "no change" if step == 0 else f"{'up' if step > 0 else 'down'} {abs(step)}"
    return f"{ordinal(was)}, {way}"


def view(folder: Path) -> dict[str, object] | None:
    """Return what the page shows, or None when the app's files predate it."""
    path = folder / SECTORS
    if not path.exists():
        return None
    a = json.loads(path.read_text(encoding="utf-8"))
    sectors: list[Sector] = a["sectors"]
    third = len(sectors) // 3  # the test compared the riskiest third with the safest
    rows = []
    for s in sectors:
        kind = "risk" if s["place"] <= third else "none"  # the test says nothing of the middle
        level = pd.Series(s["path"], dtype="float64")
        rows.append({
            "name": s["name"], "loose": s["loose"], "kind": kind,
            "place": ordinal(s["place"]) + (" (tied)" if s["tied"] else ""),
            "before": [_moved(s["place"], was) for was in s["before"]],
            "volatility": num(100 * s["volatility"], 0, unit="%"),
            "below": num(-100 * s["below"], 0, True, "%"),
            "spark": charts.sparkline(level, kind),
        })  # fmt: skip
    last, as_of = pd.Timestamp(a["last_day"]), pd.Timestamp(a["as_of"])
    return {
        "rows": rows, "of": len(rows), "last_day": f"{last:%-d %B %Y}",
        "age": (as_of - last).days, "overdue": (as_of - last).days > OVERDUE,
    }  # fmt: skip
