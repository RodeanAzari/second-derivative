"""The implied side of the outlook, reduced (spec/20.6; owner 2026-12-18, spec/decisions.md).

Each window is shown with the Cboe index that matches it (VIX9D, VIX, VIX3M), or the 30-day
VIX before the matching one exists (said so), next to the forecast and its 80% range. The
difference is shown as a plain number with the explanation spec/20.6 requires; its percentile,
its words and "when the gap was here before" are not built, because the published forecast is
`vol_implied` at every window (reports/volatility_walkforward.md), so the difference mostly
shows the average premium. Nothing here names a trade (spec/20.1).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from second_derivative.store.asof import asof

MATCHING_INDEX = {9: "cboe:VIX9D", 30: "cboe:VIX", 93: "cboe:VIX3M"}
STAND_IN = "cboe:VIX"
MAX_AGE_DAYS = 5
IMPLIED_LABEL = (
    "The forecast is option prices with their average premium removed (vol_implied): it has "
    "no tested skill beyond them (phase-3d gate not met, reports/volatility_gate.md)."
)
PRICE_NOTE = (
    "Implied volatility is a price: it includes pay for carrying crash risk and sits above "
    "the forecast most of the time. A wide difference has sometimes meant the market knew "
    "something the model did not."
)
# Words that never appear in any volatility output (spec/20.1).
BANNED = (
    r"\bsell\w*",
    r"\bbuy\w*",
    r"\bwrit(?:e|es|ing)\b",
    r"\bcollect\w*",
    r"premium to harvest",
    r"\brich\w*",
    r"\bcheap\w*",
    r"\boverpriced\b",
    r"\bunderpriced\b",
    r"\bedge\w*",
    r"\bopportunit\w*",
)


@dataclass(frozen=True)
class ImpliedReading:
    """One implied index value known at the as-of date."""

    series_id: str
    period: date
    value_pct: float  # volatility points, e.g. 17.2
    stand_in: bool  # True: the 30-day VIX shown because the matching index is missing


def _latest(
    con: duckdb.DuckDBPyConnection, series_id: str, as_of: date
) -> tuple[date, float] | None:
    rows = asof(con, series_id, as_of)
    if rows.empty:
        return None
    period = pd.Timestamp(rows.index[-1]).date()
    if (as_of - period).days > MAX_AGE_DAYS:
        return None
    return period, float(rows["value"].iloc[-1])


def matching_implied(
    con: duckdb.DuckDBPyConnection, as_of: date, calendar_days: int
) -> ImpliedReading | None:
    """Return the window's matching Cboe index as known at `as_of` (18:00 New York), else the
    30-day VIX marked as a stand-in, else None (nothing known in the last 5 days)."""
    series = MATCHING_INDEX[calendar_days]
    got = _latest(con, series, as_of)
    if got is not None:
        return ImpliedReading(series, got[0], got[1], stand_in=False)
    got = _latest(con, STAND_IN, as_of)
    if got is None:
        return None
    return ImpliedReading(STAND_IN, got[0], got[1], stand_in=True)


@dataclass(frozen=True)
class WindowOutlook:
    """What the outlook shows for one window (variances annualised)."""

    calendar_days: int
    published: str
    median_variance: float
    low_variance: float | None
    high_variance: float | None
    adds_nothing: bool
    implied: ImpliedReading | None
    every_rung: Mapping[str, float]  # model -> median variance, for reference
    range_shown: bool = True  # False: the window's range is withheld (config, owner 2026-12-18)


def _pct(variance: float) -> float:
    return float(100.0 * np.sqrt(variance))


def outlook_lines(as_of: date, fit_made: date, windows: list[WindowOutlook]) -> list[str]:
    """Return the text of `sd vol --as-of`: one block per window, then the price note."""
    lines = [
        f"Volatility outlook as of {as_of} (S&P 500; private; a model, not advice)",
        f"Fit made {fit_made}; models chosen on 1990-1999 walk-forward data.",
    ]
    if any(w.adds_nothing for w in windows):
        lines.append(IMPLIED_LABEL)
    for w in windows:
        forecast = _pct(w.median_variance)
        if not w.range_shown:
            rng = "80% range not shown (unreliable at this window; reports/volatility_gate.md)"
        elif w.low_variance is not None and w.high_variance is not None:
            rng = f"80% range {_pct(w.low_variance):.1f}-{_pct(w.high_variance):.1f}%"
        else:
            rng = "no 80% range"
        note = " (our forecast adds nothing to option prices here)" if w.adds_nothing else ""
        lines.append(
            f"{w.calendar_days:>3} days: forecast {forecast:.1f}% ({w.published}{note}); {rng}"
        )
        if w.implied is None:
            lines.append("          implied: none known in the last 5 days")
        else:
            name = w.implied.series_id.split(":")[1]
            stand = " (30-day VIX shown: no matching index yet)" if w.implied.stand_in else ""
            lines.append(
                f"          implied {name} {w.implied.value_pct:.1f} on {w.implied.period}{stand}; "
                f"difference {w.implied.value_pct - forecast:+.1f} points"
            )
        rungs = ", ".join(f"{m} {_pct(v):.1f}" for m, v in w.every_rung.items() if np.isfinite(v))
        lines.append(f"          every rung: {rungs}")
    lines.append(PRICE_NOTE)
    return lines
