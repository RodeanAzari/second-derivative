"""Generate `reports/events_v0.md`: every drawdown episode from prices, and label base rates.

Phase 1 step 4 (CLAUDE.md §13). Pure function of the price and recession series it is given;
the CLI reads them through `asof`.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from second_derivative.analog.events import Decline, declines_from_highs, swing_declines
from second_derivative.backtest.labels import (
    BEAR,
    CORRECTION,
    add_months,
    drawdown_label,
    recession_label,
    recession_starts,
)
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.provenance import git_hash, library_versions

HORIZONS_MONTHS = (1, 3, 6, 12)
# NBER announces a peak 4 to 21 months after it (spec/11): later windows may still change.
NBER_DATING_LAG_MONTHS = 21
# Base-rate periods. Everything up to 1999 is training data (§2 rule 3). The full history is
# shown as context only; nothing may be fitted or tuned on it before phase 4.
PERIODS: tuple[tuple[str, str, str | None], ...] = (
    ("1928-1999", "1928-01-01", "1999-12-31"),
    ("1950-1999", "1950-01-01", "1999-12-31"),
    ("1971-1999", "1971-01-01", "1999-12-31"),
    ("full history (context only)", "1928-01-01", None),
)


@dataclass(frozen=True)
class ReportInputs:
    """Series the report needs, each as known on `as_of` (closes are price-return index levels)."""

    spx: pd.Series
    ndx: pd.Series
    usrec: pd.Series
    as_of: date
    generated_at: datetime
    snapshot: str


def weekly_labels(inputs: ReportInputs) -> pd.DataFrame:
    """Return every label at every horizon on the weekly grid (§10c.2), one column per label."""
    spx, ndx = inputs.spx, inputs.ndx
    grid = pd.DatetimeIndex(weekly_grid(spx.index[0].date(), spx.index[-1].date()))
    dated_through = pd.Timestamp(inputs.as_of) - pd.DateOffset(months=NBER_DATING_LAG_MONTHS)
    cols: dict[str, pd.Series] = {}
    for h in HORIZONS_MONTHS:
        cols[f"correction_risk_{h}m"] = drawdown_label(spx, ndx, CORRECTION, h)
        cols[f"bear_risk_{h}m"] = drawdown_label(spx, ndx, BEAR, h)
        cols[f"recession_risk_{h}m"] = recession_label(
            pd.DatetimeIndex(spx.index), inputs.usrec, h, dated_through
        )
    daily = pd.DataFrame(cols)
    missing = grid.difference(pd.DatetimeIndex(daily.index))
    if len(missing):
        raise ValueError(f"weekly grid dates without an S&P 500 close: {list(missing[:5])}")
    return daily.loc[grid]


def _base_rate_rows(labels: pd.DataFrame) -> list[str]:
    head = "| Label | Horizon | " + " | ".join(name for name, _, _ in PERIODS) + " |"
    rows = [head, "|---|---|" + "---|" * len(PERIODS)]
    for score in ("correction_risk", "bear_risk", "recession_risk"):
        for h in HORIZONS_MONTHS:
            col = labels[f"{score}_{h}m"]
            cells = []
            for _, start, end in PERIODS:
                known = col.loc[start:end].dropna()
                cells.append(f"{known.mean():.1%} (n={len(known):,})" if len(known) else "—")
            rows.append(f"| {score} | {h}m | " + " | ".join(cells) + " |")
    return rows


def _in_recession(d: Decline, usrec: pd.Series) -> str:
    months = usrec.loc[d.peak.to_period("M").start_time : d.trough]
    return "yes" if (months == 1.0).any() else "no"


def _days(a: pd.Timestamp, b: pd.Timestamp | None) -> str:
    return "—" if b is None else f"{(b - a).days:,}"


def _decline_rows(declines: Iterable[Decline], usrec: pd.Series) -> list[str]:
    rows = [
        "| # | Peak | Trough | Recovery | Depth | Tier | Days to trough | Days to recovery "
        "| Recession |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, d in enumerate(declines, start=1):
        rec = d.recovery.date().isoformat() if d.recovery is not None else "not yet"
        rows.append(
            f"| {i} | {d.peak.date()} | {d.trough.date()} | {rec} | {d.depth:.1%} | {d.tier} "
            f"| {_days(d.peak, d.trough)} | {_days(d.trough, d.recovery)} "
            f"| {_in_recession(d, usrec)} |"
        )
    return rows


def grading_window(closes: pd.Series, d: Decline) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """Return the BTS/RBS grading window of a 10%+ episode (spec/10 "Drawdown episode").

    From the first close at least 10% below the peak until the earlier of the recovery and 12
    months after the trough; the end is None while neither has happened by the last date.
    """
    after = closes.loc[d.peak :]
    start = after.index[(after <= d.peak_close * 0.9 + 1e-12).to_numpy()][0]
    cap = add_months(pd.DatetimeIndex([d.trough]), 12)[0]
    if d.recovery is not None and d.recovery <= cap:
        return start, d.recovery
    return start, cap if cap <= closes.index[-1] else None


def _tier_counts(declines: list[Decline], since: str) -> str:
    sel = [d for d in declines if d.peak >= pd.Timestamp(since)]
    counts = {t: sum(d.tier == t for d in sel) for t in ("pullback", "correction", "bear")}
    return ", ".join(f"{n} {t}" for t, n in counts.items())


def build_events_report(inputs: ReportInputs) -> str:
    """Return `reports/events_v0.md` as Markdown."""
    spx, ndx, usrec = inputs.spx, inputs.ndx, inputs.usrec
    spx_eps = declines_from_highs(spx, 0.05)
    ndx_eps = declines_from_highs(ndx, 0.05)
    legs = [leg for leg in swing_declines(spx, 0.05) if leg.depth >= 0.10 - 1e-12]
    primary_keys = {(d.peak, d.trough) for d in spx_eps}
    internal = [leg for leg in legs if (leg.peak, leg.trough) not in primary_keys]
    legs10 = [leg for leg in swing_declines(spx, 0.10) if leg.depth >= 0.10 - 1e-12]
    labels = weekly_labels(inputs)
    starts = recession_starts(usrec)
    versions = ", ".join(f"{k} {v}" for k, v in library_versions().items())
    lines = [
        "# Event library v0 and label base rates (phase 1 step 4)",
        "",
        "Generated by `uv run sd report events`. Do not edit by hand.",
        "",
        f"- Generated: {inputs.generated_at:%Y-%m-%d %H:%M %Z}; data as of {inputs.as_of}",
        f"- Code: `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {inputs.snapshot}",
        f"- Libraries: {versions}",
        f"- S&P 500 (`yahoo:^GSPC:close`): {spx.index[0].date()} to {spx.index[-1].date()}; "
        f"Nasdaq Composite (`yahoo:^IXIC:close`): {ndx.index[0].date()} to "
        f"{ndx.index[-1].date()}; NBER (`fred:USREC`): {usrec.index[0].date()} to "
        f"{usrec.index[-1].date()}",
        "- Prices are index closes (price return, §5). Before 1957 Yahoo's ^GSPC is the "
        "S&P 90 daily composite, the S&P 500's predecessor.",
        "",
        "## Definitions",
        "",
        "- **Correction Risk label:** within the next 12 months (calendar months, the as-of "
        "close excluded, the end date included) the S&P 500 closes at least 10% below the "
        "as-of close, or the Nasdaq Composite closes at least 15% below its as-of close. "
        "**Bear Risk:** 20% / 30%. Measured from the as-of close (§1): a rally followed by a "
        "drop that stays above the as-of close is not a positive. Before the Nasdaq's first "
        "close (1971-02-05) the S&P 500 decides alone.",
        "- **Recession Risk label:** an NBER recession starts in (t, t + 12 months]; a start is "
        "the first day of the first USREC = 1 month. Windows reaching past "
        f"{NBER_DATING_LAG_MONTHS} months before the data date are unknown (NBER may not have "
        "dated a peak yet) unless a start is already known inside them.",
        "- A label is unknown until its window has passed and is left out of every rate. "
        "Rates use the weekly grid (last NYSE session of each week, §10c.2). Weekly windows "
        "overlap heavily, so n weeks is far more than the number of independent events.",
        "- **Episode (primary, spec/09):** from a close that is a new all-time high to the "
        "lowest close before the index closes at or above that high again. Depth is from "
        "the peak close. Tiers: pullback 5-10%, correction 10-20%, bear 20%+.",
        "- **Internal swing:** a down leg of a 5% zigzag (turns on a 5% move in closes). "
        "Listed when 10%+ deep and not itself a primary episode: declines inside a long bear "
        "market, such as those after the 2007 high and before its 2013 recovery.",
        "",
        "## Base rates (share of weekly dates with a positive label)",
        "",
        *_base_rate_rows(labels),
        "",
        "## NBER recession starts in the data",
        "",
        ", ".join(f"{s:%Y-%m}" for s in starts) or "none",
        "",
        "## S&P 500 primary episodes, 5%+",
        "",
        f"Since 1928: {_tier_counts(spx_eps, '1928-01-01')}. "
        f"Since 1950: {_tier_counts(spx_eps, '1950-01-01')}.",
        "",
        *_decline_rows(spx_eps, usrec),
        "",
        "## S&P 500 internal swings, 10%+ (inside a primary episode)",
        "",
        *_decline_rows(internal, usrec),
        "",
        "## For owner review: S&P 500 down legs of a 10% zigzag, 10%+",
        "",
        "Not the spec/09 definition. The 5% zigzag above splits long bear markets into many "
        "short legs (eleven in 2008) and cuts 2010 and 2011 short at a 5% rebound. A zigzag "
        "that turns only on a 10% move gives the depths usually quoted for the declines inside "
        "long bear markets (2010 -16%, 2011 -19%).",
        "",
        *_decline_rows(legs10, usrec),
        "",
        "## S&P 500 grading windows for Bottoming and Rebound (10%+ primary episodes)",
        "",
        "| Peak | Window start (first close 10% down) | Window end |",
        "|---|---|---|",
    ]
    for d in spx_eps:
        if d.depth >= 0.10 - 1e-12:
            start, end = grading_window(spx, d)
            lines.append(f"| {d.peak.date()} | {start.date()} | {end.date() if end else 'open'} |")
    lines += [
        "",
        "## Nasdaq Composite primary episodes, 5%+",
        "",
        f"Since 1971: {_tier_counts(ndx_eps, '1971-01-01')}.",
        "",
        *_decline_rows(ndx_eps, usrec),
        "",
    ]
    return "\n".join(lines)
