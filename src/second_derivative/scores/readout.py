"""Score read-outs (spec/07 §7 "Score read-outs"), one row per week, computed from the cached
weekly outputs of a score (its members' percentiles, the composite and the published score).

Built here, for the percentile display every score now has (owner decisions 2026-11-21 and
2026-11-25): the trend metrics, the normal level (the label's base rate as known that week),
coverage and its status, why it moved (each category's contribution to the weekly change in
the published score, plus the effect of the history growing), fragile or triggered (Correction
and Bear Risk) and the volatility-only estimate (Correction and Bear Risk).

Not built, because the scores are not probabilities: the uncertainty band and risk by horizon
(both come from a calibration fit) and "model minus volatility". The market drawdown outlook
(phase 3c) and decline type (phase 3) come with their engines.

Every value on a week uses only data known that week.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from second_derivative.analog.events import declines_from_highs
from second_derivative.backtest.composite_report import Run
from second_derivative.backtest.labels import add_months
from second_derivative.conventions.freshness import coverage_status
from second_derivative.errors import DataError
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.scores.composite import HISTORY, Composite, Member, build, rank
from second_derivative.scores.composite import rank_contributions as _rank_contributions
from second_derivative.scores.config import CategoryTable
from second_derivative.scores.trend import Top, trend_table

TOP_DEPTH = 0.10
NBER_MAX_DELAY_MONTHS = 21  # NBER's longest announcement delay (spec/11)
HORIZON_MONTHS = 12
Role = Literal["vulnerability", "trigger", "confirmation"]
FragileState = Literal["calm", "fragile", "triggered", "fragile_and_triggered"]


def member_roles(
    members: Sequence[Member], specs: Mapping[str, IndicatorSpec], table: CategoryTable
) -> dict[str, Role]:
    """Return each member's role: its YAML's `role` if set, else its category's (§7)."""
    return {m.id: specs[m.id].role or table.categories[specs[m.id].category].role for m in members}


def market_tops(closes: pd.Series) -> list[Top]:
    """Return every S&P 500 top: the peak of each decline of 10% or more from a running high,
    known from the first close 10% below that peak."""
    out = []
    for d in declines_from_highs(closes, min_depth=TOP_DEPTH):
        after = closes.loc[d.peak :]
        hit = after[after <= d.peak_close * (1.0 - TOP_DEPTH) + 1e-12]
        out.append(Top(pd.Timestamp(d.peak), pd.Timestamp(hit.index[0])))
    return out


def label_known_at(score: str, weeks: pd.DatetimeIndex, closes: pd.Series) -> pd.Series:
    """Return the first date each week's label could be known (spec/10 "Labels"), conservatively.

    Correction and Bear Risk: when the 12-month window has passed. Recession Risk: 12 months
    plus NBER's longest announcement delay. Bottoming: when the index is back at the episode's
    high (the low is final). Rebound: the later of that and 12 months on. NaT where the week is
    in no settled episode (Bottoming and Rebound only)."""
    if score in ("correction_risk", "bear_risk"):
        return pd.Series(add_months(weeks, HORIZON_MONTHS), index=weeks)
    if score == "recession_risk":
        return pd.Series(add_months(weeks, HORIZON_MONTHS + NBER_MAX_DELAY_MONTHS), index=weeks)
    if score not in ("bottoming", "rebound"):
        raise DataError(f"no label for {score}")
    out = pd.Series(pd.NaT, index=weeks, dtype="datetime64[ns]")
    for d in declines_from_highs(closes, min_depth=TOP_DEPTH):
        if d.recovery is None:
            continue
        inside = (weeks >= d.peak) & (weeks <= d.recovery)
        out[inside] = d.recovery
    if score == "rebound":
        twelve = pd.Series(add_months(weeks, HORIZON_MONTHS), index=weeks)
        out = out.where(out.isna() | (out >= twelve), twelve)
    return out


def base_rate_as_of(labels: pd.Series, known_at: pd.Series) -> pd.Series:
    """Return on each week the share (%) of positive labels among those known by that week
    (NaN before any is known)."""
    ok = labels.notna() & known_at.notna()
    y = labels[ok].to_numpy(dtype="float64")
    k = pd.DatetimeIndex(known_at[ok])
    order = np.argsort(k.to_numpy(), kind="stable")
    k_sorted = k[order]
    pos = np.cumsum(y[order])
    n = np.searchsorted(k_sorted.to_numpy(), pd.DatetimeIndex(labels.index).to_numpy(), "right")
    rate = np.full(len(n), np.nan)
    have = n > 0
    rate[have] = 100.0 * pos[n[have] - 1] / n[have]
    return pd.Series(rate, index=labels.index)


def why_it_moved(out: Run) -> pd.DataFrame:
    """Return, each week, every category's contribution to the 1-week change in the published
    score; each row sums exactly to the change. NaN where the score is not published on both
    weeks. (Over one week the history term of `rank_contributions` is always zero: the only
    week added to the ranking history is the new week itself, which the inputs' part counts.)"""
    cats = sorted({m.category for m in out.members})
    by_cat = {m.id: m.category for m in out.members}
    rows = np.full((len(out.score), len(cats)), np.nan)
    idx = pd.DatetimeIndex(out.score.index)
    for i in range(1, len(idx)):
        if pd.isna(out.score.iloc[i - 1]) or pd.isna(out.score.iloc[i]):
            continue
        c = _rank_contributions(out.comp, out.score, idx[i - 1], idx[i])
        if abs(float(c[HISTORY])) > 1e-9:
            raise DataError(f"{idx[i]:%Y-%m-%d}: a 1-week change has a history term")
        inputs = c.drop(HISTORY)
        grouped = inputs.groupby(inputs.index.map(by_cat)).sum()
        rows[i] = [float(grouped.get(k, 0.0)) for k in cats]
    return pd.DataFrame(rows, index=idx, columns=[f"moved_{k}" for k in cats])


def top_movers(out: Run, t1: pd.Timestamp, t2: pd.Timestamp, n: int = 3) -> pd.Series:
    """Return the `n` largest indicator contributions up and the `n` largest down to the change
    in the published score from t1 to t2 (points; zero contributions left out)."""
    c = _rank_contributions(out.comp, out.score, t1, t2).drop(HISTORY)
    up = c[c > 0].sort_values(ascending=False).head(n)
    down = c[c < 0].sort_values().head(n)
    out_: pd.Series = pd.concat([up, down])
    return out_


def fragile_or_triggered(
    out: Run,
    roles: Mapping[str, Role],
    weights: Mapping[str, float],
    min_rank_weeks: int,
    cutoff: float,
) -> pd.DataFrame:
    """Return the vulnerability and trigger sub-scores (each the expanding percentile of its own
    composite) and the state: calm, fragile (only vulnerability >= cutoff), triggered (only
    trigger >= cutoff) or fragile_and_triggered. State is None where either is missing."""
    subs = {}
    for role in ("vulnerability", "trigger"):
        ms = [m for m in out.members if roles[m.id] == role]
        cats = {m.category for m in ms}
        w = {c: v for c, v in weights.items() if c in cats}
        if not ms:
            subs[role] = pd.Series(np.nan, index=out.score.index)
            continue
        comp = build(out.pct[[m.id for m in ms]], ms, w)
        subs[role] = rank(comp.raw, min_rank_weeks)
    v, t = subs["vulnerability"], subs["trigger"]
    return pd.DataFrame(
        {"vulnerability": v, "trigger": t, "fragile_state": fragile_state(v, t, cutoff)}
    )


def fragile_state(v: pd.Series, t: pd.Series, cutoff: float) -> pd.Series:
    """Return calm, fragile, triggered or fragile_and_triggered ("at or above" the cut-off
    counts as high); None where either sub-score is missing."""
    state = pd.Series(None, index=v.index, dtype="object")
    ok = v.notna() & t.notna()
    hv, ht = v >= cutoff, t >= cutoff
    state[ok & ~hv & ~ht] = "calm"
    state[ok & hv & ~ht] = "fragile"
    state[ok & ~hv & ht] = "triggered"
    state[ok & hv & ht] = "fragile_and_triggered"
    return state


def readouts(
    out: Run,
    tops: Sequence[Top],
    normal_level: pd.Series,
    *,
    fragile: pd.DataFrame | None = None,
    volatility_only: pd.Series | None = None,
) -> pd.DataFrame:
    """Return the weekly read-outs of one score (one row per week of `out.score`)."""
    idx = out.score.index
    status = [
        coverage_status(min(float(c), 1.0)) if not np.isnan(c) else None
        for c in out.comp.coverage.reindex(idx).to_numpy(dtype="float64")
    ]
    parts = [
        trend_table(out.score, tops),
        pd.DataFrame(
            {
                "normal_level": normal_level.reindex(idx),
                "coverage": out.comp.coverage.reindex(idx),
                "coverage_status": pd.Series(status, index=idx, dtype="object"),
            }
        ),
        why_it_moved(out),
    ]
    if fragile is not None:
        parts.append(fragile.reindex(idx))
    if volatility_only is not None:
        parts.append(pd.DataFrame({"volatility_only_prob": volatility_only.reindex(idx)}))
    table = pd.concat(parts, axis=1)
    # Weeks are dates: one index unit whether they came from the grid ("s") or a cache ("us").
    table.index = pd.DatetimeIndex(table.index).as_unit("s")
    return table


# ---- the cache of weekly outputs (CLAUDE.md §5: derived tables cached with the code version)


def save_outputs(out: Run, path: Path) -> None:
    """Write a score's weekly outputs to one Parquet file (written to a temporary file first)."""
    frame = pd.concat(
        [
            out.score.rename("score"),
            out.comp.raw.rename("raw"),
            out.comp.coverage.rename("coverage"),
            out.pct.add_prefix("pct:"),
            out.comp.parts.add_prefix("part:"),
            out.comp.categories.add_prefix("cat:"),
        ],
        axis=1,
    ).astype("float64")
    frame.index = pd.DatetimeIndex(frame.index)
    frame.index.name = "week"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    duckdb.from_df(frame.reset_index()).write_parquet(str(tmp))
    tmp.replace(path)


def load_outputs(path: Path, members: Sequence[Member]) -> Run:
    """Read a score's weekly outputs back; the members must match the file's columns."""
    frame = duckdb.read_parquet(str(path)).df().set_index("week")
    frame.index = pd.DatetimeIndex(frame.index)
    frame.index.name = None
    ids = [m.id for m in members]
    have = [c.removeprefix("pct:") for c in frame.columns if c.startswith("pct:")]
    if have != ids:
        raise DataError(f"{path}: cached members {have} differ from {ids}")

    def cols(prefix: str) -> pd.DataFrame:
        sub: pd.DataFrame = frame[[c for c in frame.columns if c.startswith(prefix)]]
        return sub.rename(columns=lambda c: str(c).removeprefix(prefix))

    comp = Composite(
        frame["raw"].rename(None), frame["coverage"].rename(None), cols("part:"), cols("cat:")
    )
    return Run(tuple(members), cols("pct:"), comp, frame["score"].rename(None))
