"""The composite score (spec/07 §7) and its percentile display (owner decision 2026-11-21).

Inside a category the present indicators are averaged with equal weight; categories are then
combined with their prior weights, renormalised over the categories that have an indicator
present (CLAUDE.md §5). Coverage is the share of prior weight present and fresh, each
indicator carrying an equal share of its category's weight; a category with no member at all
counts as missing. Below 50% coverage the composite is not published for that date. Nothing
here is fitted.

Every input is the indicator's expanding percentile as known on each date (NaN when absent or
stale), so every output on a date uses only data known on that date.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from second_derivative.conventions.freshness import NOT_PUBLISHED_BELOW
from second_derivative.errors import ConfigError
from second_derivative.indicators.normalize import expanding_percentile

_TOL = 1e-12
HISTORY = "history"


@dataclass(frozen=True)
class Member:
    """One indicator in a composite: its category and its fixed sign for the score."""

    id: str
    category: str
    sign: int


@dataclass(frozen=True)
class Composite:
    """`raw`: weighted average of category scores (0-100), NaN where not published.
    `coverage`: share (0-1) of prior weight present and fresh. `parts`: each indicator's
    part of `raw` (rows sum to `raw`; 0 where the indicator is absent; NaN where not
    published). `categories`: each category's score (0-100), NaN where none is present."""

    raw: pd.Series
    coverage: pd.Series
    parts: pd.DataFrame
    categories: pd.DataFrame


def build(pct: pd.DataFrame, members: Sequence[Member], weights: Mapping[str, float]) -> Composite:
    """Return the composite from each member's expanding percentile (`pct`, one column per
    member id, 0-100 with 100 = high value of the indicator) and the categories' prior weights."""
    ids = [m.id for m in members]
    if len(set(ids)) != len(ids):
        raise ConfigError("duplicate composite members")
    missing = sorted(set(ids) - set(pct.columns))
    if missing:
        raise ConfigError(f"no percentile column for {missing}")
    total = float(sum(weights.values()))
    if total <= 0 or any(w < 0 for w in weights.values()):
        raise ConfigError("category weights must be >= 0 and sum to more than 0")
    for m in members:
        if m.sign not in (1, -1):
            raise ConfigError(f"{m.id}: sign must be +1 or -1")
        if weights.get(m.category, 0.0) <= 0:
            raise ConfigError(f"{m.id}: category {m.category} carries no weight")

    x = pd.DataFrame(
        {m.id: pct[m.id] if m.sign == 1 else 100.0 - pct[m.id] for m in members}, index=pct.index
    ).astype("float64")
    cats = sorted({m.category for m in members})
    present = x.notna()
    cat_score = pd.DataFrame(index=x.index, columns=cats, dtype="float64")
    n_present = pd.DataFrame(index=x.index, columns=cats, dtype="float64")
    for c in cats:
        cols = [m.id for m in members if m.category == c]
        cat_score[c] = x[cols].mean(axis=1, skipna=True)
        n_present[c] = present[cols].sum(axis=1).astype("float64")
    w = pd.Series({c: weights[c] for c in cats}, dtype="float64")
    n_all = pd.Series({c: sum(m.category == c for m in members) for c in cats}, dtype="float64")

    coverage = (n_present / n_all).mul(w, axis=1).sum(axis=1) / total
    w_live = (n_present > 0).astype("float64").mul(w, axis=1).sum(axis=1)
    published = (coverage >= NOT_PUBLISHED_BELOW - _TOL) & (w_live > 0)

    parts = pd.DataFrame(index=x.index, columns=ids, dtype="float64")
    for m in members:
        share = weights[m.category] / (w_live * n_present[m.category])
        parts[m.id] = (x[m.id] * share).where(present[m.id], 0.0)
    parts = parts.where(published, np.nan)
    raw = parts.sum(axis=1, min_count=1).where(published, np.nan)
    return Composite(raw, coverage, parts, cat_score.where(n_present > 0))


def rank(raw: pd.Series, min_weeks: int) -> pd.Series:
    """Return the published score: the composite's expanding percentile (0-100) among its own
    published values up to each date, NaN until `min_weeks` published values exist."""
    return expanding_percentile(raw, min_periods=min_weeks)


def contributions(comp: Composite, t1: pd.Timestamp, t2: pd.Timestamp) -> pd.Series:
    """Return each indicator's contribution to the change in `raw` from t1 to t2; they sum
    exactly to raw[t2] - raw[t1] (an indicator that drops out gives back its whole part)."""
    if pd.isna(comp.raw.get(t1)) or pd.isna(comp.raw.get(t2)):
        raise ValueError("the composite is not published on both dates")
    p = comp.parts
    return pd.Series(
        p.loc[t2].to_numpy() - p.loc[t1].to_numpy(), index=p.columns, name="contribution"
    )


def rank_contributions(
    comp: Composite, score: pd.Series, t1: pd.Timestamp, t2: pd.Timestamp
) -> pd.Series:
    """Return the change in the published score from t1 to t2 split into indicator
    contributions plus a `history` term; they sum exactly to score[t2] - score[t1].

    The inputs' part is the move from score[t1] to where raw[t2] would have ranked in the
    history known at t1, shared out in proportion to the raw contributions (the percentile is
    non-decreasing in raw, so no contribution changes sign). `history` is the rest: the effect
    of the weeks added to the history between t1 and t2."""
    s1, s2 = score.get(t1), score.get(t2)
    if pd.isna(s1) or pd.isna(s2):
        raise ValueError("the score is not published on both dates")
    raw = comp.raw
    hist = raw.loc[:t1].dropna().to_numpy()
    r2 = float(raw.loc[t2])
    below = int(np.sum(hist < r2 - _TOL))
    equal = int(np.sum(np.abs(hist - r2) <= _TOL))
    seen = len(hist) + 1  # raw[t2] counts itself as half a tie, as the score does
    moved = 100.0 * (below + 0.5 * (equal + 1)) / seen - float(s1)
    raw_c = contributions(comp, t1, t2)
    d_raw = float(raw_c.sum())
    if abs(d_raw) > _TOL:
        out = raw_c * (moved / d_raw)
    else:
        out = raw_c * 0.0
        moved = 0.0
    out[HISTORY] = float(s2) - float(s1) - moved
    return out
