"""Analog forecast (spec/09 "Forecast" and "Difference report", CLAUDE.md §13 phase 3 step 4).

Joins the snapshot and trendline matches into one similarity, keeps the closest past weeks, and
reads what followed each of them in its episode. Every number is known as of the match date:
the matches are (snapshot.py, trendline.py), and every outcome is read inside an episode window
that ended at least `PURGE_WEEKS` before it.

Three stages, so the gate (step 5) can reuse the costly one: `candidate_matches` (per date, slow)
gives one row per episode; `select_matches` applies a blend weight and minimum similarity from
the fixed grid; `build_forecast` turns the selected matches and their outcomes into ranges.

Choices (spec/decisions.md 2026-12-01):
- Trendline similarity = 100 x the share of all past end weeks (up to `PURGE_WEEKS` before the
  match date, NaN costs left out) whose best stretch costs more; the 26- and 52-week values are
  averaged, and so are their speed ratios.
- Combined similarity = blend x snapshot + (1 - blend) x trendline. An episode needs both.
- The clock is the snapshot's week; the trendline's speed ratio converts weeks: today's H weeks
  are H x speed_ratio episode weeks, and an episode's D weeks are D / speed_ratio of today's.
- Outcomes are read only up to the episode window's last week (trough + 52 weeks). A horizon cut
  there is flagged `censored`; a recovery after it is `inf` ("beyond the record").
- One calendar week counts once among the matches (the one with the higher similarity).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from second_derivative.analog.library import SCORES, WEEKS_AFTER_TROUGH, Episode, WarningRun
from second_derivative.analog.snapshot import (
    SNAPSHOT_FEATURES,
    known_percentiles,
    last_known_window_end,
    snapshot_matches,
)
from second_derivative.analog.trendline import LENGTHS, stretch_costs, trendline_matches
from second_derivative.errors import DataError

# The grid the gate (step 5) chooses from inside its training folds. Fixed before any run.
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
MIN_SIMILARITIES = (0.0, 25.0, 50.0, 75.0)
# Used by `sd analog` until the gate has chosen; not tuned on anything.
DEFAULT_BLEND = 0.5
DEFAULT_MIN_SIMILARITY = 25.0
MAX_MATCHES = 10
MIN_MATCHES = 3
HORIZON_WEEKS = {"6m": 26, "12m": 52}
FALLS = {"10": 0.10, "20": 0.20}
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
# Targets read from each match, in display order.
TARGETS = ("further_decline", "weeks_to_low", "weeks_to_recovery")
_TOL = 1e-12


def trend_similarity(reference: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Return 100 x the share of the finite `reference` costs above each `cost` (NaN stays NaN)."""
    ref = np.sort(reference[np.isfinite(reference)])
    if len(ref) == 0:
        raise DataError("no comparable past stretch to scale the trendline cost")
    above = len(ref) - np.searchsorted(ref, cost, side="right")
    out = 100.0 * above / len(ref)
    out = np.where(np.isfinite(cost), out, np.nan)
    result: np.ndarray = out.astype("float64")
    return result


def candidate_matches(
    panel: pd.DataFrame,
    as_of: pd.Timestamp,
    episodes: Sequence[Episode],
    grid: pd.DatetimeIndex,
    features: Sequence[str] = SNAPSHOT_FEATURES,
    scores: Sequence[str] = SCORES,
) -> pd.DataFrame:
    """Return one row per episode with both a snapshot and a trendline match as of `as_of`.

    Columns: `episode`, the clock `week` (the snapshot's) with its `weeks_from_peak` and
    `weeks_from_trough`, `snapshot_similarity`, `trend_similarity` and `speed_ratio` (means over
    the lengths in `LENGTHS` that matched). `panel` holds the four scores and the category scores
    (`library.read_score_cache`); `episodes` must be known as of `as_of`. `features` and
    `scores`: the panel columns of the snapshot and of the trendline match.
    """
    snap = snapshot_matches(panel, as_of, episodes, grid, features)
    cols = [
        "episode", "week", "weeks_from_peak", "weeks_from_trough",
        "snapshot_similarity", "trend_similarity", "speed_ratio",
    ]  # fmt: skip
    if snap.empty:
        return pd.DataFrame(columns=cols)
    limit = last_known_window_end(as_of, grid)
    if limit is None:
        raise DataError(f"{as_of:%Y-%m-%d}: the grid is too short")
    known = panel.index[panel.index <= limit]
    parts = []
    for length in LENGTHS:
        costs = stretch_costs(panel, as_of, length, pd.DatetimeIndex(known), scores)
        trend = trendline_matches(panel, as_of, episodes, grid, length, costs, scores)
        sim = trend_similarity(costs["cost"].to_numpy(), trend["cost"].to_numpy(dtype="float64"))
        parts.append(
            pd.DataFrame(
                {"trend_similarity": sim, "speed_ratio": trend["speed_ratio"].to_numpy()},
                index=pd.Index(trend["episode"], name="episode"),
                dtype="float64",
            )
        )
    trend_all = pd.concat(parts).groupby(level="episode").mean()
    out = snap.rename(columns={"similarity": "snapshot_similarity"}).join(
        trend_all, on="episode", how="inner"
    )
    return out[cols].reset_index(drop=True)


def combined_similarity(cands: pd.DataFrame, blend: float) -> pd.Series:
    """Return blend x snapshot similarity + (1 - blend) x trendline similarity (0-100)."""
    if not 0.0 <= blend <= 1.0:
        raise DataError("blend must be between 0 and 1")
    out: pd.Series = blend * cands["snapshot_similarity"].astype("float64") + (1.0 - blend) * cands[
        "trend_similarity"
    ].astype("float64")
    return out


def select_matches(cands: pd.DataFrame, blend: float, min_similarity: float) -> pd.DataFrame:
    """Return the closest matches: `similarity` = blend x snapshot + (1 - blend) x trendline,
    at least `min_similarity`, one per calendar clock week (the higher similarity, then the
    earlier row), best first, at most `MAX_MATCHES`. Fewer than `MIN_MATCHES` rows means "no
    close historical match"."""
    sim = combined_similarity(cands, blend).to_numpy(dtype="float64")
    weeks = pd.DatetimeIndex(cands["week"]).as_unit("s").asi8
    pos = select_positions(sim, weeks, min_similarity)
    out = cands.iloc[pos].copy()
    out["similarity"] = sim[pos]
    return out.reset_index(drop=True)


def select_positions(
    similarity: np.ndarray,
    week_codes: np.ndarray,
    min_similarity: float,
    eligible: np.ndarray | None = None,
) -> np.ndarray:
    """Return the row positions `select_matches` keeps, best first: rows that are `eligible`
    (all if None) with `similarity` at least `min_similarity` (NaN never), one per value of
    `week_codes` (the higher similarity, then the earlier row), at most `MAX_MATCHES`."""
    keep = np.isfinite(similarity) & (similarity >= min_similarity - _TOL)
    if eligible is not None:
        keep &= eligible
    idx = np.flatnonzero(keep)
    order = idx[np.argsort(-similarity[idx], kind="stable")]
    _, first = np.unique(week_codes[order], return_index=True)
    out: np.ndarray = order[np.sort(first)][:MAX_MATCHES]
    return out


def match_outcomes(
    e: Episode,
    week: pd.Timestamp,
    speed_ratio: float,
    closes: pd.Series,
    grid: pd.DatetimeIndex,
) -> dict[str, float]:
    """Return what followed the clock `week` of episode `e`, in today's weeks.

    `further_decline`: the fall (a fraction) from the week's close to the lowest close within
    52 x speed_ratio episode weeks (0 if none is lower); `weeks_to_low`: weeks until that close;
    `weeks_to_recovery`: weeks until the episode's recovery close (0 if already past, `inf` if
    after the window); `fall_10_6m` etc.: 1.0 if the lowest close within that horizon is at
    least that far below the week's close. Nothing after the window's last week is read;
    `censored` is 1.0 when the 12-month horizon is cut there. `closes` are the episode index's
    daily closes.
    """
    if not speed_ratio > 0:
        raise DataError("speed ratio must be positive")
    c = int(grid.searchsorted(week, side="left"))
    if c >= len(grid) or grid[c] != week:
        raise DataError(f"{week:%Y-%m-%d} is not a grid week")
    it = int(grid.searchsorted(e.decline.trough, side="left"))
    w_end = min(it + WEEKS_AFTER_TROUGH, len(grid) - 1)
    if c > w_end:
        raise DataError(f"{week:%Y-%m-%d} is after the window of {e.id}")
    start = closes.loc[:week]
    if start.empty:
        raise DataError(f"no close on or before {week:%Y-%m-%d}")
    base = float(start.iloc[-1])
    out: dict[str, float] = {}
    for name, h in HORIZON_WEEKS.items():
        end = min(c + round(h * speed_ratio), w_end)
        ahead = closes.loc[(closes.index > week) & (closes.index <= grid[end])]
        low = float(ahead.min()) if len(ahead) else base
        fall = max(0.0, 1.0 - low / base)
        for tag, size in FALLS.items():
            out[f"fall_{tag}_{name}"] = 1.0 if fall >= size - _TOL else 0.0
        if name == "12m":
            out["further_decline"] = fall
            if fall > 0.0:
                low_day = ahead.index[int(np.argmin(ahead.to_numpy(dtype="float64")))]
                out["weeks_to_low"] = (int(grid.searchsorted(low_day)) - c) / speed_ratio
            else:
                out["weeks_to_low"] = 0.0
            out["censored"] = 1.0 if c + round(h * speed_ratio) > w_end else 0.0
    rec = e.decline.recovery
    if rec is None or rec > grid[w_end]:
        out["weeks_to_recovery"] = float("inf")
    elif rec <= week:
        out["weeks_to_recovery"] = 0.0
    else:
        out["weeks_to_recovery"] = (int(grid.searchsorted(rec)) - c) / speed_ratio
    return out


def weighted_quantiles(
    values: np.ndarray, weights: np.ndarray, qs: Sequence[float] = QUANTILES
) -> np.ndarray:
    """Return the weighted quantiles of `values`: for each q, the smallest value whose share of
    the total weight at or below it reaches q (no interpolation; `inf` values allowed)."""
    if len(values) == 0 or len(values) != len(weights):
        raise DataError("need values with one weight each")
    if (weights < 0).any() or weights.sum() <= 0:
        raise DataError("weights must be non-negative with a positive sum")
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[order]
    cum = np.cumsum(w) / w.sum()
    idx = np.searchsorted(cum, np.asarray(qs) - 1e-9, side="left")
    out: np.ndarray = v[np.minimum(idx, len(v) - 1)]
    return out


@dataclass(frozen=True)
class Forecast:
    """The analog forecast for one date. `matches` holds the selected matches with their
    outcomes and `weight` (similarity, summing to 1); `ranges` one row per target with the
    `QUANTILES` (q10, q25, q50, q75, q90); `chances` the weighted shares of `fall_*` outcomes;
    `decline_type` the weighted share of matches carrying each trigger tag ("untagged" for
    none); `agreement` the weighted interquartile range of the further decline (percentage
    points, lower = matches agree more); `best_similarity` against `typical_similarity` (the
    median over all candidate episodes) is the match-quality gauge."""

    matches: pd.DataFrame
    ranges: pd.DataFrame
    chances: dict[str, float]
    near_miss_share: float
    censored_share: float
    best_similarity: float
    typical_similarity: float
    agreement: float
    decline_type: dict[str, float]


def build_forecast(
    cands: pd.DataFrame,
    episodes: Sequence[Episode],
    closes: Mapping[str, pd.Series],
    grid: pd.DatetimeIndex,
    blend: float,
    min_similarity: float,
    tags: Mapping[str, Sequence[str]],
    near_miss_weeks: pd.DatetimeIndex,
) -> Forecast | None:
    """Return the forecast from the candidates of one date, or None if fewer than `MIN_MATCHES`
    qualify ("no close historical match"). `closes` maps each episode's index ("spx", "ixic") to
    its daily closes known as of the date; `tags` maps episode id to its trigger tags
    (`library.tag_names`); `near_miss_weeks` are the weeks in a near-miss run known as of the
    date."""
    picked = select_matches(cands, blend, min_similarity)
    if len(picked) < MIN_MATCHES or picked["similarity"].sum() <= 0:
        return None
    by_id = {e.id: e for e in episodes}
    rows = []
    for eid, week, ratio in zip(
        picked["episode"], picked["week"], picked["speed_ratio"].astype("float64"), strict=True
    ):
        e = by_id[str(eid)]
        rows.append(match_outcomes(e, pd.Timestamp(week), float(ratio), closes[e.index], grid))
    m = pd.concat([picked, pd.DataFrame(rows)], axis=1)
    w = m["similarity"].to_numpy(dtype="float64")
    w = w / w.sum()
    m["weight"] = w
    ranges = pd.DataFrame(
        [weighted_quantiles(m[t].to_numpy(dtype="float64"), w) for t in TARGETS],
        index=list(TARGETS),
        columns=[f"q{round(q * 100)}" for q in QUANTILES],
    )
    chances = {
        f"fall_{tag}_{h}": float((m[f"fall_{tag}_{h}"] * w).sum())
        for h in HORIZON_WEEKS
        for tag in FALLS
    }
    shares: dict[str, float] = {}
    for eid, wt in zip(m["episode"], w, strict=True):
        for t in tags.get(str(eid), ()) or ("untagged",):
            shares[t] = shares.get(t, 0.0) + float(wt)
    q25, q75 = weighted_quantiles(m["further_decline"].to_numpy(dtype="float64"), w, (0.25, 0.75))
    return Forecast(
        matches=m,
        ranges=ranges,
        chances=chances,
        near_miss_share=float(w[m["week"].isin(near_miss_weeks).to_numpy()].sum()),
        censored_share=float((m["censored"] * w).sum()),
        best_similarity=float(m["similarity"].iloc[0]),
        typical_similarity=float(combined_similarity(cands, blend).median()),
        agreement=100.0 * float(q75 - q25),
        decline_type=dict(sorted(shares.items(), key=lambda kv: (-kv[1], kv[0]))),
    )


def differences(
    panel: pd.DataFrame,
    as_of: pd.Timestamp,
    weeks: Sequence[pd.Timestamp],
    top: int = 3,
    features: Sequence[str] = SNAPSHOT_FEATURES,
) -> list[list[tuple[str, float]]]:
    """Return, for each match week, the `top` category scores that differ most between today
    and that week: (feature, today minus the match in percentile points among the weeks known
    as of `as_of`), largest gap first. Features missing on either side are left out."""
    pct = known_percentiles(panel, as_of, features)
    names = list(pct.columns)
    today = pct.loc[as_of].to_numpy(dtype="float64")
    out = []
    for wk in weeks:
        gap = today - pct.loc[wk].to_numpy(dtype="float64")
        ok = np.flatnonzero(np.isfinite(gap))
        order = ok[np.argsort(-np.abs(gap[ok]), kind="stable")][:top]
        out.append([(str(names[j]), float(gap[j])) for j in order])
    return out


def near_miss_weeks(runs: Sequence[WarningRun], grid: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the grid weeks inside the runs whose outcome is "near_miss"."""
    keep = np.zeros(len(grid), dtype=bool)
    for r in runs:
        if r.outcome == "near_miss":
            keep |= (grid >= r.start) & (grid <= r.end)
    return grid[keep]


NO_SKILL = (
    "No forecast skill: before 2000 these matches did worse than weighting every past episode "
    "week equally (reports/phase3_gate.md). Shown as history, not as a prediction."
)


def _weeks(x: float) -> str:
    return "beyond the record" if not np.isfinite(x) else f"{x:.0f}"


def render(
    fc: Forecast | None,
    as_of: pd.Timestamp,
    n_candidates: int,
    blend: float,
    min_similarity: float,
    diffs: Sequence[Sequence[tuple[str, float]]] = (),
    benchmark: np.ndarray | None = None,
    subject: str = "S&P 500",
    notice: str = NO_SKILL,
    decline_types: bool = True,
) -> str:
    """Return the matches and what followed them as plain text for `sd analog`. Shown as
    history, not as a forecast (owner, 2026-12-01): `benchmark` holds the `QUANTILES` of the
    further decline over every week of the same episodes, equally weighted. `subject` names the
    index the episodes and outcomes come from; `notice` is the no-skill line; `decline_types`
    False leaves out the decline-type line (sector declines carry no trigger tags)."""
    head = [
        f"Past weeks like {as_of:%Y-%m-%d}, and what followed ({subject}; blend {blend:.2f}, "
        f"minimum similarity {min_similarity:.0f}; {n_candidates} candidate episodes)",
        notice,
    ]
    if fc is None:
        return "\n".join([*head, "No close historical match."])
    m = fc.matches
    lines: list[str] = [
        *head,
        f"Match quality: best similarity {fc.best_similarity:.1f} against a typical "
        f"{fc.typical_similarity:.1f}. Agreement: the middle half of further declines spans "
        f"{fc.agreement:.1f} percentage points.",
        f"Near-miss share {100 * fc.near_miss_share:.0f}%; horizon cut by an episode's end "
        f"{100 * fc.censored_share:.0f}%.",
        "",
        "Matches (clock week; weeks from peak / trough; speed ratio; similarity snapshot, "
        "trendline, combined; further decline in 12 months):",
    ]
    for i, r in enumerate(m.to_dict("records")):
        lines.append(
            f"  {r['episode']:<22} {pd.Timestamp(r['week']):%Y-%m-%d}  "
            f"{int(r['weeks_from_peak']):+4d} / {int(r['weeks_from_trough']):+4d}  "
            f"x{float(r['speed_ratio']):.2f}  {float(r['snapshot_similarity']):5.1f} "
            f"{float(r['trend_similarity']):5.1f} {float(r['similarity']):5.1f}  "
            f"{100 * float(r['further_decline']):5.1f}%" + ("  (cut)" if r["censored"] else "")
        )
        if i < len(diffs) and diffs[i]:
            gaps = ", ".join(f"{f} {g:+.0f}" for f, g in diffs[i])
            lines.append(f"      today minus match (percentile points): {gaps}")
    q10, q25, q50, q75, q90 = fc.ranges.loc["further_decline"].to_numpy(dtype="float64")
    lines += [
        "",
        "What followed these past weeks: weighted median [50% range] [80% range], in today's "
        "weeks:",
        f"  further decline within 12 months: {100 * q50:.1f}% [{100 * q25:.1f}, "
        f"{100 * q75:.1f}] [{100 * q10:.1f}, {100 * q90:.1f}]",
    ]
    if benchmark is not None:
        b10, b25, b50, b75, b90 = (100 * float(x) for x in benchmark)
        lines.append(
            f"  benchmark, every week of the same episodes equally weighted: {b50:.1f}% "
            f"[{b25:.1f}, {b75:.1f}] [{b10:.1f}, {b90:.1f}]"
        )
    for t, label in (
        ("weeks_to_low", "weeks to that low"),
        ("weeks_to_recovery", "weeks to recovery"),
    ):
        q10, q25, q50, q75, q90 = (
            _weeks(float(x)) for x in fc.ranges.loc[t].to_numpy(dtype="float64")
        )
        lines.append(f"  {label}: {q50} [{q25}, {q75}] [{q10}, {q90}]")
    ch = fc.chances
    lines += [
        f"  chance of a further 10% / 20% fall: within 6 months {100 * ch['fall_10_6m']:.0f}% / "
        f"{100 * ch['fall_20_6m']:.0f}%, within 12 months {100 * ch['fall_10_12m']:.0f}% / "
        f"{100 * ch['fall_20_12m']:.0f}%",
    ]
    if decline_types:
        lines.append(
            "Decline type (share of matches carrying each tag, entered with hindsight): "
            + ", ".join(f"{t} {100 * s:.0f}%" for t, s in fc.decline_type.items())
        )
    return "\n".join(lines)
