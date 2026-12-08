"""Snapshot match (spec/09 "Matching" 1, CLAUDE.md §13 phase 3 step 2).

Compares one week's category scores with every week of the past episodes. Every number here is
known as of the match date: the category scores come from the cache of as-of outputs, they are
re-ranked among the weeks up to the match date, the covariance uses only those weeks, and an
episode is a candidate only once its record and its weekly window are complete and a year old.

Distance: Mahalanobis on the percentiles, with a Ledoit-Wolf shrunk covariance (the category
scores are strongly correlated, so the plain inverse weights noise heavily). Similarity: 100
times the chance that two independent weeks from the same normal distribution would be farther
apart (their difference has twice the covariance, so d^2 / 2 is chi-square with k degrees of
freedom). Features missing on either side are left out, and k counts the shared ones.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from second_derivative.analog.events import SWING_REVERSAL, declines_from_highs, swing_declines
from second_derivative.analog.library import (
    MIN_DEPTH,
    WEEKS_AFTER_TROUGH,
    WEEKS_BEFORE_PEAK,
    Episode,
    IndexId,
    in_recession,
)
from second_derivative.errors import DataError

# One column per category score in the cache. `rebound.credit` is left out: it is the same
# series as `bottoming.credit` (same indicators and signs), and a duplicate makes the covariance
# singular.
SNAPSHOT_FEATURES: tuple[str, ...] = (
    "correction_risk.breadth",
    "correction_risk.credit",
    "correction_risk.monetary",
    "correction_risk.sentiment",
    "correction_risk.theme",
    "correction_risk.valuation",
    "recession_risk.consumer_global",
    "recession_risk.credit",
    "recession_risk.earnings",
    "recession_risk.macro",
    "recession_risk.monetary",
    "bottoming.breadth",
    "bottoming.credit",
    "bottoming.leverage",
    "bottoming.sentiment",
    "rebound.breadth",
)
# An episode is a candidate once its weekly window ended at least this many weeks before the
# match date, so today's recent past (which the trendline match also reads) never matches itself.
PURGE_WEEKS = 52
# A comparison needs at least this share of the match date's features on both sides.
MIN_SHARED = 0.5
# The covariance needs at least this many complete weeks known as of the match date.
MIN_COV_WEEKS = 104
_TOL = 1e-12


def usable_from(e: Episode, closes: pd.Series, grid: pd.DatetimeIndex) -> pd.Timestamp | None:
    """Return the first date the episode may be matched against, or None if never in `grid`.

    That is the later of (1) the date its trough became final: the recovery to the peak for a
    primary episode, the close `SWING_REVERSAL` above the trough for a zigzag leg; and (2) the
    grid week `PURGE_WEEKS` after its window's last week (`WEEKS_AFTER_TROUGH` after the trough's
    week). Before that date the episode's record or window could still change. A leg's own
    `recovery` field may lie after this date and must not be read as known.
    """
    d = e.decline
    if e.kind == "episode":
        final = d.recovery
    else:
        after = closes.loc[d.trough :].iloc[1:]
        up = after.index[
            after.to_numpy(dtype="float64") >= d.trough_close * (1.0 + SWING_REVERSAL) - _TOL
        ]
        final = pd.Timestamp(up[0]) if len(up) else None
    if final is None:
        return None
    i = int(grid.searchsorted(d.trough, side="left")) + WEEKS_AFTER_TROUGH + PURGE_WEEKS
    if i >= len(grid):
        return None
    return max(pd.Timestamp(grid[i]), final)


def last_known_window_end(as_of: pd.Timestamp, grid: pd.DatetimeIndex) -> pd.Timestamp | None:
    """Return the latest grid week an episode's window may end on and still be matched as of
    `as_of`: `PURGE_WEEKS` grid weeks before the last grid week on or before `as_of` (the rule
    `usable_from` applies; counting days instead disagrees when a grid week ends early, as on
    Good Friday). None if the grid is too short."""
    i = int(grid.searchsorted(as_of, side="right")) - 1 - PURGE_WEEKS
    return pd.Timestamp(grid[i]) if i >= 0 else None


def window_weeks(e: Episode, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Return the episode's window weeks (as in `library.weekly_history`) with their
    `weeks_from_peak` and `weeks_from_trough`, indexed by week."""
    ip = int(grid.searchsorted(e.decline.peak, side="left"))
    it = int(grid.searchsorted(e.decline.trough, side="left"))
    pos = np.arange(max(ip - WEEKS_BEFORE_PEAK, 0), min(it + WEEKS_AFTER_TROUGH, len(grid) - 1) + 1)
    return pd.DataFrame(
        {"weeks_from_peak": pos - ip, "weeks_from_trough": pos - it}, index=grid[pos], dtype="int64"
    )


def known_percentiles(
    panel: pd.DataFrame, as_of: pd.Timestamp, features: Sequence[str] = SNAPSHOT_FEATURES
) -> pd.DataFrame:
    """Return the panel's weeks up to `as_of`, each of `features` as the percentile (0-100) of
    its value among that column's values in those weeks (average rank for ties; NaN stays NaN)."""
    known = panel.loc[:as_of, list(features)].astype("float64")
    out: pd.DataFrame = known.rank(pct=True, method="average") * 100.0
    return out


def shrunk_covariance(x: np.ndarray) -> np.ndarray:
    """Return the Ledoit-Wolf (2004) covariance of the rows of `x` (n weeks by p features):
    the sample covariance (divided by n) shrunk toward a multiple of the identity by the
    estimated optimal intensity."""
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    mu = float(np.trace(s)) / p
    target = mu * np.eye(p)
    d2 = float(((s - target) ** 2).sum()) / p
    if d2 <= _TOL:
        return np.asarray(s, dtype="float64")
    # Mean squared distance of the one-week outer products from s, divided by n.
    b2_bar = float((((xc**2).sum(axis=1)) ** 2).sum() - n * (s**2).sum()) / (p * n**2)
    shrink = min(b2_bar, d2) / d2
    out: np.ndarray = (1.0 - shrink) * s + shrink * target
    return out


def mahalanobis_sq(
    today: np.ndarray, candidates: np.ndarray, cov: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return each candidate row's squared Mahalanobis distance from `today` and the number of
    features it shares with `today` (both finite). The distance uses the covariance block of the
    shared features; it is NaN when none are shared."""
    d2 = np.full(len(candidates), np.nan)
    shared = np.isfinite(candidates) & np.isfinite(today)
    k = shared.sum(axis=1)
    patterns, inverse = np.unique(shared, axis=0, return_inverse=True)
    for j, mask in enumerate(patterns):
        if not mask.any():
            continue
        rows = np.flatnonzero(inverse.ravel() == j)
        diff = candidates[np.ix_(rows, np.flatnonzero(mask))] - today[mask]
        sol = np.linalg.solve(cov[np.ix_(mask, mask)], diff.T)
        d2[rows] = (diff * sol.T).sum(axis=1)
    return d2, k


def similarity(d2: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Return the similarity (0-100) for squared distances `d2` over `k` shared features: 100
    times the chi-square(k) chance of exceeding d2 / 2. NaN where d2 is NaN or k is 0."""
    out = np.full(len(d2), np.nan)
    ok = np.isfinite(d2) & (k > 0)
    out[ok] = 100.0 * np.asarray(stats.chi2.sf(d2[ok] / 2.0, k[ok]), dtype="float64")
    return out


def week_similarity(
    panel: pd.DataFrame,
    as_of: pd.Timestamp,
    weeks: pd.DatetimeIndex,
    features: Sequence[str] = SNAPSHOT_FEATURES,
) -> pd.DataFrame:
    """Return, for each of `weeks` (all on or before `as_of`), its squared distance `d2`, shared
    feature count `k` and `similarity` to the week `as_of`, from the panel's values known as of
    `as_of`. Features the as-of week lacks are not used at all; a week sharing fewer than
    `MIN_SHARED` of the rest gets NaN. `features`: the panel columns compared."""
    if len(weeks) and weeks.max() > as_of:
        raise DataError("candidate weeks must be on or before the match date")
    pct = known_percentiles(panel, as_of, features)
    if as_of not in pct.index:
        raise DataError(f"{as_of:%Y-%m-%d} is not a week of the panel")
    today_all = pct.loc[as_of].to_numpy(dtype="float64")
    use = np.isfinite(today_all)
    if use.sum() < max(2, int(np.ceil(MIN_SHARED * len(features)))):
        raise DataError(f"{as_of:%Y-%m-%d}: too few category scores to match")
    x = pct.to_numpy(dtype="float64")[:, use]
    complete = x[np.isfinite(x).all(axis=1)]
    if len(complete) < MIN_COV_WEEKS:
        raise DataError(f"{as_of:%Y-%m-%d}: {len(complete)} complete weeks, {MIN_COV_WEEKS} needed")
    cov = shrunk_covariance(complete)
    cand = pct.reindex(weeks).to_numpy(dtype="float64")[:, use]
    d2, k = mahalanobis_sq(today_all[use], cand, cov)
    too_few = k < MIN_SHARED * use.sum() - _TOL
    d2[too_few] = np.nan
    return pd.DataFrame({"d2": d2, "k": k, "similarity": similarity(d2, k)}, index=weeks)


def known_episodes(
    index: IndexId,
    closes: pd.Series,
    usrec: pd.Series,
    as_of: pd.Timestamp,
    grid: pd.DatetimeIndex,
) -> list[Episode]:
    """Return the episodes that can be matched as of `as_of`, ordered as `build_episodes`:
    built from the closes up to `as_of` only, and kept if `usable_from` is on or before it.

    A leg is dropped as a copy of a primary episode only if that primary has recovered.
    `build_episodes` also drops a leg equal to a primary that is still open, but that primary's
    trough is not final: on later data the leg can become distinct, so a leg confirmed by the
    as-of date stays a candidate. The NBER flag (`usrec`) is read in full; matching ignores it.
    """
    known = closes.loc[:as_of]
    primary = [d for d in declines_from_highs(known, MIN_DEPTH) if d.recovery is not None]
    keys = {(d.peak, d.trough) for d in primary}
    legs = [d for d in swing_declines(known, SWING_REVERSAL) if (d.peak, d.trough) not in keys]
    eps = [Episode(index, "episode", d, in_recession(d, usrec)) for d in primary]
    eps += [Episode(index, "leg", d, in_recession(d, usrec)) for d in legs]
    eps.sort(key=lambda e: (e.decline.peak, e.kind != "episode", e.decline.trough))
    return [e for e in eps if (u := usable_from(e, known, grid)) is not None and u <= as_of]


def snapshot_matches(
    panel: pd.DataFrame,
    as_of: pd.Timestamp,
    episodes: Sequence[Episode],
    grid: pd.DatetimeIndex,
    features: Sequence[str] = SNAPSHOT_FEATURES,
) -> pd.DataFrame:
    """Return one row per episode that has a comparable week: its id, the best-matching week of
    its window (the clock position, the earliest on a tie), that week's `weeks_from_peak` and
    `weeks_from_trough`, `d2`, `k` and `similarity`; sorted by similarity, best first.

    `episodes` must be known as of `as_of` (`known_episodes`); an episode whose window is not
    over `PURGE_WEEKS` before `as_of` is an error.
    """
    cols = ["episode", "week", "weeks_from_peak", "weeks_from_trough", "d2", "k", "similarity"]
    windows = [(e, window_weeks(e, grid)) for e in episodes]
    limit = last_known_window_end(as_of, grid)
    for e, win in windows:
        if limit is None or win.index[-1] > limit:
            raise DataError(f"{e.id} is not known as of {as_of:%Y-%m-%d}")
    if not windows:
        return pd.DataFrame(columns=cols)
    all_weeks = pd.DatetimeIndex(sorted({w for _, win in windows for w in win.index}))
    sims = week_similarity(panel, as_of, all_weeks, features)
    rows = []
    for e, win in windows:
        s = sims.loc[win.index]
        if s["similarity"].isna().all():
            continue
        best = s.index[int(np.nanargmax(s["similarity"].to_numpy()))]  # first on a tie
        rows.append(
            {"episode": e.id, "week": best, **win.loc[best].to_dict(), **s.loc[best].to_dict()}
        )
    out = pd.DataFrame(rows, columns=cols)
    out = out.sort_values(["similarity", "week"], ascending=[False, True], kind="stable")
    return out.reset_index(drop=True)
