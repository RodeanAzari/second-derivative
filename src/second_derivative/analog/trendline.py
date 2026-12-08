"""Trendline match (spec/09 "Matching" 2, CLAUDE.md §13 phase 3 step 3).

Compares the path of the four scores over the last 26 or 52 weeks with stretches of each past
episode, by dynamic time warping (DTW) inside a Sakoe-Chiba band. Every number is known as of
the match date: the scores come from the cache of as-of outputs, and the candidates are the
episodes `snapshot.known_episodes` returns, whose windows ended at least 52 weeks before.

A query of L weeks is compared with every stretch of M weeks of score history that ends in an
episode's window, for M from L * (1 - MAX_WARP) to L * (1 + MAX_WARP). The stretch's last week is
the **aligned position**; M / L is the **speed ratio**: episode weeks per week of today, so above
1 today is moving faster than the episode did. Inside a comparison the band keeps every aligned
pair within MAX_WARP of the diagonal (as shares of each series' length).

Cost: symmetric DTW (a diagonal step counts twice) divided by L + M, so it is a weighted mean of
the weekly gaps; the gap is the root-mean-square difference of the scores (0-100 points) present
in both weeks (Recession Risk starts in 1971, the other three in 1963). The lowest cost wins;
ties go to the earliest week, then to the speed ratio nearest 1.
"""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from second_derivative.analog.library import SCORES, Episode
from second_derivative.analog.snapshot import last_known_window_end, window_weeks
from second_derivative.errors import DataError

LENGTHS = (26, 52)
MAX_WARP = 0.25
# A comparison needs at least this many scores complete in both the query and the stretch.
MIN_SCORES = 2


def band(n_query: int, n_cand: int, max_warp: float = MAX_WARP) -> np.ndarray:
    """Return the (n_query, n_cand) mask of cells inside the Sakoe-Chiba band: |i / (L - 1) -
    j / (M - 1)| <= max_warp, positions taken as shares of each series' length."""
    if n_query < 2 or n_cand < 2:
        raise DataError("both series need at least two weeks")
    a = np.arange(n_query)[:, None] / (n_query - 1)
    b = np.arange(n_cand)[None, :] / (n_cand - 1)
    out: np.ndarray = np.abs(a - b) <= max_warp + 1e-12
    return out


def dtw_cost(local: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return the normalised symmetric DTW cost of each comparison.

    `local` is (n, L, M): the gap between query week i and candidate week j of comparison n.
    Steps: diagonal (weight 2), down or right (weight 1); the path starts at (0, 0) with weight
    2 and ends at (L - 1, M - 1), so every path's weights sum to L + M and the result is a
    weighted mean of gaps. Only cells in `mask` are allowed (each row one contiguous run, as
    `band` gives). NaN for a comparison with a NaN gap in the mask; inf when no path fits.
    """
    n, n_q, n_c = local.shape
    return _dtw(lambda i, lo, hi: local[:, i, lo : hi + 1], n, n_q, n_c, mask)


def _dtw(
    row_gaps: Callable[[int, int, int], np.ndarray], n: int, n_q: int, n_c: int, mask: np.ndarray
) -> np.ndarray:
    """`dtw_cost` with the gaps of query week i and candidate weeks lo..hi given by `row_gaps`."""
    bad = np.zeros(n, dtype=bool)
    prev = np.full((n, n_c), np.inf)
    for i in range(n_q):
        cols = np.flatnonzero(mask[i])
        if len(cols) == 0:
            return np.full(n, np.inf)
        lo, hi = int(cols[0]), int(cols[-1])
        if hi - lo + 1 != len(cols):
            raise DataError("each mask row must be one contiguous run")
        d = row_gaps(i, lo, hi)
        nan = np.isnan(d)
        bad |= nan.any(axis=1)
        d = np.where(nan, 0.0, d)
        if i == 0:
            entry = np.full_like(d, np.inf)
            if lo == 0:
                entry[:, 0] = 2.0 * d[:, 0]
        else:
            entry = prev[:, lo : hi + 1] + d  # down
            if lo > 0:
                entry = np.minimum(entry, prev[:, lo - 1 : hi] + 2.0 * d)  # diagonal
            else:
                entry[:, 1:] = np.minimum(entry[:, 1:], prev[:, :hi] + 2.0 * d[:, 1:])
        # Right steps along the row: g_j = min(entry_j, g_(j-1) + d_j), a running minimum of
        # entry_k - S_k plus S_j, where S is the row's cumulative gap.
        cum = np.cumsum(d, axis=1)
        row = cum + np.minimum.accumulate(entry - cum, axis=1)
        prev = np.full((n, n_c), np.inf)
        prev[:, lo : hi + 1] = row
    out: np.ndarray = prev[:, -1] / (n_q + n_c)
    out[bad] = np.nan
    return out


def week_gaps(query: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Return the (L, T) gaps between each query week and each panel week: the root-mean-square
    difference over the scores present in both (0-100 points); NaN where fewer than
    `MIN_SCORES` are."""
    both = np.isfinite(query)[:, None, :] & np.isfinite(values)[None, :, :]
    diff = np.where(both, query[:, None, :] - values[None, :, :], 0.0)
    k = both.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        out: np.ndarray = np.sqrt((diff**2).sum(axis=2) / k)
    out[k < MIN_SCORES] = np.nan
    return out


def stretch_costs(
    panel: pd.DataFrame,
    as_of: pd.Timestamp,
    length: int,
    ends: pd.DatetimeIndex,
    scores: Sequence[str] = SCORES,
) -> pd.DataFrame:
    """Return, for each week in `ends`, the best (lowest-cost) stretch ending there: its `cost`
    (score points) and `speed_ratio`, compared with the `length` weeks of the `scores` up to
    `as_of`. Only panel weeks up to `as_of` are read. NaN where no stretch is comparable."""
    known = panel.loc[:as_of, list(scores)].astype("float64")
    if as_of not in known.index:
        raise DataError(f"{as_of:%Y-%m-%d} is not a week of the panel")
    if len(known) < length:
        raise DataError(f"{as_of:%Y-%m-%d}: fewer than {length} weeks of scores")
    query = known.to_numpy()[-length:]
    if np.isfinite(query).all(axis=0).sum() < MIN_SCORES:
        raise DataError(f"{as_of:%Y-%m-%d}: too few complete score paths to match")
    pos = known.index.get_indexer(ends)
    if (pos < 0).any():
        raise DataError("every end week must be a panel week on or before the match date")
    values = known.to_numpy()
    gaps = week_gaps(query, values)
    lo = int(np.ceil(length * (1 - MAX_WARP) - 1e-9))
    hi = int(np.floor(length * (1 + MAX_WARP) + 1e-9))
    best_cost = np.full(len(ends), np.inf)
    best_m = np.zeros(len(ends), dtype="int64")
    for m in sorted(range(lo, hi + 1), key=lambda x: (abs(x - length), x)):
        ok = pos >= m - 1
        if not ok.any():
            continue
        starts = pos[ok] - (m - 1)

        def rows(i: int, a: int, b: int, starts: np.ndarray = starts) -> np.ndarray:
            out: np.ndarray = gaps[i][starts[:, None] + np.arange(a, b + 1)[None, :]]
            return out

        cost = _dtw(rows, len(starts), length, m, band(length, m))
        idx = np.flatnonzero(ok)
        better = np.isfinite(cost) & (cost < best_cost[idx] - 1e-12)
        best_cost[idx[better]] = cost[better]
        best_m[idx[better]] = m
    found = np.isfinite(best_cost)
    return pd.DataFrame(
        {
            "cost": np.where(found, best_cost, np.nan),
            "speed_ratio": np.where(found, best_m / length, np.nan),
        },
        index=ends,
    )


def trendline_matches(
    panel: pd.DataFrame,
    as_of: pd.Timestamp,
    episodes: Sequence[Episode],
    grid: pd.DatetimeIndex,
    length: int,
    costs: pd.DataFrame | None = None,
    scores: Sequence[str] = SCORES,
) -> pd.DataFrame:
    """Return one row per episode with a comparable stretch: its id, the aligned week (the
    window week where the best stretch ends), that week's `weeks_from_peak` and
    `weeks_from_trough`, `speed_ratio` and `cost`; sorted by cost, lowest first.

    `episodes` must be known as of `as_of` (`snapshot.known_episodes`); an episode whose window
    is not over `PURGE_WEEKS` before `as_of` is an error. `costs`, if given, is the output of
    `stretch_costs` for the same panel, date and length over end weeks that include every
    window week in the panel; it saves computing them again.
    """
    cols = ["episode", "week", "weeks_from_peak", "weeks_from_trough", "speed_ratio", "cost"]
    windows = [(e, window_weeks(e, grid)) for e in episodes]
    limit = last_known_window_end(as_of, grid)
    for e, win in windows:
        if limit is None or win.index[-1] > limit:
            raise DataError(f"{e.id} is not known as of {as_of:%Y-%m-%d}")
    if not windows:
        return pd.DataFrame(columns=cols)
    in_panel = panel.index[panel.index <= as_of]
    all_weeks = pd.DatetimeIndex(sorted({w for _, win in windows for w in win.index}))
    all_weeks = all_weeks[all_weeks.isin(in_panel)]
    if costs is None:
        costs = stretch_costs(panel, as_of, length, all_weeks, scores)
    elif not all_weeks.isin(costs.index).all():
        raise DataError("the given costs miss some window weeks")
    rows = []
    for e, win in windows:
        c = costs.reindex(win.index)
        if c["cost"].isna().all():
            continue
        best = c.index[int(np.nanargmin(c["cost"].to_numpy()))]  # first on a tie
        rows.append(
            {"episode": e.id, "week": best, **win.loc[best].to_dict(), **c.loc[best].to_dict()}
        )
    out = pd.DataFrame(rows, columns=cols)
    out = out.sort_values(["cost", "week"], kind="stable")
    return out.reset_index(drop=True)
