"""Resampling for metric uncertainty (M1, spec/10 §10c.5): stationary block bootstrap
(Politis & Romano 1994), episode bootstrap and calendar-block bootstrap.

Each resampler returns integer row positions; the caller applies the same positions to every
aligned array (indicator, label, flag, forecast), so they are resampled jointly. Randomness
comes only from the `numpy.random.Generator` passed in (CLAUDE.md §15.2).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from arch.bootstrap import optimal_block_length
from numpy.typing import ArrayLike, NDArray

from second_derivative.errors import DataError

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]
MIN_BLOCK_ROWS = 11  # what `arch.bootstrap.optimal_block_length` accepts


def stationary_indices(n: int, mean_block: float, rng: np.random.Generator) -> Ints:
    """Return n positions in 0..n-1 drawn by the stationary bootstrap: blocks start at a random
    position, continue to the next position (wrapping at the end) and end with probability
    1/mean_block at each step, so block lengths are geometric with mean `mean_block`."""
    if n < 1:
        raise DataError("stationary_indices needs n >= 1")
    if mean_block < 1:
        raise DataError("mean_block must be at least 1")
    new_block = rng.random(n) < 1.0 / mean_block
    new_block[0] = True
    starts = rng.integers(0, n, size=n)
    # Position of the latest block start at or before each step, and the offset into it.
    block_id = np.cumsum(new_block) - 1
    first_step = np.flatnonzero(new_block)
    offset = np.arange(n) - first_step[block_id]
    return np.asarray((starts[first_step][block_id] + offset) % n, dtype="int64")


def block_length(x: ArrayLike, min_length: float) -> float:
    """Return the mean block length: Politis & White (2004, as corrected by Patton, Politis &
    White 2009) for the stationary bootstrap, never below `min_length` (the label horizon in
    grid steps, e.g. 52 weeks for a 12-month label, §10c.5). `x` is one series or several
    columns (the longest suggested length is used). A series that never changes suggests no
    length, so it gets `min_length`. `DataError` below `MIN_BLOCK_ROWS` rows,
    where the length cannot be estimated."""
    a = np.asarray(x, dtype="float64")
    if np.isnan(a).any():
        raise DataError("block_length: input contains NaN")
    if len(a) < MIN_BLOCK_ROWS:
        raise DataError(f"block_length: {len(a)} rows, needs {MIN_BLOCK_ROWS}")
    table = optimal_block_length(a)
    return float(np.fmax(table["stationary"].max(), min_length))


def segments(episode: ArrayLike) -> tuple[list[Ints], list[Ints]]:
    """Split rows into maximal runs of episode (True) and calm (False) rows; return the
    position arrays of the episodes and of the calm spells, in time order."""
    e = np.asarray(episode, dtype=bool)
    if e.ndim != 1 or len(e) == 0:
        raise DataError("episode must be a non-empty one-dimensional mask")
    cuts = np.flatnonzero(np.diff(e.astype("int8"))) + 1
    runs = np.split(np.arange(len(e), dtype="int64"), cuts)
    eps = [r for r in runs if e[r[0]]]
    calm = [r for r in runs if not e[r[0]]]
    return eps, calm


def episode_indices(
    episodes: Sequence[Ints], calm: Sequence[Ints], rng: np.random.Generator
) -> Ints:
    """Return positions for one episode-bootstrap draw: as many whole episodes as there are,
    drawn with replacement from the episodes, and likewise for calm spells, interleaved
    calm/episode so each block keeps its own internal order. The draw's length varies."""
    if not episodes:
        raise DataError("episode bootstrap needs at least one episode")
    pick_e = [episodes[i] for i in rng.integers(0, len(episodes), size=len(episodes))]
    pick_c = [calm[i] for i in rng.integers(0, len(calm), size=len(calm))] if calm else []
    parts: list[Ints] = []
    for k in range(max(len(pick_e), len(pick_c))):
        if k < len(pick_c):
            parts.append(pick_c[k])
        if k < len(pick_e):
            parts.append(pick_e[k])
    return np.concatenate(parts)


Statistic = Callable[[Ints], float]


def bootstrap(
    statistic: Statistic, draw: Callable[[np.random.Generator], Ints], reps: int,
    rng: np.random.Generator,
) -> Floats:  # fmt: skip
    """Return `reps` bootstrap values of `statistic`, each computed on the positions one call
    of `draw` returns. A resample where the statistic is undefined (it raises `DataError`,
    e.g. no events drawn) is recorded as NaN; callers report how many there were."""
    if reps < 1:
        raise DataError("reps must be at least 1")
    out = np.full(reps, np.nan)
    for b in range(reps):
        idx = draw(rng)
        try:
            out[b] = statistic(idx)
        except DataError:
            continue
    return out


def stationary_bootstrap(
    statistic: Statistic, n: int, mean_block: float, reps: int, rng: np.random.Generator
) -> Floats:
    """Return `reps` stationary-bootstrap values of `statistic` on n aligned rows.

    For several markets on one calendar, pass rows of the shared calendar: every market then
    gets the same calendar blocks (the calendar-block bootstrap, §10c.3)."""
    return bootstrap(statistic, lambda g: stationary_indices(n, mean_block, g), reps, rng)


def episode_bootstrap(
    statistic: Statistic, episode: ArrayLike, reps: int, rng: np.random.Generator
) -> Floats:
    """Return `reps` episode-bootstrap values of `statistic`: whole episodes and whole calm
    spells resampled (episode = True on rows inside an episode window)."""
    eps, calm = segments(episode)
    return bootstrap(statistic, lambda g: episode_indices(eps, calm, g), reps, rng)


def interval(values: ArrayLike, level: float = 0.95) -> tuple[float, float]:
    """Return the percentile interval of bootstrap values at `level`, ignoring NaN draws."""
    v = np.asarray(values, dtype="float64")
    v = v[~np.isnan(v)]
    if len(v) == 0:
        raise DataError("no defined bootstrap values")
    if not 0.0 < level < 1.0:
        raise DataError("level must lie strictly between 0 and 1")
    lo, hi = np.percentile(v, [50.0 * (1.0 - level), 50.0 * (1.0 + level)])
    return float(lo), float(hi)


def pessimistic(values: ArrayLike) -> float:
    """Return the 10th percentile of bootstrap values: the value a skill part beats in 9 of
    10 resamples (the subscript-10 values of the Accuracy Score, §10c.7)."""
    lo, _ = interval(values, level=0.8)
    return lo


def wider(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """Return the wider of two intervals (block vs episode bootstrap, §10c.5)."""
    return a if a[1] - a[0] >= b[1] - b[0] else b


@dataclass(frozen=True)
class PessimisticParts:
    """The skill parts at their 10th percentile (the lower of the block and episode bootstraps'
    10th percentiles, §10c.7) and the block and episode 95% AUC intervals."""

    auc10: float
    bss10: float
    j10: float
    auc_block: tuple[float, float]
    auc_episode: tuple[float, float]


def pessimistic_parts(
    x: Floats,
    y: Floats,
    prob: Floats,
    base: Floats,
    flag: Floats,
    calm: NDArray[np.bool_],
    reps: int,
    min_block: float,
    rng: np.random.Generator,
) -> PessimisticParts:
    """Return AUC10, BSS10 and J10 of a feature x, its out-of-fold probabilities `prob` against
    the training base rates `base`, and its warning flag on the `calm` (early-warning) rows,
    from `reps` stationary-block draws (mean block by Politis-White on x, at least `min_block`
    rows) and `reps` episode draws, resampling all rows jointly. Draws where a statistic is
    undefined (one class) are skipped."""

    if not np.isin(y, (0.0, 1.0)).all():
        raise DataError("labels must be 0 or 1")
    # A draw only changes how often each row counts, so AUC and J (`metrics.auc`,
    # `metrics.warning_quality`) are counted from codes made once instead of sorting every draw.
    event = y == 1
    values, level = np.unique(x, return_inverse=True)
    level_event = 2 * level + event
    n_codes = 2 * len(values)
    # 0 = not an early-warning row, 1-4 = no event / event (+2) without / with a flag (+1),
    # 5 = no usable flag.
    usable = np.isin(flag, (0.0, 1.0))
    cell = np.where(calm, np.where(usable, 1 + 2 * event + (flag == 1), 5), 0)
    err_ref, err = (base - y) ** 2, (prob - y) ** 2

    def stat(idx: Ints) -> Floats:
        _, no_quiet, no_flagged, ev_quiet, ev_flagged, unusable = np.bincount(
            cell[idx], minlength=6
        ).tolist()
        n1, n0 = ev_quiet + ev_flagged, no_quiet + no_flagged
        if unusable or n1 == 0 or n0 == 0:
            raise DataError("needs flags, events and non-events on early-warning rows")
        j = ev_flagged / n1 - no_flagged / n0
        # Twice the Mann-Whitney U: each event beats the non-events below it, ties count half.
        count = np.bincount(level_event[idx], minlength=n_codes)
        others, events = count[::2], count[1::2]
        upto = np.cumsum(others)
        m0 = int(upto[-1])
        a = int(events @ (2 * upto - others)) / 2.0 / (float(len(idx) - m0) * m0)
        bss = 1.0 - np.mean(err[idx]) / np.mean(err_ref[idx])
        return np.array([a, bss, j])

    mean_block = block_length(x, min_block)
    n = len(y)
    draws: dict[str, NDArray[np.float64]] = {}
    eps, calm_spells = segments(event)
    for name in ("block", "episode"):
        vals = np.full((reps, 3), np.nan)
        for b in range(reps):
            idx = (
                stationary_indices(n, mean_block, rng)
                if name == "block"
                else episode_indices(eps, calm_spells, rng)
            )
            try:
                vals[b] = stat(idx)
            except DataError:
                continue
        draws[name] = vals
    p10 = [
        min(pessimistic(draws["block"][:, k]), pessimistic(draws["episode"][:, k]))
        for k in range(3)
    ]
    return PessimisticParts(
        p10[0], p10[1], p10[2], interval(draws["block"][:, 0]), interval(draws["episode"][:, 0])
    )
