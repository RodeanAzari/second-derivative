"""Surrogate indicators for the primary significance test (M3, spec/10 §10c.5).

IAAFT (Schreiber & Schmitz 1996): a surrogate has exactly the indicator's values (the same
distribution) and nearly its power spectrum (the same persistence), but any link to the labels
is broken. Several markets on one calendar use the multivariate version (Schreiber & Schmitz
2000, after Prichard & Theiler 1994), which also keeps their cross-correlation. P-values below
what the draws can resolve come from a generalised Pareto tail fit (Knijnenburg et al. 2009).

Randomness comes only from the `numpy.random.Generator` passed in (CLAUDE.md §15.2).
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from second_derivative.errors import DataError
from second_derivative.validation.montecarlo import McTest, mc_test

Floats = NDArray[np.float64]


def _columns(x: ArrayLike) -> Floats:
    a = np.asarray(x, dtype="float64")
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] < 4:
        raise DataError("surrogates need a series (or columns) of at least 4 rows")
    if np.isnan(a).any():
        raise DataError("surrogate input contains NaN")
    return a


def _rank_remap(cur: Floats, sorted_x: Floats) -> Floats:
    """Give each column of each draw the original values, in the order of `cur`'s values."""
    order = np.argsort(np.argsort(cur, axis=1, kind="stable"), axis=1, kind="stable")
    # order[b, t, m] = rank of cur[b, t, m] within column m of draw b.
    return np.take_along_axis(np.broadcast_to(sorted_x, cur.shape), order, axis=1)


def iaaft(
    x: ArrayLike,
    reps: int,
    rng: np.random.Generator,
    max_iter: int = 200,
    differences: bool = False,
) -> Floats:
    """Return `reps` IAAFT surrogates of x: shape (reps, n) for one series, (reps, n, m) for m
    columns on one calendar (the multivariate version, cross-correlation kept).

    Each surrogate starts as a random shuffle, then alternates (1) setting the Fourier amplitudes
    to the original's, keeping the phases (for several columns: the original phases turned by
    the one common angle per frequency closest to the current phases), and
    (2) giving back the original values in the new rank order. It stops when the rank order no
    longer changes, or after `max_iter` rounds, and ends on step (2): the values are exact, the
    spectrum close. `differences=True` (for trending series) builds surrogates of the first
    differences and adds them back up from the first value. Memory grows with reps x n x m:
    callers draw large B in batches."""
    if reps < 1 or max_iter < 1:
        raise DataError("iaaft needs reps >= 1 and max_iter >= 1")
    raw = np.asarray(x, dtype="float64")
    one = raw.ndim == 1
    a = _columns(raw)
    if differences:
        first, a = a[0], np.diff(a, axis=0)
        if a.shape[0] < 4:
            raise DataError("too few rows to take differences")
    n, m = a.shape
    sorted_x = np.sort(a, axis=0)
    spec = np.fft.rfft(a, axis=0)
    amp = np.abs(spec)
    phase0 = np.angle(spec)
    # Start: shuffle rows, one shuffle per column, so columns start unrelated in time.
    cur = np.stack(
        [np.stack([rng.permutation(a[:, j]) for j in range(m)], axis=1) for _ in range(reps)]
    )
    order = np.argsort(cur, axis=1)
    for _ in range(max_iter):
        f = np.fft.rfft(cur, axis=1)
        # New phases = original phases turned by one common angle per frequency, the angle
        # closest to the current phases, each column weighted by its current amplitude
        # (Schreiber & Schmitz 2000): alpha = arg(sum |F| exp(i(phi - phi0))). Relative phases
        # between columns (their cross-spectrum) stay the original's; with one column this
        # keeps the current phases unchanged. Unweighted, a constant column (no amplitude
        # outside frequency 0, phi = phi0 = 0) voted for alpha = 0 at every frequency and
        # pulled the surrogates back to the original.
        alpha = np.angle(np.sum(f * np.exp(-1j * phase0[None]), axis=2))
        ph = phase0[None] + alpha[:, :, None]
        cur = np.fft.irfft(amp[None] * np.exp(1j * ph), n=n, axis=1)
        cur = _rank_remap(cur, sorted_x)
        new_order = np.argsort(cur, axis=1)
        if np.array_equal(new_order, order):
            break
        order = new_order
    if differences:
        cur = first + np.concatenate([np.zeros((reps, 1, m)), np.cumsum(cur, axis=1)], axis=1)
    return np.asarray(cur[:, :, 0] if one else cur, dtype="float64")


def tail_p(
    observed: float, null: ArrayLike, max_exceed: int = 250, fit_level: float = 0.05
) -> float:
    """Return the p-value of `observed` against `null` from a generalised Pareto fit to the null's
    upper tail (Knijnenburg et al. 2009) when fewer than 10 null draws reach it; otherwise the
    ordinary Monte Carlo p-value.

    Fit: the top N draws (N = max_exceed, falling by 10 until a Cramér-von Mises test of the
    fit has p >= fit_level) are excesses over the midpoint between the N-th and N+1-th largest
    draw; p = N / B * (1 - G(observed - threshold)). If no N fits, the ordinary p-value is
    returned (conservative). A fitted shape below 0 (a bounded tail) is replaced by the
    exponential tail, so p never drops to 0. The fit test uses estimated parameters, so it is
    lenient."""
    plain = mc_test(observed, null)
    v = np.sort(plain.null)[::-1]
    reps = len(v)
    if np.sum(v >= observed - 1e-12) >= 10:
        return plain.p
    for k in range(min(max_exceed, reps - 1), 9, -10):
        threshold = 0.5 * (v[k - 1] + v[k])
        excess = v[:k] - threshold
        shape, _, scale = stats.genpareto.fit(excess, floc=0.0)
        if shape < 0:
            # A negative shape gives the tail an end point, beyond which p = 0. Fall back to the
            # exponential tail (shape 0), which overstates p for light tails: conservative.
            shape, scale = 0.0, float(excess.mean())
        fit = stats.cramervonmises(excess, "genpareto", args=(shape, 0.0, scale))
        if fit.pvalue >= fit_level:
            tail = float(stats.genpareto.sf(observed - threshold, shape, 0.0, scale))
            return max(k / reps * tail, np.finfo(float).tiny)
    return plain.p


def surrogate_test(observed: float, null: ArrayLike) -> McTest:
    """Return the surrogate test (M3): the Monte Carlo p-value, or the tail-fit value when
    fewer than 10 draws reach `observed`. `se` is the M8 error of the plain Monte Carlo p."""
    plain = mc_test(observed, null)
    return McTest(plain.observed, plain.null, tail_p(observed, plain.null), plain.se)
