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
    """Give each row of `cur` (draws x columns, time) the original values of its column
    (`sorted_x`, the same rows sorted), in the order of `cur`'s values."""
    order = np.argsort(cur, axis=1)
    flat = order + np.arange(0, cur.size, cur.shape[1])[:, None]
    ranked = cur.ravel()[flat]
    # The default sort is several times faster but may order ties by machine: give the rare row
    # with a tie to the stable one.
    tied = np.flatnonzero((ranked[:, 1:] == ranked[:, :-1]).any(axis=1))
    if len(tied):
        flat[tied] = np.argsort(cur[tied], axis=1, kind="stable") + tied[:, None] * cur.shape[1]
    out = np.empty(cur.size)
    out[flat] = sorted_x
    return out.reshape(cur.shape)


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
    # Start: shuffle rows, one shuffle per column, so columns start unrelated in time.
    cur = np.stack([rng.permutation(a[:, j]) for _ in range(reps) for j in range(m)])
    spec = np.fft.rfft(a.T, axis=1)
    phase0 = np.exp(1j * np.angle(spec))
    target = np.abs(spec) * phase0
    sorted_x = np.sort(a.T, axis=1)
    done = np.empty((reps, m, n))
    live = np.arange(reps)  # draws whose rank order still changes
    for _ in range(max_iter):
        f = np.fft.rfft(cur, axis=1).reshape(len(live), m, -1)
        # New phases = original phases turned by one common angle per frequency, the angle
        # closest to the current phases, each column weighted by its current amplitude
        # (Schreiber & Schmitz 2000): alpha = arg(sum |F| exp(i(phi - phi0))). Relative phases
        # between columns (their cross-spectrum) stay the original's; with one column this
        # keeps the current phases unchanged. Unweighted, a constant column (no amplitude
        # outside frequency 0, phi = phi0 = 0) voted for alpha = 0 at every frequency and
        # pulled the surrogates back to the original. The turn exp(i alpha) is the sum over its
        # own size (1 where the sum is 0), which needs no angles.
        turn = np.einsum("rmk,mk->rk", f, phase0.conj())
        size = np.abs(turn)
        turn = np.divide(turn, size, out=np.ones_like(turn), where=size > 0)
        new = np.fft.irfft((target * turn[:, None]).reshape(len(cur), -1), n=n, axis=1)
        new = _rank_remap(new, np.tile(sorted_x, (len(live), 1)))
        # Every column always holds the same values, so equal arrays mean an unchanged rank
        # order: further rounds would change nothing.
        moved = (new != cur).reshape(len(live), -1).any(axis=1)
        new = new.reshape(len(live), m, n)
        if not moved.all():
            done[live[~moved]] = new[~moved]
            live, new = live[moved], new[moved]
        cur = new.reshape(-1, n)
        if len(live) == 0:
            break
    done[live] = cur.reshape(-1, m, n)
    cur = done.transpose(0, 2, 1)
    if differences:
        cur = first + np.concatenate([np.zeros((reps, 1, m)), np.cumsum(cur, axis=1)], axis=1)
    return np.ascontiguousarray(cur[:, :, 0] if one else cur, dtype="float64")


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
