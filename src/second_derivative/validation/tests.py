"""Statistical tests (spec/10 §10b.3, §10b.4, §10b.8): false discovery rate control and
forecast comparison (Diebold-Mariano with the Harvey-Leybourne-Newbold correction). The
Clark-West test for nested continuous forecasts joins with the continuous scorecards."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from second_derivative.errors import DataError

Floats = NDArray[np.float64]


def benjamini_hochberg(p: ArrayLike, dependent: bool = False) -> Floats:
    """Return Benjamini-Hochberg adjusted p-values (q-values), in the input order; with
    `dependent=True`, Benjamini-Yekutieli (BH times the harmonic sum 1 + 1/2 + ... + 1/m),
    valid under any dependence. A test is a discovery at level q when its value is <= q."""
    pp = np.asarray(p, dtype="float64")
    if pp.ndim != 1 or len(pp) == 0:
        raise DataError("p-values must be a non-empty one-dimensional array")
    if np.isnan(pp).any() or (pp < 0).any() or (pp > 1).any():
        raise DataError("p-values must lie in [0, 1] with no NaN")
    m = len(pp)
    order = np.argsort(pp, kind="mergesort")
    scaled = pp[order] * m / np.arange(1, m + 1)
    if dependent:
        scaled *= np.sum(1.0 / np.arange(1, m + 1))
    # Step-up: each q is the smallest scaled value at or after its rank.
    q_sorted = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    out = np.empty(m)
    out[order] = q_sorted
    return out


def holm(p: ArrayLike) -> Floats:
    """Return Holm's (1979) step-down adjusted p-values, in the input order: the i-th smallest
    p times (m - i + 1), made non-decreasing, capped at 1. A test rejects at level a when its
    value is <= a; the family-wise error rate is at most a under any dependence."""
    pp = np.asarray(p, dtype="float64")
    if pp.ndim != 1 or len(pp) == 0:
        raise DataError("p-values must be a non-empty one-dimensional array")
    if np.isnan(pp).any() or (pp < 0).any() or (pp > 1).any():
        raise DataError("p-values must lie in [0, 1] with no NaN")
    m = len(pp)
    order = np.argsort(pp, kind="mergesort")
    scaled = np.minimum(np.maximum.accumulate(pp[order] * (m - np.arange(m))), 1.0)
    out = np.empty(m)
    out[order] = scaled
    return out


@dataclass(frozen=True)
class DieboldMariano:
    """Comparison of two forecasts' losses on the same rows."""

    mean_diff: float  # mean of loss_a - loss_b (negative: a is better)
    stat: float  # HLN-corrected statistic, Student t with n - 1 degrees of freedom
    p_a_better: float  # one-sided p-value for "a has lower expected loss than b"


def diebold_mariano(loss_a: ArrayLike, loss_b: ArrayLike, horizon: int) -> DieboldMariano:
    """Return the Diebold-Mariano (1995) test of equal expected loss, with the Harvey,
    Leybourne & Newbold (1997) small-sample factor sqrt((n + 1 - 2h + h(h - 1)/n) / n) and a
    Student t reference with n - 1 degrees of freedom. `horizon` h is the forecast horizon in
    rows (52 for a 12-month label on the weekly grid): overlapping windows make the loss
    differences autocorrelated up to lag h - 1. The long-run variance uses Bartlett
    (Newey-West) weights up to lag h - 1, which keeps it positive; the original truncated
    rectangular kernel can go negative at long horizons."""
    a = np.asarray(loss_a, dtype="float64")
    b = np.asarray(loss_b, dtype="float64")
    if a.shape != b.shape or a.ndim != 1:
        raise DataError("losses must be one-dimensional arrays of equal length")
    if np.isnan(a).any() or np.isnan(b).any():
        raise DataError("losses contain NaN")
    if horizon < 1:
        raise DataError("horizon must be at least 1")
    d = a - b
    n = len(d)
    if n < 2 * horizon + 1:
        raise DataError("too few rows for the horizon")
    mean = float(d.mean())
    e = d - mean
    var = float(e @ e) / n
    for k in range(1, horizon):
        var += 2.0 * (1.0 - k / horizon) * float(e[k:] @ e[:-k]) / n
    if var <= 0.0:
        raise DataError("the loss difference does not vary")
    dm = mean / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = float(dm * hln)
    return DieboldMariano(mean, stat, float(stats.t.cdf(stat, n - 1)))
