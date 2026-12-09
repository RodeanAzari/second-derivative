"""Coverage tests of quantile forecasts (spec/09c "Validation", phase-3c-i gate): Kupiec's
proportion-of-failures test, Christoffersen's first-order independence and conditional
coverage tests, and Wilson's interval for a hit rate. A "hit" is an outcome beyond the
forecast quantile; for a correct 90th-percentile forecast hits come at rate 0.10, independently.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from scipy.special import xlogy

from second_derivative.errors import DataError


@dataclass(frozen=True)
class Coverage:
    """Coverage tests of one hit series (likelihood ratios are chi-square)."""

    n: int
    hits: int
    lr_pof: float  # Kupiec, 1 degree of freedom
    p_pof: float
    lr_ind: float  # Christoffersen independence, 1 degree of freedom
    p_ind: float
    p_cc: float  # conditional coverage: lr_pof + lr_ind, 2 degrees of freedom

    @property
    def rate(self) -> float:
        """Return the share of hits."""
        return self.hits / self.n


def _hits(h: ArrayLike) -> np.ndarray:
    x = np.asarray(h)
    if x.ndim != 1 or len(x) < 2:
        raise DataError("hits must be a one-dimensional series of at least 2")
    if not np.isin(x, (0, 1)).all():
        raise DataError("hits must be 0 or 1")
    return x.astype("int64")


def kupiec_lr(hits: ArrayLike, rate: float) -> float:
    """Return Kupiec's (1995) likelihood ratio of the hit count against the expected `rate`:
    -2 [ln L(rate) - ln L(observed share)] under a binomial; 0 * ln 0 counts as 0."""
    if not 0.0 < rate < 1.0:
        raise DataError("rate must be in (0, 1)")
    x = _hits(hits)
    n, k = len(x), int(x.sum())
    share = k / n
    null = xlogy(n - k, 1.0 - rate) + xlogy(k, rate)
    alt = xlogy(n - k, 1.0 - share) + xlogy(k, share)
    return float(-2.0 * (null - alt))


def christoffersen_lr(hits: ArrayLike) -> float:
    """Return Christoffersen's (1998) likelihood ratio of first-order independence: a Markov
    chain whose hit chance depends on the previous hit, against one where it does not."""
    x = _hits(hits)
    prev, cur = x[:-1], x[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    null = xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi)
    alt = xlogy(n00, 1.0 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1.0 - pi11) + xlogy(n11, pi11)
    return float(max(0.0, -2.0 * (null - alt)))


def coverage(hits: ArrayLike, rate: float) -> Coverage:
    """Return Kupiec's, Christoffersen's and the conditional coverage tests of `hits` (in
    time order) against the expected hit `rate`."""
    x = _hits(hits)
    pof, ind = kupiec_lr(x, rate), christoffersen_lr(x)
    return Coverage(
        n=len(x),
        hits=int(x.sum()),
        lr_pof=pof,
        p_pof=float(stats.chi2.sf(pof, 1)),
        lr_ind=ind,
        p_ind=float(stats.chi2.sf(ind, 1)),
        p_cc=float(stats.chi2.sf(pof + ind, 2)),
    )


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return Wilson's (1927) score interval for a share of k in n (95% by default)."""
    if n < 1 or not 0 <= k <= n:
        raise DataError("need 0 <= k <= n and n >= 1")
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))
