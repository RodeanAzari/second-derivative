"""Statistical tests on many results at once (spec/10 §10b.4, §10b.8): false discovery rate
control. Forecast-comparison tests (Clark-West, Diebold-Mariano) join this module in step 9."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
