"""Coverage tests and Holm's adjustment (phase-3c-i gate).

Expected values are worked by hand from the published formulas: Kupiec (1995) LR_pof =
-2 ln[(1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x)]; Christoffersen (1998) LR_ind from the 2x2
transition counts; Wilson (1927) score interval; Holm (1979) step-down.
"""

import numpy as np
import pytest
from scipy import stats

from second_derivative.errors import DataError
from second_derivative.validation.coverage import (
    christoffersen_lr,
    coverage,
    kupiec_lr,
    wilson_interval,
)
from second_derivative.validation.tests import holm


def test_kupiec_by_hand() -> None:
    # n = 10, x = 3, p = 0.1:
    # -2[7 ln 0.9 + 3 ln 0.1 - 7 ln 0.7 - 3 ln 0.3] = 3.0732722
    hits = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    assert kupiec_lr(hits, 0.10) == pytest.approx(3.0732722, abs=1e-6)
    # Exactly the expected rate: no evidence against it.
    assert kupiec_lr([1] + [0] * 9, 0.10) == pytest.approx(0.0, abs=1e-12)
    # No hits at all: -2 n ln(1 - p), the 0 ln 0 terms counting as 0.
    assert kupiec_lr([0] * 20, 0.10) == pytest.approx(-2 * 20 * np.log(0.9))
    assert kupiec_lr([1] * 4, 0.10) == pytest.approx(-2 * 4 * np.log(0.1))


def test_christoffersen_by_hand() -> None:
    # Transitions of 0,1,1,0,0,0,1,0: n00 = 2, n01 = 2, n10 = 2, n11 = 1;
    # pi01 = 1/2, pi11 = 1/3, pi = 3/7; LR = 0.1964512.
    assert christoffersen_lr([0, 1, 1, 0, 0, 0, 1, 0]) == pytest.approx(0.1964512, abs=1e-6)
    # Hits that always come in pairs are clustered: rejected at 5%.
    clustered = [0] * 8 + [1, 1] + [0] * 8 + [1, 1] + [0] * 8 + [1, 1] + [0] * 8
    assert christoffersen_lr(clustered) > stats.chi2.ppf(0.95, 1)
    # No hit, or no hit before the last day: nothing to test, LR 0.
    assert christoffersen_lr([0] * 10) == 0.0
    assert christoffersen_lr([0] * 9 + [1]) == pytest.approx(0.0, abs=1e-12)


def test_coverage_combines_the_two_into_chi_square_p_values() -> None:
    hits = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    c = coverage(hits, 0.10)
    assert (c.n, c.hits, c.rate) == (10, 3, 0.3)
    assert c.p_pof == pytest.approx(stats.chi2.sf(3.0732722, 1), abs=1e-6)
    assert c.p_ind == pytest.approx(stats.chi2.sf(c.lr_ind, 1))
    assert c.p_cc == pytest.approx(stats.chi2.sf(c.lr_pof + c.lr_ind, 2))
    for bad in ([1], [0, 2], [[0, 1]]):
        with pytest.raises(DataError):
            coverage(bad, 0.10)
    with pytest.raises(DataError, match="rate"):
        kupiec_lr([0, 1], 1.0)


def test_kupiec_has_its_nominal_size_under_the_null() -> None:
    rng = np.random.default_rng(4)
    p = [coverage(rng.random(300) < 0.10, 0.10).p_pof for _ in range(2_000)]
    assert np.mean(np.array(p) < 0.05) == pytest.approx(0.05, abs=0.015)


def test_wilson_by_hand() -> None:
    lo, hi = wilson_interval(3, 10)
    assert lo == pytest.approx(0.10779, abs=1e-4)
    assert hi == pytest.approx(0.60323, abs=1e-4)
    lo0, hi0 = wilson_interval(0, 25)
    assert lo0 == pytest.approx(0.0, abs=1e-12)
    assert 0.10 < hi0 < 0.15
    with pytest.raises(DataError):
        wilson_interval(5, 4)


def test_holm_by_hand() -> None:
    # Sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1 = 0.02, 0.03, 0.06, 0.04 -> running
    # maximum 0.02, 0.03, 0.06, 0.06, returned in input order.
    got = holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(got, [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])
    assert np.allclose(holm([0.2]), [0.2])
    with pytest.raises(DataError):
        holm([0.1, np.nan])
    with pytest.raises(DataError):
        holm([])
