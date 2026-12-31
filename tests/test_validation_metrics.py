"""Validation metrics against hand-computed fixtures and reference implementations."""

import math
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from second_derivative.errors import DataError
from second_derivative.validation import metrics as m

Y = [0, 0, 1, 1]
S = [0.1, 0.4, 0.35, 0.8]


def test_auc_hand_values_and_ties() -> None:
    # Pairs (event, non-event): 0.35 > 0.1, 0.35 < 0.4, 0.8 > both: 3 of 4.
    assert m.auc(Y, S) == pytest.approx(0.75)
    # Ties count one half: 2 vs 1 win, 2 vs 2 half, 3 vs both win: 3.5 of 4.
    assert m.auc(Y, [1, 2, 2, 3]) == pytest.approx(0.875)
    assert m.auc([0, 1], [5, 5]) == pytest.approx(0.5)
    assert m.auc([0, 1], [1, 2]) == 1.0
    assert m.auc([1, 0], [1, 2]) == 0.0


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(4, 60))
def test_auc_is_a_rank_statistic(seed: int, n: int) -> None:
    rng = np.random.default_rng(seed)
    y = np.r_[0, 1, rng.integers(0, 2, n - 2)]
    s = rng.integers(0, 6, n).astype(float)  # many ties
    a = m.auc(y, s)
    # Flipping the score's direction mirrors the AUC; a monotone transform leaves it unchanged.
    assert m.auc(y, -s) == pytest.approx(1.0 - a)
    assert m.auc(y, np.exp(s)) == pytest.approx(a)
    # Brute force over all pairs.
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    assert a == pytest.approx(brute)


def test_average_precision_hand_values() -> None:
    # Ranked: 0.8 (event), 0.4, 0.35 (event), 0.1. Recall steps of 0.5 at precision 1 and 2/3.
    assert m.average_precision(Y, S) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    # All tied: one threshold, precision = event share.
    assert m.average_precision([1, 0, 0, 1], [1, 1, 1, 1]) == pytest.approx(0.5)
    assert m.average_precision([0, 1], [0, 1]) == 1.0


def test_brier_skill_and_log_loss_hand_values() -> None:
    assert m.brier([1, 0], [0.8, 0.3]) == pytest.approx((0.04 + 0.09) / 2)
    # Against a constant 0.5 forecast (Brier 0.25).
    assert m.brier_skill([1, 0], [0.8, 0.3], 0.5) == pytest.approx(1 - 0.065 / 0.25)
    # The reference is the given (training) base rate, not the sample's own event share (0.5).
    assert m.brier_skill([1, 0], [0.8, 0.3], 0.2) == pytest.approx(1 - 0.065 / ((0.64 + 0.04) / 2))
    # The base rate itself has zero skill; a perfect forecast has skill 1.
    assert m.brier_skill([1, 0, 0, 0], [0.25] * 4, 0.25) == pytest.approx(0.0)
    assert m.brier_skill([1, 0, 0, 0], [1, 0, 0, 0], 0.25) == pytest.approx(1.0)
    assert m.log_loss([1, 0], [0.8, 0.3]) == pytest.approx(-(math.log(0.8) + math.log(0.7)) / 2)
    # A confident miss is large but finite.
    assert 30 < m.log_loss([1], [0.0]) < 40
    with pytest.raises(DataError, match="base_prob"):
        m.brier_skill([1, 0], [0.5, 0.5], 0.0)


def test_calibration_error_and_murphy_hand_values() -> None:
    y = [1, 0, 1, 1]
    p = [0.15, 0.15, 0.85, 0.95]
    # Bins 1, 8 and 9: 0.5 * |0.5 - 0.15| + 0.25 * 0.15 + 0.25 * 0.05.
    assert m.expected_calibration_error(y, p) == pytest.approx(0.225)
    d = m.murphy_decomposition(y, p)
    assert d.reliability == pytest.approx(0.5 * 0.35**2 + 0.25 * 0.15**2 + 0.25 * 0.05**2)
    assert d.resolution == pytest.approx(0.5 * 0.25**2 + 2 * 0.25 * 0.25**2)
    assert d.uncertainty == pytest.approx(0.75 * 0.25)
    assert d.within_bin == pytest.approx(0.0)
    assert m.brier(y, p) == pytest.approx(d.reliability - d.resolution + d.uncertainty)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n_bins=st.integers(1, 12))
def test_murphy_terms_always_sum_to_brier(seed: int, n_bins: int) -> None:
    rng = np.random.default_rng(seed)
    p = rng.random(50)
    y = (rng.random(50) < p).astype(float)
    d = m.murphy_decomposition(y, p, n_bins)
    total = d.reliability - d.resolution + d.uncertainty + d.within_bin
    assert total == pytest.approx(m.brier(y, p))


def test_calibration_fit_recovers_known_miscalibration() -> None:
    rng = np.random.default_rng(3)
    true_p = rng.uniform(0.05, 0.95, 100_000)
    y = (rng.random(len(true_p)) < true_p).astype(float)
    fit = m.calibration_fit(y, true_p)
    assert fit.slope == pytest.approx(1.0, abs=0.03)
    assert fit.intercept == pytest.approx(0.0, abs=0.03)
    # Over-confident: logits doubled, so the recalibration slope is 1/2.
    logit = np.log(true_p / (1 - true_p))
    over = 1 / (1 + np.exp(-2 * logit))
    assert m.calibration_fit(y, over).slope == pytest.approx(0.5, abs=0.02)
    # Too high by a constant on the logit scale: intercept recovers it.
    shifted = 1 / (1 + np.exp(-(logit + 0.7)))
    assert m.calibration_fit(y, shifted).intercept == pytest.approx(-0.7, abs=0.03)


def test_calibration_fit_holds_on_a_confident_wrong_forecast() -> None:
    rng = np.random.default_rng(0)
    y = np.tile(np.repeat([0.0, 1.0], [260, 52]), 4)
    # Near certain either way and unrelated to what happens: full Newton steps ran away here.
    z = 6.0 * np.sin(np.arange(len(y)) / 40.0) + rng.normal(0, 1, len(y))
    fit = m.calibration_fit(y, 1 / (1 + np.exp(-z)))
    assert abs(fit.slope) < 0.2
    # At the maximum of the likelihood both sums are zero.
    x = np.clip(z, -np.log(1e6 - 1), np.log(1e6 - 1))
    miss = y - 1 / (1 + np.exp(-(fit.intercept + fit.slope * x)))
    assert miss.sum() == pytest.approx(0.0, abs=1e-6)
    assert (miss * x).sum() == pytest.approx(0.0, abs=1e-5)


def test_calibration_fit_fails_loudly_on_separation() -> None:
    with pytest.raises(DataError):
        m.calibration_fit([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])


def test_warning_quality_hand_values() -> None:
    w = m.warning_quality([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
    assert w.hit_rate == 0.5
    assert w.false_alarm_rate == pytest.approx(1 / 3)
    assert w.j == pytest.approx(1 / 6)
    assert (w.precision, w.f1, w.time_in_alarm) == (0.5, 0.5, 0.4)
    never = m.warning_quality([1, 0], [0, 0])
    assert never.j == 0.0
    assert math.isnan(never.precision)
    assert math.isnan(never.f1)
    with pytest.raises(DataError, match="flags"):
        m.warning_quality([1, 0], [0.5, 0])


def test_spearman_ic_hand_value_and_scipy() -> None:
    # Rank differences (0, 1, -1, 0): 1 - 6 * 2 / (4 * 15) = 0.8.
    assert m.spearman_ic([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    rng = np.random.default_rng(5)
    x = rng.integers(0, 5, 80).astype(float)
    y = x + rng.integers(0, 4, 80)
    assert m.spearman_ic(x, y) == pytest.approx(stats.spearmanr(x, y).statistic)


def test_hac_slope_matches_hand_hc0_and_statsmodels() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    # OLS: slope 0.8, intercept 0.6; residuals (-0.4, 0.8, -1.0, 1.2, -0.6).
    r = np.array([-0.4, 0.8, -1.0, 1.2, -0.6])
    # Lag 0 = White's HC0: var(slope) = sum((x - xbar)^2 r^2) / (sum (x - xbar)^2)^2.
    xc = x - 3.0
    hc0 = math.sqrt(np.sum(xc**2 * r**2) / np.sum(xc**2) ** 2)
    out = m.hac_slope(x, y, 0)
    assert out.slope == pytest.approx(0.8)
    assert out.se == pytest.approx(hc0)
    assert out.t == pytest.approx(0.8 / hc0)

    import statsmodels.api as sm

    rng = np.random.default_rng(11)
    xs = np.cumsum(rng.normal(size=300))
    ys = 0.3 * xs + np.convolve(rng.normal(size=310), np.ones(11) / 11, "valid")
    ref = sm.OLS(ys, sm.add_constant(xs)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 11, "use_correction": False}
    )
    got = m.hac_slope(xs, ys, 11)
    assert got.slope == pytest.approx(ref.params[1])
    assert got.se == pytest.approx(ref.bse[1], rel=1e-9)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: m.auc([0, 1, 1], [0.1, np.nan, 0.3]), "NaN"),
        (lambda: m.auc([1, 1], [0.1, 0.2]), "both events"),
        (lambda: m.auc([0, 2], [0.1, 0.2]), "0 or 1"),
        (lambda: m.auc([0, 1], [0.1]), "length"),
        (lambda: m.auc([], []), "empty"),
        (lambda: m.brier([0, 1], [0.1, 1.2]), r"\[0, 1\]"),
        (lambda: m.spearman_ic([1, 1], [1, 2]), "vary"),
        (lambda: m.hac_slope([1, 1, 1], [1, 2, 3], 0), "vary"),
        (lambda: m.hac_slope([1, 2, 3], [1, 2, 3], -1), "lag"),
        (lambda: m.expected_calibration_error([0, 1], [0.1, 0.2], 0), "n_bins"),
    ],
)
def test_bad_input_fails_loudly(call: Callable[[], object], match: str) -> None:
    with pytest.raises(DataError, match=match):
        call()
