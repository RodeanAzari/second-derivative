"""Volatility losses and tests (spec/20.5; 3d step 4) against hand values and statsmodels."""

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from second_derivative.errors import DataError
from second_derivative.volatility import evaluate as ev


def test_losses_by_hand() -> None:
    r, h = np.array([0.04, 0.04]), np.array([0.05, 0.04])
    # 0.8 - ln 0.8 - 1 = 0.0231436; exact forecast 0.
    assert ev.qlike(r, h) == pytest.approx([0.8 - math.log(0.8) - 1.0, 0.0])
    assert ev.squared_error(r, h) == pytest.approx([1e-4, 0.0])
    # sqrt(0.04) = 20 points, sqrt(0.0225) = 15 points.
    assert ev.abs_error_vol_points(np.array([0.04]), np.array([0.0225])) == pytest.approx([5.0])
    assert ev.qlike_skill(np.array([1.0, 2.0]), np.array([2.0, 2.0])) == pytest.approx(0.25)


def test_qlike_penalises_under_forecasts_more() -> None:
    """Patton (2011): QLIKE is asymmetric, a forecast half the truth costs more than double."""
    r = np.array([0.04])
    assert ev.qlike(r, r / 2)[0] > ev.qlike(r, r * 2)[0]


@pytest.mark.parametrize(
    ("r", "h"),
    [([0.04], [0.0]), ([0.04, 0.01], [0.04]), ([np.nan], [0.04]), ([-0.01], [0.04])],
)
def test_losses_refuse_bad_input(r: list[float], h: list[float]) -> None:
    with pytest.raises(DataError):
        ev.qlike(np.array(r), np.array(h))


@pytest.mark.parametrize("lag", [0, 5])
def test_hac_ols_matches_statsmodels(lag: int) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(400, 2))
    noise = np.convolve(rng.normal(size=405), np.ones(6) / 6, mode="valid")  # autocorrelated
    y = 0.3 + x @ np.array([1.5, -0.7]) + noise
    ours = ev.hac_ols(x, y, lag)
    ref = sm.OLS(y, sm.add_constant(x)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False}
    )
    assert ours.beta == pytest.approx(ref.params, rel=1e-10)
    assert ours.cov == pytest.approx(ref.cov_params(), rel=1e-8)


def test_mincer_zarnowitz() -> None:
    rng = np.random.default_rng(8)
    log_forecast = rng.normal(-3.5, 0.5, 600)
    unbiased = ev.mincer_zarnowitz(log_forecast + rng.normal(0, 0.3, 600), log_forecast, 0)
    assert unbiased.slope == pytest.approx(1.0, abs=0.08)
    assert unbiased.p_value > 0.01
    damped = ev.mincer_zarnowitz(
        0.5 * log_forecast - 1.75 + rng.normal(0, 0.3, 600), log_forecast, 0
    )
    assert damped.slope == pytest.approx(0.5, abs=0.08)
    assert damped.p_value < 1e-6


def test_encompassing() -> None:
    rng = np.random.default_rng(9)
    implied = rng.normal(-3.5, 0.5, 800)
    model = rng.normal(-3.5, 0.5, 800)
    both = ev.encompassing(0.5 * implied + 0.5 * model + rng.normal(0, 0.2, 800), implied, model, 0)
    assert both.model_coefficient == pytest.approx(0.5, abs=0.05)
    assert both.p_model_adds < 1e-6
    useless = ev.encompassing(implied + rng.normal(0, 0.2, 800), implied, model, 0)
    assert useless.p_model_adds > 0.01


def test_model_confidence_set_drops_a_clearly_worse_model() -> None:
    rng = np.random.default_rng(10)
    base = rng.gamma(2.0, 0.05, 1000)
    losses = pd.DataFrame(
        {
            "good": base + rng.normal(0, 0.01, 1000),
            "same": base + rng.normal(0, 0.01, 1000),
            "bad": base + 0.05 + rng.normal(0, 0.01, 1000),
        }
    )
    p = ev.model_confidence_set(losses, size=0.10, block_size=5, reps=500, seed=1)
    assert set(p) == {"good", "same", "bad"}
    assert p["bad"] <= 0.10
    assert max(p["good"], p["same"]) == pytest.approx(1.0)
    with pytest.raises(DataError):
        ev.model_confidence_set(losses[["good"]], size=0.1, block_size=5, reps=10, seed=1)


def test_non_overlapping_by_hand() -> None:
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-05", "2024-01-11", "2024-01-12", "2024-01-22"])
    # Keep the 2nd, then the first at least 9 days later (the 11th is 9 days on), then the 22nd.
    assert list(ev.non_overlapping(dates, 9)) == list(
        pd.DatetimeIndex(["2024-01-02", "2024-01-11", "2024-01-22"])
    )
