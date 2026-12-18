"""The model ladder (spec/20.3; 3d step 3): features, fits, sign bounds and forecasts.

Expected values are computed by hand from the formulas, or are the known parameters of
simulated data, never read back from the code under test.
"""

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from second_derivative.conventions.calendar import trading_days
from second_derivative.errors import ConfigError, DataError, ValidationError
from second_derivative.volatility import config as vconfig
from second_derivative.volatility import models as vm
from second_derivative.volatility import realised as rv

YEAR = 252


def _sessions(n: int, start: date = date(2000, 1, 3)) -> pd.DatetimeIndex:
    days = trading_days(start, start + timedelta(days=2 * n + 30))[:n]
    assert len(days) == n
    return pd.DatetimeIndex(days)


# --- Config: the pre-registered ladder --------------------------------------------------


def test_ladder_matches_spec() -> None:
    """Parameter counts and signs of spec/20.3, fixed before fitting."""
    config = vconfig.load_volatility_config()
    counts = {r.id: r.n_parameters for r in config.rungs}
    assert counts == {
        "vol_implied": 2,
        "vol_har": 6,
        "vol_har_iv": 7,
        "vol_har_iv_mood": 8,
        "vol_har_iv_x": 11,
    }
    for rung in config.rungs:
        for name, sign in rung.features.items():
            expected = "nonpositive" if name.startswith("lev_") else "nonnegative"
            assert sign == expected, (rung.id, name)
    # Each rung above vol_har keeps every term of vol_har (they nest).
    har = set(config.rung("vol_har").features)
    for rung_id in ("vol_har_iv", "vol_har_iv_mood", "vol_har_iv_x"):
        assert har < set(config.rung(rung_id).features)
    assert config.ewma_lambda == 0.94


def _write(tmp_path: Path, change: dict[str, object]) -> Path:
    raw = yaml.safe_load(vconfig.DEFAULT_PATH.read_text()) | change
    path = tmp_path / "volatility.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {
                "rungs": [
                    {"id": "big", "features": dict.fromkeys(vconfig.FEATURES[:8], "nonnegative")}
                ]
            },
            "9 fitted parameters, limit 8",
        ),
        ({"rungs": [{"id": "a", "features": {"vix_level": "nonnegative"}}]}, "unknown features"),
        ({"rungs": [{"id": "a", "features": {"fear": "positive"}}]}, "fear"),
        (
            {"rungs": [{"id": "a", "features": {"fear": "nonnegative"}}] * 2},
            "rung ids must be unique",
        ),
        ({"ewma_lambda": 1.0}, "ewma_lambda"),
    ],
)
def test_bad_ladder_refused(tmp_path: Path, change: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        vconfig.load_volatility_config(_write(tmp_path, change))
    with pytest.raises(ConfigError, match="no rung"):
        vconfig.load_volatility_config().rung("vol_nothing")


# --- Features and the unfitted rungs ------------------------------------------------------


def test_har_features_by_hand() -> None:
    values = [0.01 * ((i % 5) - 2) for i in range(26)]  # -0.02, -0.01, 0, 0.01, 0.02, ...
    returns = pd.Series(values, index=_sessions(26))
    out = vm.har_features(returns, floor_share=0.01, trading_days_per_year=YEAR)
    assert out.index[0] == returns.index[21]  # the 22nd return
    last = out.iloc[-1]  # returns 4..25: last 5 are i = 21..25 -> -0.01, 0, 0.01, 0.02, -0.02
    mean_22 = np.mean(np.square(values[4:26]))
    assert last["har_22d"] == pytest.approx(math.log(YEAR * mean_22))
    assert last["har_5d"] == pytest.approx(math.log(YEAR * (1 + 0 + 1 + 4 + 4) * 1e-4 / 5))
    assert last["har_1d"] == pytest.approx(math.log(YEAR * 4e-4))
    assert last["lev_5d"] == pytest.approx(0.0)  # sum of the last five is 0.0
    assert last["lev_22d"] == pytest.approx(min(sum(values[4:26]), 0.0))
    # A day with a 0.0% return: the 1-day mean is floored at 1% of the 22-day mean.
    zero_day = out.loc[returns.index[22]]  # i = 22 -> 0.0
    mean_22_then = np.mean(np.square(values[1:23]))
    assert zero_day["har_1d"] == pytest.approx(math.log(YEAR * 0.01 * mean_22_then))
    # Leverage terms on a steady fall: the sums themselves.
    neg = pd.Series([-0.01] * 30, index=_sessions(30))
    neg_out = vm.har_features(neg, floor_share=0.01, trading_days_per_year=YEAR).iloc[-1]
    assert neg_out["lev_5d"] == pytest.approx(-0.05)
    assert neg_out["lev_22d"] == pytest.approx(-0.22)


def test_har_features_refuse_flat_stretch() -> None:
    flat = pd.Series([0.0] * 30, index=_sessions(30))
    with pytest.raises(DataError, match="without a move"):
        vm.har_features(flat, floor_share=0.01, trading_days_per_year=YEAR)


def test_ewma_by_hand() -> None:
    returns = pd.Series([0.01, 0.03, -0.02, 0.0], index=_sessions(4))
    out = vm.ewma_variance(returns, lam=0.94, seed_sessions=2)
    # Seed (1e-4 + 9e-4) / 2 = 5e-4 dated at the 2nd return; then 0.94 x 5e-4 + 0.06 x 4e-4
    # = 4.94e-4; then 0.94 x 4.94e-4 + 0 = 4.6436e-4.
    assert list(out.index) == list(returns.index[1:])
    assert out.to_numpy() == pytest.approx([5e-4, 4.94e-4, 4.6436e-4], rel=1e-12)
    with pytest.raises(DataError):
        vm.ewma_variance(returns, lam=0.94, seed_sessions=5)


# --- Regression rungs ---------------------------------------------------------------------


def _rung(features: dict[str, vconfig.Sign]) -> vconfig.Rung:
    return vconfig.Rung(id="test", features=features)


def _simulated(
    n: int, coefficients: dict[str, float], noise_sd: float, seed: int
) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    index = _sessions(n, date(1950, 1, 3))
    common = rng.normal(0, 1, n)  # correlated features, like the HAR terms
    frame = pd.DataFrame(
        {name: 0.7 * common + rng.normal(0, 1, n) for name in coefficients}, index=index
    )
    target = -3.5 + frame.to_numpy() @ np.array(list(coefficients.values()))
    target = target + rng.normal(0, noise_sd, n)
    return frame, pd.Series(target, index=index)


def test_fit_recovers_known_coefficients() -> None:
    truth = {"har_1d": 0.1, "har_5d": 0.3, "har_22d": 0.45, "lev_5d": -2.0, "lev_22d": -0.5}
    features, target = _simulated(5000, truth, noise_sd=0.3, seed=1)
    fitted = vm.fit_rung(
        _rung({k: ("nonpositive" if k.startswith("lev") else "nonnegative") for k in truth}),
        features,
        target,
    )
    assert fitted.intercept == pytest.approx(-3.5, abs=0.02)
    for name, value in truth.items():
        assert fitted.coefficients[name] == pytest.approx(value, abs=0.02), name
    assert fitted.residual_variance == pytest.approx(0.09, rel=0.06)
    assert fitted.n_obs == 5000


def test_sign_bound_holds_when_data_push_the_other_way() -> None:
    truth = {"har_22d": 0.6, "fear": -0.5, "lev_5d": 0.4}
    features, target = _simulated(3000, truth, noise_sd=0.2, seed=2)
    signs: dict[str, vconfig.Sign] = {
        "har_22d": "nonnegative",
        "fear": "nonnegative",
        "lev_5d": "nonpositive",
    }
    fitted = vm.fit_rung(_rung(signs), features, target)
    assert fitted.coefficients["fear"] == 0.0
    assert fitted.coefficients["lev_5d"] == 0.0
    assert fitted.coefficients["har_22d"] > 0.0
    # Unbounded least squares would have given the wrong signs: the bound did the work.
    x = np.column_stack([np.ones(len(target)), features.to_numpy()])
    free = np.linalg.lstsq(x, target.to_numpy(), rcond=None)[0]
    assert free[2] < -0.3
    assert free[3] > 0.2


def test_fit_drops_unknown_rows_and_refuses_thin_samples() -> None:
    features, target = _simulated(200, {"fear": 0.5}, noise_sd=0.1, seed=3)
    features.iloc[:50, 0] = np.nan
    target.iloc[-30:] = np.nan
    fitted = vm.fit_rung(_rung({"fear": "nonnegative"}), features, target)
    assert fitted.n_obs == 120
    with pytest.raises(ValidationError, match="observations"):
        vm.fit_rung(_rung({"fear": "nonnegative"}), features.iloc[:65], target.iloc[:65])
    with pytest.raises(DataError, match="features missing"):
        vm.fit_rung(_rung({"har_1d": "nonnegative"}), features, target)


def test_predict_median_and_mean_by_hand() -> None:
    fitted = vm.FittedRung(
        rung_id="test",
        intercept=-1.0,
        coefficients={"har_22d": 0.5, "lev_5d": -2.0},
        residual_variance=0.18,
        n_obs=100,
    )
    features = pd.DataFrame({"har_22d": [-4.0, -3.0], "lev_5d": [0.0, -0.1]}, index=_sessions(2))
    # -1 + 0.5 x -4 = -3.0; -1 + 0.5 x -3 + -2 x -0.1 = -2.3.
    log_var = vm.predict_log_variance(fitted, features)
    assert log_var.to_numpy() == pytest.approx([-3.0, -2.3])
    assert vm.median_variance(log_var).to_numpy() == pytest.approx([math.exp(-3.0), math.exp(-2.3)])
    # Mean = median x exp(0.18 / 2) = median x 1.094174.
    assert vm.mean_variance(log_var, 0.18).to_numpy() == pytest.approx(
        [math.exp(-3.0) * 1.0941743, math.exp(-2.3) * 1.0941743], rel=1e-7
    )
    with pytest.raises(ValueError, match="negative"):
        vm.mean_variance(log_var, -0.1)


# --- GARCH --------------------------------------------------------------------------------

TRUE_GARCH = {"omega": 0.02, "alpha": 0.03, "gamma": 0.10, "beta": 0.88, "nu": 6.0}


def _simulate_gjr(n: int, seed: int) -> pd.Series:
    """GJR-GARCH(1,1) with unit-variance Student t shocks, in percent, then as log returns."""
    rng = np.random.default_rng(seed)
    p = TRUE_GARCH
    nu = p["nu"]
    shocks = rng.standard_t(nu, n) / math.sqrt(nu / (nu - 2.0))
    sigma2 = p["omega"] / (1 - p["alpha"] - p["gamma"] / 2 - p["beta"])
    out = np.empty(n)
    for t in range(n):
        out[t] = math.sqrt(sigma2) * shocks[t]
        sigma2 = (
            p["omega"] + (p["alpha"] + p["gamma"] * (out[t] < 0)) * out[t] ** 2 + p["beta"] * sigma2
        )
    return pd.Series(out / 100.0, index=_sessions(n, date(1960, 1, 4)))


@pytest.fixture(scope="module")
def gjr_returns() -> pd.Series:
    return _simulate_gjr(8000, seed=11)


def test_garch_recovers_known_parameters(gjr_returns: pd.Series) -> None:
    fit = vm.fit_garch(gjr_returns)
    assert fit.alpha == pytest.approx(TRUE_GARCH["alpha"], abs=0.02)
    assert fit.gamma == pytest.approx(TRUE_GARCH["gamma"], abs=0.04)
    assert fit.beta == pytest.approx(TRUE_GARCH["beta"], abs=0.03)
    assert fit.nu == pytest.approx(TRUE_GARCH["nu"], abs=1.5)
    persistence = fit.alpha + fit.gamma / 2 + fit.beta
    assert persistence == pytest.approx(0.96, abs=0.015)
    with pytest.raises(DataError, match="500"):
        vm.fit_garch(gjr_returns.iloc[:100])


GIVEN = vm.GarchFit(omega=0.02, alpha=0.03, gamma=0.10, beta=0.88, nu=6.0, n_obs=0)


def test_garch_window_forecast_by_hand(gjr_returns: pd.Series) -> None:
    """Sum of the analytic h-step forecasts: h1 from the recursion, then
    h(k) = omega + (alpha + gamma / 2 + beta) h(k-1) (symmetric shocks)."""
    from arch.univariate import arch_model

    as_of = gjr_returns.index[5000].date()
    model = arch_model(
        100 * gjr_returns, mean="zero", vol="garch", p=1, o=1, q=1, dist="t", rescale=False
    )
    sigma2_t = float(np.asarray(model.fix(GIVEN.as_array()).conditional_volatility)[5000]) ** 2
    r_t = 100 * float(gjr_returns.iloc[5000])
    p = GIVEN
    h = [p.omega + (p.alpha + p.gamma * (r_t < 0)) * r_t**2 + p.beta * sigma2_t]
    n = len(trading_days(as_of + timedelta(days=1), as_of + timedelta(days=30)))
    while len(h) < n:
        h.append(p.omega + (p.alpha + p.gamma / 2 + p.beta) * h[-1])
    expected = YEAR * sum(h) / n / 100**2
    out = vm.garch_window_variance(gjr_returns, GIVEN, [as_of], 30, trading_days_per_year=YEAR)
    assert float(out.iloc[0]) == pytest.approx(expected, rel=1e-9)


def test_garch_forecast_no_look_ahead_and_staleness(gjr_returns: pd.Series) -> None:
    as_of = gjr_returns.index[4000]
    saturday = as_of + pd.Timedelta(days=(5 - as_of.weekday()) % 7 or 7)
    friday = rv.last_session_on_or_before([saturday])[0]
    full = vm.garch_window_variance(
        gjr_returns, GIVEN, [as_of, saturday], 9, trading_days_per_year=YEAR
    )
    cut = vm.garch_window_variance(
        gjr_returns[gjr_returns.index <= friday],
        GIVEN,
        [as_of, saturday],
        9,
        trading_days_per_year=YEAR,
    )
    assert cut.to_numpy() == pytest.approx(full.to_numpy(), rel=1e-12)
    # Saturday uses Friday's close: the same 9-day window from Friday differs only in n.
    assert not math.isnan(float(full.iloc[1]))
    # Data ending before the as-of date's last session: stale, so unknown.
    stale = vm.garch_window_variance(
        gjr_returns[gjr_returns.index < friday], GIVEN, [saturday], 9, trading_days_per_year=YEAR
    )
    assert math.isnan(float(stale.iloc[0]))
    assert vm.garch_window_variance(gjr_returns, GIVEN, [], 9, trading_days_per_year=YEAR).empty


def test_last_session_on_or_before() -> None:
    out = rv.last_session_on_or_before(
        [date(2024, 12, 28), date(2024, 12, 25), date(2024, 12, 24), date(2024, 1, 1)]
    )
    assert [ts.date() for ts in out] == [
        date(2024, 12, 27),
        date(2024, 12, 24),
        date(2024, 12, 24),
        date(2023, 12, 29),
    ]


def test_residual_variance_is_degrees_of_freedom_adjusted() -> None:
    """On a small sample with interior coefficients the fit is ordinary least squares:
    residual variance = sum of squared residuals / (n - parameters)."""
    features, target = _simulated(40, {"har_22d": 0.8, "fear": 0.4}, noise_sd=0.3, seed=4)
    signs: dict[str, vconfig.Sign] = {"har_22d": "nonnegative", "fear": "nonnegative"}
    fitted = vm.fit_rung(_rung(signs), features, target)
    x = np.column_stack([np.ones(40), features.to_numpy()])
    beta, ssr, *_ = np.linalg.lstsq(x, target.to_numpy(), rcond=None)
    assert min(beta[1:]) > 0  # bounds inactive, so the two fits must agree
    assert fitted.residual_variance == pytest.approx(float(ssr[0]) / (40 - 3), rel=1e-9)


def test_shown_ranges_must_be_windows(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="range_shown_calendar_days"):
        vconfig.load_volatility_config(_write(tmp_path, {"range_shown_calendar_days": [9, 45]}))
