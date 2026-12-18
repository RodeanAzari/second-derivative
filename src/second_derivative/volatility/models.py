"""The model ladder of spec/20.3: inputs, fits and forecasts of a window's variance.

Every forecast is of the annualised variance over the forward window (realised.py), as of a
close. The rungs:
- `vol_rw`: the trailing window of the same length (`realised.window_variance`, "trailing").
- `vol_ewma`: 252 x `ewma_variance` (RiskMetrics, lambda fixed), the same for every window.
- `vol_garch`: `fit_garch` then `garch_window_variance` (GJR-GARCH(1,1), Student t).
- the regression rungs (`vol_implied`, `vol_har`, `vol_har_iv`, `vol_har_iv_mood`,
  `vol_har_iv_x`, from `config/volatility.yaml`): `fit_rung` on log variance, one fit per
  window, signs enforced as bounds; `predict_log_variance`.
The published point forecast is the median, `exp(log forecast)`; `mean_variance` adds the
half-variance correction. Nothing here reads the store: callers pass data known at the as-of.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from arch.univariate import HARX, arch_model
from scipy.optimize import lsq_linear

from second_derivative.errors import DataError, ValidationError
from second_derivative.volatility.config import Rung
from second_derivative.volatility.realised import last_session_on_or_before, window_sessions

# arch fits better on percent returns; variances come back in percent squared.
_PERCENT = 100.0
# A regression needs at least this many observations per fitted parameter.
MIN_OBS_PER_PARAMETER = 10


def har_features(
    returns: pd.Series, *, floor_share: float, trading_days_per_year: int
) -> pd.DataFrame:
    """Return the HAR and leverage features known at each session's close (spec/20.3).

    `returns`: daily close-to-close log returns (`realised.log_returns`). Columns `har_1d`,
    `har_5d`, `har_22d`: log of trading_days_per_year x the mean squared return over the last
    1, 5, 22 sessions, each mean floored at `floor_share` x the 22-session mean. `lev_5d`,
    `lev_22d`: the sum of the last 5 or 22 returns if negative, else 0. Starts at the 22nd
    return (earlier rows would be partial).
    """
    squared = returns.pow(2)
    means = {k: squared.rolling(k).mean() for k in (1, 5, 22)}
    floor = floor_share * means[22]
    known = means[22].notna()
    if (means[22][known] <= 0.0).any():
        raise DataError("returns: 22 sessions in a row without a move; HAR terms undefined")
    frame = pd.DataFrame(
        {
            f"har_{k}d": np.log(trading_days_per_year * np.maximum(mean, floor))
            for k, mean in means.items()
        }
        | {f"lev_{k}d": np.minimum(returns.rolling(k).sum(), 0.0) for k in (5, 22)},
        index=returns.index,
    )
    return frame.loc[known]


def ewma_variance(returns: pd.Series, *, lam: float, seed_sessions: int) -> pd.Series:
    """Return the RiskMetrics EWMA daily variance after each session's close (not annualised).

    s2[t] = lam x s2[t-1] + (1 - lam) x r[t]^2, started at the mean squared return of the
    first `seed_sessions` returns (dated at the last of them); no value before.
    """
    if len(returns) < seed_sessions:
        raise DataError(f"returns: need {seed_sessions} sessions to start the EWMA")
    squared = returns.to_numpy(dtype="float64") ** 2
    out = np.empty(len(squared) - seed_sessions + 1)
    out[0] = squared[:seed_sessions].mean()
    for i, value in enumerate(squared[seed_sessions:], start=1):
        out[i] = lam * out[i - 1] + (1.0 - lam) * value
    return pd.Series(out, index=returns.index[seed_sessions - 1 :], name="variance")


@dataclass(frozen=True)
class GarchFit:
    """GJR-GARCH(1,1) parameters, Student t, zero mean, on returns in percent.

    sigma2[t] = omega + (alpha + gamma x [r[t-1] < 0]) x r[t-1]^2 + beta x sigma2[t-1].
    """

    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float
    n_obs: int

    def as_array(self) -> np.ndarray:
        """Return the parameters in arch's order (omega, alpha, gamma, beta, nu)."""
        return np.array([self.omega, self.alpha, self.gamma, self.beta, self.nu])


def _garch_model(returns: pd.Series) -> HARX:
    return arch_model(
        _PERCENT * returns, mean="zero", vol="garch", p=1, o=1, q=1, dist="t", rescale=False
    )


def fit_garch(returns: pd.Series) -> GarchFit:
    """Return the maximum-likelihood GJR-GARCH(1,1)-t fit on `returns` (daily log returns)."""
    if len(returns) < 500:
        raise DataError("returns: need at least 500 sessions to fit a GARCH model")
    result = _garch_model(returns).fit(disp="off")
    if result.convergence_flag != 0:
        raise ValidationError(f"GARCH fit did not converge (flag {result.convergence_flag})")
    p = result.params
    return GarchFit(
        omega=float(p["omega"]),
        alpha=float(p["alpha[1]"]),
        gamma=float(p["gamma[1]"]),
        beta=float(p["beta[1]"]),
        nu=float(p["nu"]),
        n_obs=len(returns),
    )


def garch_conditional_variance(returns: pd.Series, fit: GarchFit) -> pd.Series:
    """Return each session's GARCH variance (daily, a fraction, not annualised): the forecast
    for that day made after the previous close, filtered with the fixed parameters `fit`."""
    fixed = _garch_model(returns).fix(fit.as_array())
    vol = np.asarray(fixed.conditional_volatility, dtype="float64") / _PERCENT
    return pd.Series(vol**2, index=returns.index, name="variance")


def garch_window_variance(
    returns: pd.Series,
    fit: GarchFit,
    as_of_dates: Sequence[date] | pd.DatetimeIndex,
    calendar_days: int,
    *,
    trading_days_per_year: int,
) -> pd.Series:
    """Return the GARCH forecast of each as-of date's forward-window variance, annualised.

    The fixed parameters `fit` filter `returns` up to the as-of date's last session, then the
    analytic forecasts of the next n daily variances are summed and scaled by
    trading_days_per_year / n (n = sessions in the window). NaN where the as-of date's last
    session is not in `returns` (the forecast would be stale) or the window has no session.
    """
    as_of = pd.DatetimeIndex(list(as_of_dates)).as_unit("s")
    out = np.full(len(as_of), np.nan)
    if as_of.empty:
        return pd.Series(out, index=as_of, name="variance")
    n_sessions = window_sessions(as_of, calendar_days, side="forward")
    index = pd.DatetimeIndex(returns.index).as_unit("s")
    position = index.get_indexer(last_session_on_or_before(as_of))
    usable = (position >= 0) & (n_sessions > 0)
    if usable.any():
        fixed = _garch_model(returns).fix(fit.as_array())
        forecasts = fixed.forecast(
            horizon=int(n_sessions[usable].max()),
            start=index[int(np.min(position[usable]))],
            reindex=False,
            method="analytic",
        ).variance
        rows = pd.DatetimeIndex(forecasts.index).as_unit("s").get_indexer(index[position[usable]])
        cumulative = np.cumsum(forecasts.to_numpy(), axis=1) / _PERCENT**2
        n = n_sessions[usable]
        out[usable] = trading_days_per_year * cumulative[rows, n - 1] / n
    return pd.Series(out, index=as_of, name="variance")


@dataclass(frozen=True)
class FittedRung:
    """A regression rung fitted to log variance for one window."""

    rung_id: str
    intercept: float
    coefficients: dict[str, float]
    residual_variance: float  # of the log-variance errors, degrees-of-freedom adjusted
    n_obs: int


def _design(features: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    missing = set(names) - set(features.columns)
    if missing:
        raise DataError(f"features missing: {sorted(missing)}")
    return features.loc[:, list(names)].astype("float64")


def fit_rung(rung: Rung, features: pd.DataFrame, target_log_variance: pd.Series) -> FittedRung:
    """Return the bounded least-squares fit of log target variance on the rung's features.

    Rows where the target or any feature is unknown are left out. The intercept is free; each
    coefficient is bounded at zero on the side its sign forbids (CLAUDE.md §2 rule 4).
    """
    names = list(rung.features)
    design = _design(features, names)
    frame = design.join(target_log_variance.rename("_target"), how="inner").dropna()
    n_obs, n_params = len(frame), rung.n_parameters
    if n_obs < MIN_OBS_PER_PARAMETER * n_params:
        raise ValidationError(
            f"{rung.id}: {n_obs} observations for {n_params} parameters "
            f"(need {MIN_OBS_PER_PARAMETER} per parameter)"
        )
    x = np.column_stack([np.ones(n_obs), frame[names].to_numpy()])
    y = frame["_target"].to_numpy()
    lower = [-np.inf] + [0.0 if rung.features[n] == "nonnegative" else -np.inf for n in names]
    upper = [np.inf] + [np.inf if rung.features[n] == "nonnegative" else 0.0 for n in names]
    result = lsq_linear(x, y, bounds=(lower, upper), method="bvls")
    if not result.success:
        raise ValidationError(f"{rung.id}: bounded least squares failed: {result.message}")
    residuals = y - x @ result.x
    return FittedRung(
        rung_id=rung.id,
        intercept=float(result.x[0]),
        coefficients={n: float(b) for n, b in zip(names, result.x[1:], strict=True)},
        residual_variance=float(residuals @ residuals / (n_obs - n_params)),
        n_obs=n_obs,
    )


def predict_log_variance(fitted: FittedRung, features: pd.DataFrame) -> pd.Series:
    """Return the log annualised variance forecast per row; NaN where a feature is unknown."""
    design = _design(features, list(fitted.coefficients))
    coefficients = np.array(list(fitted.coefficients.values()))
    values = fitted.intercept + design.to_numpy() @ coefficients
    return pd.Series(values, index=features.index, name="log_variance")


def median_variance(log_variance: pd.Series) -> pd.Series:
    """Return the median forecast of annualised variance, exp(log forecast) (spec/20.2)."""
    return pd.Series(np.exp(log_variance.to_numpy()), index=log_variance.index, name="variance")


def mean_variance(log_variance: pd.Series, residual_variance: float) -> pd.Series:
    """Return the mean forecast: exp(log forecast + residual_variance / 2) (lognormal errors)."""
    if residual_variance < 0.0:
        raise ValueError("residual_variance must not be negative")
    values = np.exp(log_variance.to_numpy() + 0.5 * residual_variance)
    return pd.Series(values, index=log_variance.index, name="variance")
