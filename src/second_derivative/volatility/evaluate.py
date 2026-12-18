"""Loss functions and forecast tests for the volatility ladder (spec/20.5).

Variances are annualised fractions (0.04 = 20% volatility). Losses are per forecast row;
callers take means over the rows they compare. Every test here works on rows in time order.
Diebold-Mariano, Kupiec, Christoffersen and Holm come from `validation/`.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats

from second_derivative.errors import DataError

Floats = np.ndarray


def _positive_pair(realised: Floats, forecast: Floats) -> tuple[Floats, Floats]:
    r = np.asarray(realised, dtype="float64")
    h = np.asarray(forecast, dtype="float64")
    if r.shape != h.shape or r.ndim != 1:
        raise DataError("realised and forecast must be one-dimensional and of equal length")
    if not (np.isfinite(r).all() and np.isfinite(h).all()):
        raise DataError("realised or forecast holds NaN or infinity")
    if (r <= 0.0).any() or (h <= 0.0).any():
        raise DataError("variances must be positive")
    return r, h


def qlike(realised: Floats, forecast: Floats) -> Floats:
    """Return QLIKE per row, `r / h - ln(r / h) - 1` (Patton 2011): 0 when h = r, never negative.

    Minimised in expectation by the conditional mean of r, so it is given mean forecasts.
    """
    r, h = _positive_pair(realised, forecast)
    ratio = r / h
    out: Floats = ratio - np.log(ratio) - 1.0
    return out


def squared_error(realised: Floats, forecast: Floats) -> Floats:
    """Return the squared error on variance per row, `(r - h)^2`."""
    r, h = _positive_pair(realised, forecast)
    out: Floats = (r - h) ** 2
    return out


def abs_error_vol_points(realised: Floats, forecast: Floats) -> Floats:
    """Return |100 sqrt(r) - 100 sqrt(h)| per row, in volatility points (for readers only)."""
    r, h = _positive_pair(realised, forecast)
    out: Floats = np.abs(100.0 * np.sqrt(r) - 100.0 * np.sqrt(h))
    return out


def qlike_skill(model_loss: Floats, benchmark_loss: Floats) -> float:
    """Return `1 - mean(model QLIKE) / mean(benchmark QLIKE)` on the same rows (0.05 = 5%)."""
    a = np.asarray(model_loss, dtype="float64")
    b = np.asarray(benchmark_loss, dtype="float64")
    if a.shape != b.shape or len(a) == 0:
        raise DataError("losses must be non-empty and of equal length")
    return float(1.0 - a.mean() / b.mean())


@dataclass(frozen=True)
class HacOls:
    """OLS coefficients (intercept first) with a Newey-West covariance."""

    beta: Floats
    cov: Floats
    n: int


def hac_ols(x: Floats, y: Floats, lag: int) -> HacOls:
    """Return OLS of y on [1, x] with a Bartlett-kernel (Newey-West) covariance up to `lag`.

    `x`: (n,) or (n, k). `lag` = h - 1 for forecasts of overlapping h-row windows.
    """
    xx = np.asarray(x, dtype="float64")
    yy = np.asarray(y, dtype="float64")
    if xx.ndim == 1:
        xx = xx[:, None]
    n = len(yy)
    if xx.shape[0] != n or yy.ndim != 1:
        raise DataError("x and y must have the same number of rows")
    if not (np.isfinite(xx).all() and np.isfinite(yy).all()):
        raise DataError("x or y holds NaN or infinity")
    if lag < 0:
        raise DataError("lag must be zero or more")
    design = np.column_stack([np.ones(n), xx])
    if n <= design.shape[1]:
        raise DataError("too few rows for the regression")
    try:
        xtx_inv = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError as exc:
        raise DataError("regressors are collinear") from exc
    beta = xtx_inv @ design.T @ yy
    scores = design * (yy - design @ beta)[:, None]
    meat = scores.T @ scores
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - k / (lag + 1.0)
        gamma = scores[k:].T @ scores[:-k]
        meat += weight * (gamma + gamma.T)
    return HacOls(beta=beta, cov=xtx_inv @ meat @ xtx_inv, n=n)


@dataclass(frozen=True)
class MincerZarnowitz:
    """log realised = a + b log forecast; unbiased when a = 0 and b = 1."""

    intercept: float
    slope: float
    wald: float  # HAC Wald statistic for (a, b) = (0, 1), chi-squared with 2 df
    p_value: float


def mincer_zarnowitz(log_realised: Floats, log_forecast: Floats, lag: int) -> MincerZarnowitz:
    """Return the Mincer-Zarnowitz regression on log variance with a HAC joint test."""
    fit = hac_ols(log_forecast, log_realised, lag)
    gap = fit.beta - np.array([0.0, 1.0])
    wald = float(gap @ np.linalg.solve(fit.cov, gap))
    return MincerZarnowitz(
        intercept=float(fit.beta[0]),
        slope=float(fit.beta[1]),
        wald=wald,
        p_value=float(stats.chi2.sf(wald, 2)),
    )


@dataclass(frozen=True)
class Encompassing:
    """log realised = a + b_implied log implied forecast + b_model log model forecast."""

    implied_coefficient: float
    model_coefficient: float
    model_t: float  # HAC t of the model coefficient
    p_model_adds: float  # one-sided p for b_model > 0 (normal reference)


def encompassing(
    log_realised: Floats, log_implied: Floats, log_model: Floats, lag: int
) -> Encompassing:
    """Return the encompassing regression: does the model add to the implied forecast?"""
    fit = hac_ols(np.column_stack([log_implied, log_model]), log_realised, lag)
    se = float(np.sqrt(fit.cov[2, 2]))
    t = float(fit.beta[2] / se) if se > 0 else float("nan")
    return Encompassing(
        implied_coefficient=float(fit.beta[1]),
        model_coefficient=float(fit.beta[2]),
        model_t=t,
        p_model_adds=float(stats.norm.sf(t)),
    )


def model_confidence_set(
    losses: pd.DataFrame, *, size: float, block_size: int, reps: int, seed: int
) -> dict[str, float]:
    """Return each model's MCS p-value (Hansen, Lunde and Nason 2011; `arch`, range statistic,
    stationary bootstrap). A model is in the set at level `size` when its p-value > size.
    `losses`: one column per model, rows in time order, no NaN."""
    if losses.isna().to_numpy().any():
        raise DataError("losses hold NaN")
    if losses.shape[1] < 2:
        raise DataError("the MCS needs at least two models")
    mcs = MCS(
        losses.to_numpy(dtype="float64"),
        size=size,
        reps=reps,
        block_size=block_size,
        method="r",
        bootstrap="stationary",
        seed=np.random.default_rng(seed),
    )
    mcs.compute()
    pvalues = mcs.pvalues.iloc[:, 0]
    models = pvalues.index.to_numpy(dtype="int64")
    return {
        str(losses.columns[i]): float(p)
        for i, p in zip(models, pvalues.to_numpy(dtype="float64"), strict=True)
    }


def non_overlapping(as_of: pd.DatetimeIndex, calendar_days: int) -> pd.DatetimeIndex:
    """Return as-of dates whose forward windows do not overlap: the first date, then each
    next date at least `calendar_days` after the last one kept."""
    kept: list[pd.Timestamp] = []
    for stamp in pd.DatetimeIndex(as_of).sort_values():
        if not kept or stamp - kept[-1] >= pd.Timedelta(days=calendar_days):
            kept.append(stamp)
    return pd.DatetimeIndex(kept)
