"""Probability mapping: turn an indicator's feature into a probability so it can be scored as a
forecast (spec/10 §10c.2). Logistic regression of the label on the feature with the slope held
at zero or above (the YAML sign is applied to the feature first, so a fixed sign can never flip).

Out-of-fold probabilities come from CPCV (§10c.3): each row's probability is the mean of the
predictions from the splits that test it, and its reference forecast is the mean of those
splits' training base rates (BSS against the base rate known when training, never the scored
rows' own share, §10c.4).

Firth's bias reduction (§10c.2; Firth 1993, King & Zeng 2001) is used by the training
scorecards (`firth=True`): it shrinks slopes for rare targets (Bear and Recession Risk) and
always has a finite fit, even when the classes are separated. The M7 studies used the plain
maximum-likelihood fit (Correction Risk, base rate 15-40%) and keep it, so they reproduce.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from second_derivative.errors import DataError
from second_derivative.validation.cv import Split

Floats = NDArray[np.float64]


@dataclass(frozen=True)
class Logit:
    """P(y = 1 | x) = 1 / (1 + exp(-(intercept + slope * x))), slope >= 0."""

    intercept: float
    slope: float

    def predict(self, x: ArrayLike) -> Floats:
        """Return the probability for each feature value."""
        z = self.intercept + self.slope * np.asarray(x, dtype="float64")
        return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype="float64")


def _base(y: Floats) -> Logit:
    rate = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    return Logit(float(np.log(rate / (1 - rate))), 0.0)


def _firth_base(y: Floats) -> Logit:
    # Firth's intercept-only fit has a closed form: (events + 1/2) / (n + 1).
    rate = (float(y.sum()) + 0.5) / (len(y) + 1.0)
    return Logit(float(np.log(rate / (1 - rate))), 0.0)


def _firth(design: Floats, y: Floats, max_iter: int) -> Floats:
    """Return Firth's penalised maximum-likelihood coefficients (Newton steps on the modified
    score U* = X'(y - mu + h (1/2 - mu)), h the hat diagonal, with step halving)."""

    def penalised(beta: Floats) -> float:
        mu = np.clip(1.0 / (1.0 + np.exp(-(design @ beta))), 1e-300, 1 - 1e-16)
        info = (design * (mu * (1.0 - mu))[:, None]).T @ design
        sign, logdet = np.linalg.slogdet(info)
        ll = float(np.sum(y * np.log(mu) + (1.0 - y) * np.log1p(-mu)))
        return ll + 0.5 * logdet if sign > 0 else -np.inf

    beta = np.zeros(design.shape[1])
    beta[0] = _firth_base(y).intercept
    current = penalised(beta)
    for _ in range(max_iter):
        mu = 1.0 / (1.0 + np.exp(-(design @ beta)))
        w = mu * (1.0 - mu)
        info = (design * w[:, None]).T @ design
        inv = np.linalg.inv(info)
        h = w * np.einsum("ij,jk,ik->i", design, inv, design)
        step = inv @ (design.T @ (y - mu + h * (0.5 - mu)))
        scale = 1.0
        while scale > 1e-6:
            trial = beta + scale * step
            value = penalised(trial)
            if value >= current - 1e-12:
                break
            scale /= 2.0
        beta, current = trial, value
        if np.max(np.abs(scale * step)) < 1e-10:
            return np.asarray(beta, dtype="float64")
    raise DataError("fit_logit (Firth) did not converge")


def fit_logit(x: ArrayLike, y: ArrayLike, max_iter: int = 100, firth: bool = False) -> Logit:
    """Return the maximum-likelihood logistic fit of y on x with slope >= 0: the unconstrained
    fit if its slope is positive, otherwise the intercept-only fit (the base rate), which is
    the constrained optimum when the likelihood is concave and its best slope is negative.
    One class only, or separated classes that drive the slope to infinity, are errors.
    With `firth=True` the fits are Firth's penalised ones (the intercept-only fit is then
    (events + 1/2) / (n + 1)); separation is no longer an error."""
    xx = np.asarray(x, dtype="float64")
    yy = np.asarray(y, dtype="float64")
    if xx.shape != yy.shape or xx.ndim != 1 or len(xx) == 0:
        raise DataError("fit_logit needs equal-length one-dimensional inputs")
    if np.isnan(xx).any() or np.isnan(yy).any():
        raise DataError("fit_logit input contains NaN")
    if yy.min() == yy.max():
        raise DataError("fit_logit needs both events and non-events")
    base = _firth_base if firth else _base
    if xx.min() == xx.max():
        return base(yy)
    design = np.column_stack([np.ones(len(xx)), xx])
    if firth:
        b = _firth(design, yy, max_iter)
        return Logit(float(b[0]), float(b[1])) if b[1] > 0 else base(yy)
    beta = np.array([_base(yy).intercept, 0.0])
    for _ in range(max_iter):
        mu = 1.0 / (1.0 + np.exp(-(design @ beta)))
        grad = design.T @ (yy - mu)
        hess = (design * (mu * (1.0 - mu))[:, None]).T @ design
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError as exc:
            raise DataError(
                "fit_logit: classes are separated (the slope has no finite fit)"
            ) from exc
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    else:
        raise DataError("fit_logit did not converge (classes may be separated)")
    return Logit(float(beta[0]), float(beta[1])) if beta[1] > 0 else _base(yy)


@dataclass(frozen=True)
class OutOfFold:
    """Out-of-fold probabilities and the matching base-rate reference, one per tested row."""

    rows: NDArray[np.int64]
    prob: Floats
    base: Floats


def out_of_fold(x: ArrayLike, y: ArrayLike, splits: list[Split], firth: bool = False) -> OutOfFold:
    """Return the mean out-of-fold probability and training base rate for every row that some
    split tests (§10c.3 CPCV). Splits whose training rows hold one class only, or none at all
    (a short sample purged away around its test blocks), are skipped."""
    xx = np.asarray(x, dtype="float64")
    yy = np.asarray(y, dtype="float64")
    total = np.zeros(len(xx))
    base = np.zeros(len(xx))
    count = np.zeros(len(xx))
    for s in splits:
        ytr = yy[s.train]
        if len(ytr) == 0 or ytr.min() == ytr.max():
            continue
        fit = fit_logit(xx[s.train], ytr, firth=firth)
        total[s.test] += fit.predict(xx[s.test])
        base[s.test] += ytr.mean()
        count[s.test] += 1
    rows = np.flatnonzero(count > 0)
    if len(rows) == 0:
        raise DataError("no split could be fitted")
    return OutOfFold(rows, total[rows] / count[rows], base[rows] / count[rows])
