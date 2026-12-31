"""Forecast metrics (spec/10 §10b.3, §10c.4): discrimination, probability accuracy, warning
quality and continuous predictive power.

Every function takes aligned 1-D arrays for one sample: `y` binary labels (0/1), `score` any
risk-oriented number (higher = more risk), `p` a probability in [0, 1], `flag` a 0/1 warning.
Labels may use future data, features may not (§10); these functions only compare the two and
never look at dates. Missing values are an error, never dropped silently (CLAUDE.md §15.2).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from second_derivative.errors import DataError

Floats = NDArray[np.float64]


def _arrays(*xs: ArrayLike) -> list[Floats]:
    out = [np.asarray(x, dtype="float64") for x in xs]
    n = len(out[0])
    for a in out:
        if a.ndim != 1:
            raise DataError("metric inputs must be one-dimensional")
        if len(a) != n:
            raise DataError(f"metric inputs differ in length: {[len(b) for b in out]}")
        if np.isnan(a).any():
            raise DataError("metric inputs contain NaN; drop or explain them before scoring")
    if n == 0:
        raise DataError("metric inputs are empty")
    return out


def _labels(y: Floats) -> Floats:
    if not np.isin(y, (0.0, 1.0)).all():
        raise DataError("labels must be 0 or 1")
    return y


def _probs(p: Floats) -> Floats:
    if (p < 0).any() or (p > 1).any():
        raise DataError("probabilities must lie in [0, 1]")
    return p


def _both_classes(y: Floats) -> None:
    if len(np.unique(y)) < 2:
        raise DataError("needs both events and non-events")


def ranks(x: ArrayLike) -> Floats:
    """Return 1-based ranks of x, ties sharing their average rank."""
    a = np.asarray(x, dtype="float64")
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    # Each run of equal values gets the mean of the positions it spans.
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_a)) + 1]
    ends = np.r_[starts[1:], len(a)]
    avg = (starts + ends + 1) / 2.0
    out = np.empty(len(a))
    out[order] = np.repeat(avg, ends - starts)
    return out


def auc(y: ArrayLike, score: ArrayLike) -> float:
    """Return the ROC AUC: the chance a random event week scores above a random non-event
    week, ties counting one half (Mann-Whitney U / (n1 n0)). 0.5 = no skill."""
    yy, s = _arrays(y, score)
    _both_classes(_labels(yy))
    r = ranks(s)
    n1 = yy.sum()
    n0 = len(yy) - n1
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: ArrayLike, score: ArrayLike) -> float:
    """Return the area under the precision-recall curve as average precision: the sum over
    distinct score thresholds (high to low) of precision there times the recall it adds. Tied
    scores enter together. The no-skill value is the event share (PR-AUC for rare targets)."""
    yy, s = _arrays(y, score)
    _both_classes(_labels(yy))
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], yy[order]
    last_of_tie = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s) - 1]
    tp = np.cumsum(y_sorted)[last_of_tie]
    flagged = last_of_tie + 1.0
    precision = tp / flagged
    recall = tp / yy.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def brier(y: ArrayLike, p: ArrayLike) -> float:
    """Return the Brier score: mean squared gap between probability and outcome (0 best)."""
    yy, pp = _arrays(y, p)
    return float(np.mean((_probs(pp) - _labels(yy)) ** 2))


def brier_skill(y: ArrayLike, p: ArrayLike, base_prob: float) -> float:
    """Return the Brier skill score 1 - Brier / Brier of a constant `base_prob` forecast.

    `base_prob` is the training-period base rate (the forecast available at the time), never
    the scored sample's own event share (§10c.4). Positive = beats the base rate."""
    if not 0.0 < base_prob < 1.0:
        raise DataError("base_prob must lie strictly between 0 and 1")
    yy, _ = _arrays(y, p)
    ref = brier(yy, np.full(len(yy), base_prob))
    return 1.0 - brier(y, p) / ref


def log_loss(y: ArrayLike, p: ArrayLike, eps: float = 1e-15) -> float:
    """Return the mean negative log likelihood in nats, probabilities clipped to
    [eps, 1 - eps] so a confident miss costs a large but finite amount."""
    yy, pp = _arrays(y, p)
    q = np.clip(_probs(pp), eps, 1.0 - eps)
    yy = _labels(yy)
    return float(-np.mean(yy * np.log(q) + (1.0 - yy) * np.log1p(-q)))


def _bin_index(p: Floats, n_bins: int) -> NDArray[np.int64]:
    if n_bins < 1:
        raise DataError("n_bins must be at least 1")
    # Equal-width bins on [0, 1]; p = 1 falls in the last bin.
    return np.asarray(np.minimum((p * n_bins).astype("int64"), n_bins - 1), dtype="int64")


def expected_calibration_error(y: ArrayLike, p: ArrayLike, n_bins: int = 10) -> float:
    """Return the expected calibration error: over equal-width probability bins, the share of
    weeks in the bin times |mean outcome - mean probability| there (0 = calibrated)."""
    yy, pp = _arrays(y, p)
    _labels(yy)
    b = _bin_index(_probs(pp), n_bins)
    total = 0.0
    for k in np.unique(b):
        m = b == k
        total += m.mean() * abs(yy[m].mean() - pp[m].mean())
    return float(total)


@dataclass(frozen=True)
class Murphy:
    """Murphy (1973) decomposition of the Brier score over probability bins.

    brier = reliability - resolution + uncertainty + within_bin, where within_bin is the spread
    of forecasts inside bins (0 when every forecast in a bin is the same value)."""

    reliability: float  # calibration error: lower is better
    resolution: float  # how far bin outcome rates move from the overall rate: higher is better
    uncertainty: float  # base-rate variance o(1 - o): fixed by the sample
    within_bin: float


def murphy_decomposition(y: ArrayLike, p: ArrayLike, n_bins: int = 10) -> Murphy:
    """Return the Murphy decomposition of the Brier score on equal-width probability bins."""
    yy, pp = _arrays(y, p)
    _labels(yy)
    b = _bin_index(_probs(pp), n_bins)
    n = len(yy)
    o = yy.mean()
    rel = res = within = 0.0
    for k in np.unique(b):
        m = b == k
        w = m.sum() / n
        pk, ok = pp[m].mean(), yy[m].mean()
        rel += w * (pk - ok) ** 2
        res += w * (ok - o) ** 2
        # Brier inside the bin minus its reliability-and-outcome part: the forecasts' spread
        # and its covariance with outcomes.
        within += w * (np.mean((pp[m] - yy[m]) ** 2) - (pk - ok) ** 2 - ok * (1 - ok))
    return Murphy(float(rel), float(res), float(o * (1 - o)), float(within))


@dataclass(frozen=True)
class Calibration:
    """Logistic recalibration y ~ intercept + slope * logit(p) (Cox 1958): a calibrated
    forecast has intercept 0 and slope 1; slope < 1 means over-confident probabilities."""

    intercept: float
    slope: float


def calibration_fit(
    y: ArrayLike, p: ArrayLike, eps: float = 1e-6, max_iter: int = 100
) -> Calibration:
    """Return the calibration intercept and slope by maximum likelihood (Newton's method; a step
    that overshoots is halved, or a very confident wrong forecast would send the fit away)."""
    yy, pp = _arrays(y, p)
    _both_classes(_labels(yy))
    q = np.clip(_probs(pp), eps, 1.0 - eps)
    x = np.column_stack([np.ones(len(q)), np.log(q / (1.0 - q))])
    quiet, event = x[yy == 0, 1], x[yy == 1, 1]
    if quiet.max() <= event.min() or event.max() <= quiet.min():
        raise DataError("calibration fit: the forecasts separate the classes or do not vary")

    def loss(b: NDArray[np.float64]) -> float:
        z = x @ b
        return float(np.sum(np.logaddexp(0.0, z) - yy * z))

    beta = np.array([0.0, 1.0])
    for _ in range(max_iter):
        mu = 1.0 / (1.0 + np.exp(-(x @ beta)))
        grad = x.T @ (yy - mu)
        hess = (x * (mu * (1.0 - mu))[:, None]).T @ x
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError as exc:
            raise DataError("calibration fit is singular (forecasts do not vary)") from exc
        worst = loss(beta) * (1.0 + 1e-12)  # rounding near the optimum is no overshoot
        while loss(beta + step) > worst and np.max(np.abs(step)) >= 1e-10:
            step = step / 2.0
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            return Calibration(float(beta[0]), float(beta[1]))
    raise DataError("calibration fit did not converge")


@dataclass(frozen=True)
class WarningQuality:
    """A 0/1 warning flag against 0/1 outcomes, week by week (§10c.4)."""

    hit_rate: float  # share of event weeks flagged (recall)
    false_alarm_rate: float  # share of non-event weeks flagged
    j: float  # Peirce / Hanssen-Kuipers skill: hit_rate - false_alarm_rate
    precision: float  # share of flagged weeks that were events (NaN if never flagged)
    f1: float  # NaN if never flagged or no hits
    time_in_alarm: float  # share of all weeks flagged


def warning_quality(y: ArrayLike, flag: ArrayLike) -> WarningQuality:
    """Return hit rate, false-alarm rate, J, precision, F1 and time in alarm."""
    yy, ff = _arrays(y, flag)
    _both_classes(_labels(yy))
    if not np.isin(ff, (0.0, 1.0)).all():
        raise DataError("flags must be 0 or 1")
    tp = float(np.sum((ff == 1) & (yy == 1)))
    fp = float(np.sum((ff == 1) & (yy == 0)))
    hit = tp / yy.sum()
    fa = fp / (len(yy) - yy.sum())
    precision = tp / (tp + fp) if tp + fp > 0 else float("nan")
    f1 = 2 * precision * hit / (precision + hit) if tp > 0 else float("nan")
    return WarningQuality(hit, fa, hit - fa, precision, f1, float(ff.mean()))


def spearman_ic(x: ArrayLike, y: ArrayLike) -> float:
    """Return the Spearman rank correlation (information coefficient) of x and y."""
    xx, yy = _arrays(x, y)
    rx, ry = ranks(xx), ranks(yy)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    if denom == 0:
        raise DataError("spearman_ic needs both inputs to vary")
    return float((rx * ry).sum() / denom)


@dataclass(frozen=True)
class HacSlope:
    """OLS slope of y on x with a Newey-West (Bartlett kernel) standard error."""

    slope: float
    se: float
    t: float


def hac_slope(x: ArrayLike, y: ArrayLike, lag: int) -> HacSlope:
    """Return the OLS slope of y on x (with intercept) and its Newey-West t-statistic.

    `lag` = h - 1 for h-period overlapping forecasts (§10b.3). No small-sample correction.
    A secondary check only: it over-rejects with persistent predictors (§10c.5)."""
    if lag < 0:
        raise DataError("lag must be zero or more")
    xx, yy = _arrays(x, y)
    n = len(xx)
    if n < 3:
        raise DataError("hac_slope needs at least 3 observations")
    design = np.column_stack([np.ones(n), xx])
    xtx = design.T @ design
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError as exc:
        raise DataError("hac_slope: x does not vary") from exc
    beta = xtx_inv @ design.T @ yy
    scores = design * (yy - design @ beta)[:, None]
    meat = scores.T @ scores
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        gamma = scores[k:].T @ scores[:-k]
        meat += w * (gamma + gamma.T)
    cov = xtx_inv @ meat @ xtx_inv
    se = float(np.sqrt(cov[1, 1]))
    slope = float(beta[1])
    return HacSlope(slope, se, slope / se if se > 0 else float("nan"))
