"""Monte Carlo significance tests (spec/10 §10c.5): M2 circular shift, M4 matched random
alarms, M5 random event dates, M6 control indicators, and the M8 Monte Carlo error.

Every test is one-sided in the risk direction: a larger statistic is better, and
p = (1 + #{null >= observed}) / (1 + N). Arrays are weekly rows on one calendar, aligned by
position; randomness comes only from the `numpy.random.Generator` passed in (CLAUDE.md §15.2).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from second_derivative.errors import DataError
from second_derivative.validation.metrics import auc, ranks

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]

# Ties between the observed statistic and a null draw count against the indicator; the tolerance
# stops floating-point noise in an otherwise equal value from deciding which side it falls on.
_TIE = 1e-12


@dataclass(frozen=True)
class McTest:
    """One Monte Carlo test: the observed statistic, its null draws and the one-sided p-value
    with its Monte Carlo standard error sqrt(p (1 - p) / N) (M8)."""

    observed: float
    null: Floats
    p: float
    se: float


def mc_test(observed: float, null: ArrayLike) -> McTest:
    """Return the one-sided Monte Carlo p-value of `observed` against `null` (NaN draws are an
    error: the caller decides what an undefined draw means)."""
    n = np.asarray(null, dtype="float64")
    if n.ndim != 1 or len(n) == 0:
        raise DataError("null must be a non-empty one-dimensional array")
    if np.isnan(n).any() or np.isnan(observed):
        raise DataError("Monte Carlo statistics contain NaN")
    p = (1.0 + float(np.sum(n >= observed - _TIE))) / (1.0 + len(n))
    return McTest(float(observed), n, p, float(np.sqrt(p * (1.0 - p) / len(n))))


def _binary(y: ArrayLike, name: str) -> Floats:
    a = np.asarray(y, dtype="float64")
    if a.ndim != 1 or len(a) == 0:
        raise DataError(f"{name} must be a non-empty one-dimensional array")
    if np.isnan(a).any() or not np.isin(a, (0.0, 1.0)).all():
        raise DataError(f"{name} must be 0 or 1 with no NaN")
    return a


def _series(x: ArrayLike, n: int) -> Floats:
    a = np.asarray(x, dtype="float64")
    if a.ndim != 1 or len(a) != n:
        raise DataError("indicator and labels differ in length")
    if np.isnan(a).any():
        raise DataError("indicator contains NaN")
    return a


def _keep_mask(keep: ArrayLike | None, n: int) -> Bools:
    if keep is None:
        return np.ones(n, dtype=bool)
    k = np.asarray(keep, dtype=bool)
    if k.shape != (n,):
        raise DataError("keep mask and labels differ in length")
    return k


# --- M2: circular shift ------------------------------------------------------------------------


def _shifts(n: int, min_shift: int) -> Ints:
    if min_shift < 1:
        raise DataError("min_shift must be at least 1")
    k = np.arange(min_shift, n - min_shift + 1, dtype="int64")
    if len(k) == 0:
        raise DataError(f"series of {n} rows has no shift between {min_shift} and n - {min_shift}")
    return k


def rotation_test(
    x: ArrayLike, y: ArrayLike, min_shift: int = 104, keep: ArrayLike | None = None
) -> McTest:
    """Return the circular-shift test (M2) of the AUC of indicator `x` for labels `y`.

    The null rotates the indicator by every k with min_shift <= k <= n - min_shift rows,
    wrapping around: shifted x_t = x_(t - k). Persistence of both series is kept; only the
    alignment is broken. With `keep` (e.g. early-warning weeks) the indicator is rotated on the
    full calendar and the AUC is computed on the kept rows. A screen, never a hurdle (§10c.5)."""
    yy = _binary(y, "labels")
    xx = _series(x, len(yy))
    kk = _keep_mask(keep, len(yy))
    shifts = _shifts(len(yy), min_shift)
    observed = auc(yy[kk], xx[kk])
    if kk.all():
        # AUC is linear in the event rows' rank sum and rotation does not change ranks, so all
        # shifts come from one circular cross-correlation: c[k] = sum_t y_t r_(t - k).
        r = ranks(xx)
        c = np.fft.irfft(np.fft.rfft(yy) * np.conj(np.fft.rfft(r)), n=len(yy))
        n1 = yy.sum()
        n0 = len(yy) - n1
        null = (c[shifts] - n1 * (n1 + 1) / 2) / (n1 * n0)
    else:
        null = np.array([auc(yy[kk], np.roll(xx, int(k))[kk]) for k in shifts])
    return mc_test(observed, null)


# --- M4: matched random alarms -----------------------------------------------------------------


@dataclass(frozen=True)
class AlarmShape:
    """How often a 0/1 warning flag is on and for how long: the two numbers M4 matches."""

    time_in_alarm: float  # share of rows flagged
    mean_spell: float  # mean length of a run of flagged rows, in rows


def alarm_shape(flag: ArrayLike) -> AlarmShape:
    """Return the share of time in alarm and the mean alarm-spell length of a 0/1 flag."""
    f = _binary(flag, "flag").astype(bool)
    if not f.any() or f.all():
        raise DataError("flag must be on some of the time and off some of the time")
    starts = int(f[0]) + int(np.sum(f[1:] & ~f[:-1]))
    return AlarmShape(float(f.mean()), float(f.sum() / starts))


def markov_alarms(n: int, shape: AlarmShape, reps: int, rng: np.random.Generator) -> Bools:
    """Return `reps` random 0/1 alarm series of n rows (shape reps x n) from a two-state Markov
    chain whose stationary share of time on and mean on-spell match `shape`.

    Leaving an alarm has chance b = 1 / mean_spell per row; entering has a = b * s / (1 - s) for
    share s, so the long-run share on is a / (a + b) = s. The first row is drawn from that
    long-run share, so every row has the same chance of being on."""
    if n < 1 or reps < 1:
        raise DataError("markov_alarms needs n >= 1 and reps >= 1")
    s, spell = shape.time_in_alarm, shape.mean_spell
    if not 0.0 < s < 1.0 or spell < 1.0:
        raise DataError("need 0 < time_in_alarm < 1 and mean_spell >= 1")
    leave = 1.0 / spell
    enter = leave * s / (1.0 - s)
    if enter > 1.0:
        raise DataError("alarm shape impossible for a Markov chain: spells too short for share")
    u = rng.random((reps, n))
    out = np.empty((reps, n), dtype=bool)
    out[:, 0] = u[:, 0] < s
    for t in range(1, n):
        out[:, t] = np.where(out[:, t - 1], u[:, t] >= leave, u[:, t] < enter)
    return out


def _j_many(y: Bools, flags: Bools) -> Floats:
    """J = hit rate - false-alarm rate for each row of `flags` against labels y."""
    hit = (flags & y).sum(axis=1) / y.sum()
    fa = (flags & ~y).sum(axis=1) / (~y).sum()
    return np.asarray(hit - fa, dtype="float64")


def matched_alarm_test(
    y: ArrayLike,
    flag: ArrayLike,
    reps: int,
    rng: np.random.Generator,
    keep: ArrayLike | None = None,
) -> McTest:
    """Return the matched-random-alarm test (M4) of the flag's J (hit rate - false-alarm rate).

    Random flags with the same time in alarm and mean spell length, measured on the full
    calendar, are simulated there and scored on the `keep` rows (early-warning weeks), like the
    real flag. The flag passes if it beats the 95th percentile (99th for tier C), i.e. p < 0.05.
    Lead times are compared with the episode table (step 10), not here."""
    yy = _binary(y, "labels").astype(bool)
    ff = _binary(flag, "flag").astype(bool)
    if len(ff) != len(yy):
        raise DataError("flag and labels differ in length")
    kk = _keep_mask(keep, len(yy))
    yk = yy[kk]
    if yk.all() or not yk.any():
        raise DataError("needs both events and non-events on the kept rows")
    observed = float(_j_many(yk, ff[kk][None, :])[0])
    sims = markov_alarms(len(yy), alarm_shape(ff), reps, rng)
    return mc_test(observed, _j_many(yk, sims[:, kk]))


# --- M5: random event dates --------------------------------------------------------------------


@dataclass(frozen=True)
class EventPathTest:
    """Indicator paths before real and pseudo event dates (M5).

    `real_path[j]` is the mean indicator reading j rows before the real events (j = window..0
    reads left to right: index 0 is `window` rows before, the last index is the event row);
    `null_paths` holds the same for each draw of pseudo-events. `test` compares the mean over the
    window, real against pseudo."""

    real_path: Floats
    null_paths: Floats
    test: McTest


def random_event_dates(
    eligible: ArrayLike, n_events: int, min_gap: int, reps: int, rng: np.random.Generator
) -> Ints:
    """Return `reps` sets of `n_events` pseudo-event rows (shape reps x n_events, sorted), drawn
    from the eligible rows with every pair at least `min_gap` rows apart.

    Each set is built by visiting the eligible rows in random order and keeping a row when it is
    far enough from those already kept (random sequential placement); a set that fills up
    before reaching n_events is redrawn, up to 100 times."""
    e = np.flatnonzero(np.asarray(eligible, dtype=bool))
    if n_events < 1 or reps < 1 or min_gap < 1:
        raise DataError("need n_events >= 1, reps >= 1 and min_gap >= 1")
    if len(e) < n_events:
        raise DataError("fewer eligible rows than events")
    out = np.empty((reps, n_events), dtype="int64")
    for b in range(reps):
        for _ in range(100):
            kept: list[int] = []
            for pos in rng.permutation(e):
                if all(abs(int(pos) - q) >= min_gap for q in kept):
                    kept.append(int(pos))
                    if len(kept) == n_events:
                        break
            if len(kept) == n_events:
                out[b] = np.sort(kept)
                break
        else:
            raise DataError(f"cannot place {n_events} events {min_gap} rows apart")
    return out


def _mean_paths(x: Floats, events: Ints, window: int) -> Floats:
    """Mean of x over rows event - window .. event for each set of events (rows of `events`)."""
    offsets = np.arange(-window, 1)
    return np.asarray(x[events[..., None] + offsets].mean(axis=-2), dtype="float64")


def random_dates_test(
    x: ArrayLike,
    events: ArrayLike,
    eligible: ArrayLike,
    window: int,
    reps: int,
    rng: np.random.Generator,
) -> EventPathTest:
    """Return the random-event-date test (M5): the indicator's mean path over the `window` rows
    up to each real event (e.g. episode peaks) against the same for pseudo-events placed on
    random `eligible` rows (e.g. early-warning weeks), as many as the real events and at least as
    far apart as the closest pair of real events.

    The p-value compares the window mean of the real path with the pseudo paths' (higher =
    the indicator reads more risk before real events). Rows before `window` are not eligible."""
    xx = np.asarray(x, dtype="float64")
    if xx.ndim != 1 or np.isnan(xx).any():
        raise DataError("indicator must be one-dimensional with no NaN")
    ev = np.sort(np.asarray(events, dtype="int64"))
    if ev.ndim != 1 or len(ev) == 0:
        raise DataError("need at least one event row")
    if window < 0:
        raise DataError("window must be zero or more")
    if ev[0] < window or ev[-1] >= len(xx):
        raise DataError("every event needs `window` rows of indicator before it")
    el = _keep_mask(eligible, len(xx)).copy()
    el[:window] = False
    min_gap = int(np.min(np.diff(ev))) if len(ev) > 1 else 1
    pseudo = random_event_dates(el, len(ev), max(min_gap, 1), reps, rng)
    real_path = _mean_paths(xx, ev, window)
    null_paths = _mean_paths(xx, pseudo, window)
    test = mc_test(float(real_path.mean()), null_paths.mean(axis=1))
    return EventPathTest(real_path, null_paths, test)


# --- M6: control indicators --------------------------------------------------------------------


def lagged(x: ArrayLike, rows: int) -> Floats:
    """Return x delayed by `rows` (value at t = x at t - rows; the first rows are NaN): a
    negative control when the delay is 24 months (it only reports old news)."""
    return _moved(x, rows)


def led(x: ArrayLike, rows: int) -> Floats:
    """Return x moved earlier by `rows` (value at t = x at t + rows; the last rows are NaN): a
    positive control that sees the future. Never an input to anything but a control test."""
    return _moved(x, -rows)


def _moved(x: ArrayLike, rows: int) -> Floats:
    a = np.asarray(x, dtype="float64")
    if a.ndim != 1:
        raise DataError("control input must be one-dimensional")
    out = np.full(len(a), np.nan)
    if rows >= 0:
        out[rows:] = a[: len(a) - rows]
    else:
        out[:rows] = a[-rows:]
    return out


def noisy_copy(x: ArrayLike, noise_sd: float, rng: np.random.Generator) -> Floats:
    """Return x plus Gaussian noise with sd `noise_sd` times x's sd: with x the future maximum
    drawdown, a positive control that the pipeline must detect."""
    a = np.asarray(x, dtype="float64")
    if np.isnan(a).any():
        raise DataError("noisy_copy input contains NaN")
    return np.asarray(a + rng.normal(0.0, noise_sd * a.std(), len(a)), dtype="float64")


def random_walk(n: int, rng: np.random.Generator) -> Floats:
    """Return a Gaussian random walk of n rows: a negative control with no link to anything."""
    return np.asarray(np.cumsum(rng.normal(size=n)), dtype="float64")
