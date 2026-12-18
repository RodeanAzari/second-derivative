"""Level calculator: the chance the S&P 500 closes at or beyond a level by a date, and finishes
beyond it on the date (spec/20.7; method fixed in spec/decisions.md 2026-12-18, step 6a).

Two versions, shown side by side as "model against price", never "right against wrong":
- the model: filtered historical simulation. GARCH-standardised daily residuals, demeaned and
  rescaled to unit mean square, drawn in stationary-bootstrap blocks and scaled by a fixed
  daily variance schedule whose totals over 9, 30 and 93 days equal the published mean
  forecasts;
- option-priced (v1): a zero-drift lognormal on the implied indices, which ignores skew and so
  understates how options price large falls.
Levels are percent moves from the last close; dates are the NYSE sessions after the as-of date.
Only closes count: a level touched and recovered within a day is not counted.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import norm

from second_derivative.conventions.calendar import trading_days
from second_derivative.errors import DataError
from second_derivative.portfolio.engine import block_indices

PATHS = 20_000
SEED = 20261218
MEAN_BLOCK_SESSIONS = 21.0
HORIZON_CALENDAR_DAYS = 93
LEVELS_PCT = np.round(np.arange(-25.0, 25.0 + 1e-9, 0.5), 1)
MIN_INCREMENT_SHARE = 0.01
# Broadie, Glasserman and Kou (1997): a daily-monitored barrier behaves like a continuous one
# moved away from the price by exp(beta sigma sqrt(dt)), beta = -zeta(1/2) / sqrt(2 pi).
BGK_BETA = 0.5826
CALENDAR_YEAR_DAYS = 365.0
OPTION_NOTE = "approximate: ignores skew, so it understates how options price large falls"


@dataclass(frozen=True)
class Surface:
    """Chances (0-1) by level (rows) and session (columns). `finish` is NaN at 0%."""

    method: str  # "model" or "option-priced"
    as_of: date
    levels_pct: np.ndarray
    dates: pd.DatetimeIndex
    touch: np.ndarray
    finish: np.ndarray
    note: str = ""


def sessions_ahead(as_of: date, calendar_days: int = HORIZON_CALENDAR_DAYS) -> pd.DatetimeIndex:
    """Return the NYSE sessions in (as_of, as_of + calendar_days]."""
    days = trading_days(as_of + timedelta(days=1), as_of + timedelta(days=calendar_days))
    return pd.DatetimeIndex(days).as_unit("s")


def variance_schedule(
    windows: Mapping[int, tuple[int, float]], trading_days_per_year: int
) -> np.ndarray:
    """Return the daily variance for each session up to the longest window.

    `windows`: calendar days -> (sessions n in the window, annualised mean variance V). The
    schedule's sum over the first n sessions equals V n / trading_days_per_year for each
    window; a segment below `MIN_INCREMENT_SHARE` of the previous segment's daily variance is
    floored there (so the longest totals can exceed their forecast in that case only).
    """
    if not windows:
        raise DataError("no window forecasts for the variance schedule")
    out: list[float] = []
    done_sessions, done_total, prev_daily = 0, 0.0, None
    for days in sorted(windows):
        n, variance = windows[days]
        if n <= done_sessions:
            raise DataError(f"window {days}: {n} sessions, not more than the window before")
        if not (np.isfinite(variance) and variance > 0.0):
            raise DataError(f"window {days}: variance must be positive")
        total = variance * n / trading_days_per_year
        daily = (total - done_total) / (n - done_sessions)
        if prev_daily is not None:
            daily = max(daily, MIN_INCREMENT_SHARE * prev_daily)
        out += [daily] * (n - done_sessions)
        done_sessions, done_total, prev_daily = n, float(np.sum(out)), daily
    return np.array(out)


def standardised_residuals(returns: pd.Series, conditional_variance: pd.Series) -> np.ndarray:
    """Return return / conditional volatility for every day, demeaned and rescaled to a mean
    square of 1 (zero drift; unit variance)."""
    joined = pd.concat([returns.rename("r"), conditional_variance.rename("v")], axis=1).dropna()
    if (joined["v"] <= 0.0).any():
        raise DataError("conditional variance must be positive")
    if len(joined) < 500:
        raise DataError("need at least 500 days of residuals")
    z = joined["r"].to_numpy() / np.sqrt(joined["v"].to_numpy())
    z = z - z.mean()
    out: np.ndarray = z / np.sqrt(np.mean(z**2))
    return out


def model_log_paths(
    residuals: np.ndarray, schedule: np.ndarray, rng: np.random.Generator, paths: int = PATHS
) -> np.ndarray:
    """Return cumulative log returns from the last close, shape (paths, sessions)."""
    idx = block_indices(len(residuals), paths, len(schedule), MEAN_BLOCK_SESSIONS, rng)
    out: np.ndarray = np.cumsum(np.sqrt(schedule)[None, :] * residuals[idx], axis=1)
    return out


def _log_levels(levels_pct: np.ndarray) -> np.ndarray:
    if (levels_pct <= -100.0).any():
        raise DataError("levels must be above -100%")
    out: np.ndarray = np.log1p(levels_pct / 100.0)
    return out


def surface_from_paths(
    log_paths: np.ndarray, levels_pct: np.ndarray, as_of: date, dates: pd.DatetimeIndex
) -> Surface:
    """Return the model surface: touch = share of paths whose close reached the level on any
    session up to the date; finish = share beyond it on the date."""
    n_paths, n_days = log_paths.shape
    if n_days != len(dates):
        raise DataError("one path column per date")
    logs = _log_levels(levels_pct)
    below, above = levels_pct < 0, levels_pct > 0
    touch = np.ones((len(levels_pct), n_days))
    finish = np.full((len(levels_pct), n_days), np.nan)
    low = np.sort(np.minimum.accumulate(log_paths, axis=1), axis=0)
    high = np.sort(np.maximum.accumulate(log_paths, axis=1), axis=0)
    end = np.sort(log_paths, axis=0)
    for t in range(n_days):
        # Share <= level (below the close) and share >= level (above).
        touch[below, t] = np.searchsorted(low[:, t], logs[below], side="right") / n_paths
        touch[above, t] = 1.0 - np.searchsorted(high[:, t], logs[above], side="left") / n_paths
        finish[below, t] = np.searchsorted(end[:, t], logs[below], side="right") / n_paths
        finish[above, t] = 1.0 - np.searchsorted(end[:, t], logs[above], side="left") / n_paths
    return Surface("model", as_of, levels_pct, dates, touch, finish)


def model_surface(
    returns: pd.Series,
    conditional_variance: pd.Series,
    windows: Mapping[int, tuple[int, float]],
    as_of: date,
    trading_days_per_year: int,
    rng: np.random.Generator,
    paths: int = PATHS,
) -> Surface:
    """Return the model surface as of `as_of` from returns and GARCH variances on or before it."""
    cut = pd.Timestamp(as_of)
    residuals = standardised_residuals(
        returns[returns.index <= cut], conditional_variance[conditional_variance.index <= cut]
    )
    dates = sessions_ahead(as_of)
    schedule = variance_schedule(windows, trading_days_per_year)
    if len(schedule) != len(dates):
        raise DataError(f"schedule covers {len(schedule)} sessions, the horizon {len(dates)}")
    log_paths = model_log_paths(residuals, schedule, rng, paths)
    return surface_from_paths(log_paths, LEVELS_PCT, as_of, dates)


def implied_total_variance(
    implied_pct: Mapping[int, float], calendar_days: np.ndarray
) -> np.ndarray:
    """Return total implied variance to each horizon (calendar days): sigma^2 T / 365, linear in
    T between the windows' points and flat in sigma before the first."""
    points = sorted(implied_pct)
    t = np.array(points, dtype="float64")
    w = np.array([(implied_pct[d] / 100.0) ** 2 * d / CALENDAR_YEAR_DAYS for d in points])
    days = np.asarray(calendar_days, dtype="float64")
    out: np.ndarray = np.interp(days, t, w)
    first = days < t[0]
    out[first] = (implied_pct[points[0]] / 100.0) ** 2 * days[first] / CALENDAR_YEAR_DAYS
    return out


def option_surface(
    implied_pct: Mapping[int, float], as_of: date, stand_in: bool = False
) -> Surface:
    """Return the option-priced surface: zero-drift lognormal, touch on daily closes by the
    reflection formula with the Broadie-Glasserman-Kou correction (v1; ignores skew)."""
    dates = sessions_ahead(as_of)
    cal_days = np.array([(d.date() - as_of).days for d in dates], dtype="float64")
    total = implied_total_variance(implied_pct, cal_days)
    sd = np.sqrt(total)[None, :]
    daily_sd = np.sqrt(total / np.arange(1, len(dates) + 1))[None, :]
    logs = _log_levels(LEVELS_PCT)[:, None]
    below, above = (LEVELS_PCT < 0)[:, None], (LEVELS_PCT > 0)[:, None]
    finish = np.where(below, norm.cdf(logs / sd), np.where(above, norm.sf(logs / sd), np.nan))
    barrier = np.abs(logs) + BGK_BETA * daily_sd
    reflected = np.minimum(1.0, 2.0 * norm.sf(barrier / sd))
    # Finishing beyond a level is touching it; the correction overshoots that in the far tail.
    touch = np.where(below | above, np.maximum(reflected, np.nan_to_num(finish)), 1.0)
    note = OPTION_NOTE + ("; the 30-day VIX stands in for a missing index" if stand_in else "")
    return Surface("option-priced", as_of, LEVELS_PCT, dates, touch, finish, note)


def lookup(surface: Surface, level_pct: float, on: date) -> tuple[float, float]:
    """Return (touch, finish) at a level and date, interpolated linearly between grid levels;
    the date must be a session on the surface."""
    if not LEVELS_PCT[0] <= level_pct <= LEVELS_PCT[-1]:
        raise DataError(f"level {level_pct}% outside {LEVELS_PCT[0]}% to {LEVELS_PCT[-1]}%")
    stamp = pd.Timestamp(on)
    if stamp not in surface.dates:
        raise DataError(f"{on} is not a session within {HORIZON_CALENDAR_DAYS} days")
    col = surface.dates.get_loc(stamp)
    touch = float(np.interp(level_pct, surface.levels_pct, surface.touch[:, col]))
    side = surface.levels_pct < 0 if level_pct < 0 else surface.levels_pct > 0
    levels, values = surface.levels_pct[side], surface.finish[side, col]
    inside = levels.min() <= level_pct <= levels.max()
    finish = float(np.interp(level_pct, levels, values)) if inside and level_pct else math.nan
    return touch, finish


GRID_LEVELS_PCT = (-10.0, -7.0, -5.0, -3.0, 3.0, 5.0, 7.0)
GRID_CALENDAR_DAYS = (9, 30, 93)
CLOSING_NOTE = "Closing prices only: a level touched and recovered within one day is not counted."
PRICE_NOTE = (
    "The option-priced chance is not a second opinion about the future: it is a price, and "
    "prices for falls include a premium, so it usually sits above the model's chance for "
    "levels below the market. Model against price, not right against wrong."
)


def last_session_within(surface: Surface, calendar_days: int) -> date:
    """Return the last session on the surface within `calendar_days` of its as-of date."""
    limit = pd.Timestamp(surface.as_of + timedelta(days=calendar_days))
    inside = surface.dates[surface.dates <= limit]
    if inside.empty:
        raise DataError(f"no session within {calendar_days} days")
    return inside[-1].date()


def grid_lines(model: Surface, option: Surface) -> list[str]:
    """Return the standard grid: touch and finish chances by level and date, both versions."""
    head = "level    " + "  ".join(
        f"{f'by {last_session_within(model, d)}':>27}" for d in GRID_CALENDAR_DAYS
    )
    lines = [
        "Chance the S&P 500 closes at or beyond the level (touch / finish on the date), "
        "model | option-priced:",
        head,
    ]
    for level in GRID_LEVELS_PCT:
        cells = []
        for d in GRID_CALENDAR_DAYS:
            on = last_session_within(model, d)
            mt, mf = lookup(model, level, on)
            ot, of = lookup(option, level, on)
            cells.append(f"{mt:4.0%}/{mf:4.0%} | {ot:4.0%}/{of:4.0%}")
        lines.append(f"{level:+5.1f}%   " + "  ".join(f"{c:>27}" for c in cells))
    lines += [f"Option-priced: {option.note}.", CLOSING_NOTE, PRICE_NOTE]
    return lines


def level_lines(model: Surface, option: Surface, level_pct: float, on: date) -> list[str]:
    """Return the calculator's answer for one level and date, both versions."""
    mt, mf = lookup(model, level_pct, on)
    ot, of = lookup(option, level_pct, on)
    return [
        f"Level {level_pct:+.1f}% by {on}: model touch {mt:.1%}, finish {mf:.1%}; "
        f"option-priced touch {ot:.1%}, finish {of:.1%}",
    ]
