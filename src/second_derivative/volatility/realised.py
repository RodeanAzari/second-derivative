"""Realised variance of the S&P 500: the target and the realised inputs (spec/20.2).

Daily variances are dated by the NYSE session they belong to: a close-to-close log return by
the later close, a range-based estimate by its own day. A window of `calendar_days` around an
as-of date A is the set of NYSE sessions in (A, A + days] (forward: the target) or
(A - days, A] (trailing: an input). Its annualised variance is
`(trading_days_per_year / n) x sum of the daily variances`, n = sessions in the window.

So the target at A uses only returns dated after A (the first is from A's close, or the last
close before A if A is not a session, to the next), and a trailing input only days on or
before A. A window not wholly covered by the data is unknown (NaN), never shortened.
"""

import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field

from second_derivative.conventions.calendar import trading_days
from second_derivative.errors import ConfigError, DataError

DEFAULT_PATH = Path("config/volatility.yaml")
# 2 ln 2 - 1, Garman and Klass (1980).
_GK_CLOSE_WEIGHT = 2.0 * math.log(2.0) - 1.0

Side = Literal["forward", "trailing"]


class VolatilityConfig(BaseModel):
    """`config/volatility.yaml`: windows, annualisation and the start of range-based inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    windows_calendar_days: tuple[int, ...] = Field(min_length=1)
    trading_days_per_year: int = Field(gt=0)
    range_inputs_from: date

    @pydantic.field_validator("windows_calendar_days")
    @classmethod
    def _positive_unique(cls, days: tuple[int, ...]) -> tuple[int, ...]:
        if any(d < 1 for d in days) or len(set(days)) != len(days):
            raise ValueError("windows must be distinct positive numbers of calendar days")
        return days


def load_volatility_config(path: Path = DEFAULT_PATH) -> VolatilityConfig:
    """Return the validated volatility settings; `ConfigError` naming the file and the reason."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return VolatilityConfig.model_validate(raw)
    except (OSError, yaml.YAMLError, pydantic.ValidationError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _sessions(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(trading_days(start.date(), end.date())).as_unit("s")


def _check_daily(series: pd.Series, name: str) -> pd.Series:
    """Return `series` on a seconds index after checking it covers every session in its span."""
    if series.empty:
        raise DataError(f"{name}: no data")
    index = pd.DatetimeIndex(series.index).as_unit("s")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise DataError(f"{name}: dates must be increasing and unique")
    values = series.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise DataError(f"{name}: missing or non-finite values")
    expected = _sessions(index[0], index[-1])
    if not index.equals(expected):
        extra = index.difference(expected)
        missing = expected.difference(index)
        raise DataError(
            f"{name}: must hold every NYSE session in its span and no other day "
            f"({len(missing)} sessions missing, first {list(missing[:3].date)}; "
            f"{len(extra)} other days, first {list(extra[:3].date)})"
        )
    return pd.Series(values, index=index, name=series.name)


def log_returns(closes: pd.Series) -> pd.Series:
    """Return daily close-to-close log returns, dated by the later close.

    `closes`: index levels on every NYSE session of their span (no gaps), all positive.
    The first session has no return.
    """
    checked = _check_daily(closes, "closes")
    if (checked <= 0.0).any():
        raise DataError("closes: levels must be positive")
    levels = np.log(checked.to_numpy())
    return pd.Series(np.diff(levels), index=checked.index[1:], name="log_return")


def close_to_close_variance(closes: pd.Series) -> pd.Series:
    """Return each session's squared log return (daily variance, not annualised)."""
    returns = log_returns(closes)
    return pd.Series(np.square(returns.to_numpy()), index=returns.index, name="variance")


def _checked_ohlc(ohlc: pd.DataFrame, from_date: date) -> pd.DataFrame:
    missing = {"open", "high", "low", "close"} - set(ohlc.columns)
    if missing:
        raise DataError(f"ohlc: columns missing: {sorted(missing)}")
    dated = ohlc.set_axis(pd.DatetimeIndex(ohlc.index).as_unit("s"))
    frame = dated.loc[dated.index >= pd.Timestamp(from_date), ["open", "high", "low", "close"]]
    columns = {c: _check_daily(frame[c], f"ohlc {c}") for c in frame.columns}
    checked = pd.DataFrame(columns)
    if (checked <= 0.0).any().any():
        raise DataError("ohlc: prices must be positive")
    inside = (
        (checked["low"] <= checked["open"])
        & (checked["open"] <= checked["high"])
        & (checked["low"] <= checked["close"])
        & (checked["close"] <= checked["high"])
    )
    if not inside.all():
        bad = checked.index[~inside]
        raise DataError(
            f"ohlc: open or close outside the day's low-high range on {len(bad)} days, "
            f"first {[ts.date() for ts in bad[:3]]}"
        )
    return checked


def parkinson_variance(ohlc: pd.DataFrame, from_date: date) -> pd.Series:
    """Return Parkinson's (1980) daily variance, `ln(high / low)^2 / (4 ln 2)`, not annualised.

    Sessions from `from_date` (the first day the high and low are the index's own range) on; columns
    `open`, `high`, `low`, `close` on every session. An input only, never the target (spec/20.2).
    """
    frame = _checked_ohlc(ohlc, from_date)
    log_range = np.log(frame["high"].to_numpy() / frame["low"].to_numpy())
    variance = np.square(log_range) / (4.0 * math.log(2.0))
    return pd.Series(variance, index=frame.index, name="variance")


def garman_klass_variance(ohlc: pd.DataFrame, from_date: date) -> pd.Series:
    """Return Garman and Klass's (1980) daily variance, not annualised.

    `0.5 ln(high / low)^2 - (2 ln 2 - 1) ln(close / open)^2`, the open-to-close estimator (the
    overnight move is not in it). Never negative, since |ln(close / open)| <= ln(high / low).
    Same inputs and use as `parkinson_variance`.
    """
    frame = _checked_ohlc(ohlc, from_date)
    log_range = np.log(frame["high"].to_numpy() / frame["low"].to_numpy())
    log_body = np.log(frame["close"].to_numpy() / frame["open"].to_numpy())
    variance = 0.5 * np.square(log_range) - _GK_CLOSE_WEIGHT * np.square(log_body)
    return pd.Series(variance, index=frame.index, name="variance")


def window_variance(
    daily_variance: pd.Series,
    as_of_dates: Sequence[date] | pd.DatetimeIndex,
    calendar_days: int,
    *,
    side: Side,
    trading_days_per_year: int,
) -> pd.Series:
    """Return the annualised variance over each as-of date's window (a fraction: 0.04 = 20% vol).

    `side="forward"`: sessions in (A, A + calendar_days], the target of spec/20.2.
    `side="trailing"`: sessions in (A - calendar_days, A], known at A's close.
    `daily_variance` must cover every session of its span (from `close_to_close_variance`,
    `parkinson_variance` or `garman_klass_variance`). NaN where the window is not wholly inside
    that span. Indexed by the as-of dates.
    """
    if calendar_days < 1:
        raise ValueError("calendar_days must be at least 1")
    daily = _check_daily(daily_variance, "daily variance")
    if (daily < 0.0).any():
        raise DataError("daily variance: values must not be negative")
    as_of = pd.DatetimeIndex(list(as_of_dates)).as_unit("s")
    if as_of.empty:
        return pd.Series(dtype="float64", index=as_of, name="variance")
    offset = pd.Timedelta(days=calendar_days)
    if side == "forward":
        lo, hi = as_of, as_of + offset
    else:
        lo, hi = as_of - offset, as_of
    # Sessions in (lo, hi] from the calendar (n) and from the data (must be all of them).
    calendar = _sessions(min(lo.min(), daily.index[0]), max(hi.max(), daily.index[-1]))
    n_sessions = calendar.searchsorted(hi, side="right") - calendar.searchsorted(lo, side="right")
    first = daily.index.searchsorted(lo, side="right")
    last = daily.index.searchsorted(hi, side="right")
    cumulative = np.concatenate([[0.0], np.cumsum(daily.to_numpy())])
    total = cumulative[last] - cumulative[first]
    covered = (last - first == n_sessions) & (n_sessions > 0)
    variance = np.where(covered, trading_days_per_year * total / np.maximum(n_sessions, 1), np.nan)
    return pd.Series(variance, index=as_of, name="variance")


def volatility_pct(variance: pd.Series) -> pd.Series:
    """Return annualised volatility in percent (20.0 = 20%) from annualised variance."""
    return pd.Series(
        100.0 * np.sqrt(variance.to_numpy(dtype="float64")),
        index=variance.index,
        name="volatility_pct",
    )
