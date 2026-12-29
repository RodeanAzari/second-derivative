"""Simulated markets with nothing to forecast, for indicators made from the same prices as the
label (repair 2, spec/decisions.md 2026-12-23).

A path keeps the real data to 1949 and redraws 1950 onwards on the real S&P 500 calendar: whole
days (S&P 500, Nasdaq, volume, industries, factors) in blocks of 21 days on average, drawn from
1950-1999 only. The project's own transforms and label functions then run on the path, so an
AUC on it shows what the indicator scores when returns cannot be predicted. On a holdout window
(2026-12-24) the real data run to its first scored year and the days from there are redrawn from
the window's own.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from second_derivative.backtest import features as ft
from second_derivative.backtest import labels as lb
from second_derivative.backtest.baselines import HORIZON_MONTHS, grid
from second_derivative.backtest.scorecards import NEAR_HIGH
from second_derivative.backtest.window import TRAINING, Window
from second_derivative.errors import DataError
from second_derivative.indicators.compute import input_refs, load_input
from second_derivative.indicators.registry import (
    Data,
    apply_transform,
    input_series,
    series_key,
)
from second_derivative.indicators.schema import IndicatorSpec, SeriesRef
from second_derivative.store.asof import asof

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Kind = Literal["bootstrap", "garch"]

FIRST_DAY = pd.Timestamp("1950-01-01")  # days before this stay real in training
MEAN_BLOCK_DAYS = 21
# GJR-GARCH(1,1) of the check beside the bootstrap (research prototype, 2026-12-23): shock,
# extra weight of negative shocks, persistence.
GARCH = (0.04, 0.07, 0.915)

PANEL_KEY = "french:49_Industry_Portfolios_daily:*"
MKT, RF = ("french:F-F_Research_Data_Factors_daily:Mkt-RF",
           "french:F-F_Research_Data_Factors_daily:RF")  # fmt: skip
SPX, VOLUME, OPEN = "prices:^GSPC", "prices:^GSPC:volume", "prices:^GSPC:open"
SHILLER = ("shiller:cape", "shiller:price")
MARGIN = "finra:margin_debt"
SCALED = (*SHILLER, MARGIN)  # real series that move one for one with the path's price
OPEN_FROM = pd.Timestamp("1972-01-01")  # the S&P 500's stored opens are not real ones before
# Made from stock prices, but no path can be built for them: they, and the readers of option
# prices (`no_paths`), keep the surrogate p, and passing a hurdle on it alone stops the run
# (`simulated_run.check_not_simulated`).
NOT_SIMULATED = {
    "complexity_timing": "one path takes 40 s",
    "cay": "the share holdings inside household wealth are not stored",
}
VIX = "fred:VIXCLS"
VIX_OPTIONAL = "vol_touch_prob"  # has its own fallback for the years without the VIX
PRICE_SCORES = frozenset({"correction_risk", "bear_risk", "bottoming", "rebound"})


def _is_simulated(key: str) -> bool:
    return key in (SPX, VOLUME, OPEN, *SCALED) or reads_industries(key)


def reads_industries(key: str) -> bool:
    """Return True for the French daily returns (industries, market, risk-free rate)."""
    return key in (MKT, RF) or key.startswith(PANEL_KEY[:-1])


def needs_simulation(spec: IndicatorSpec) -> bool:
    """Return True if the indicator reads a market price that paths redraw."""
    return any(_is_simulated(series_key(r)) for r in input_refs(spec))


def no_paths(spec: IndicatorSpec) -> str | None:
    """Return why an indicator made from stock or option prices has no simulated markets, None
    if it has them or needs none."""
    if spec.id in NOT_SIMULATED:
        return NOT_SIMULATED[spec.id]
    options = any(k == VIX or k.startswith("cboe:") for k in map(series_key, input_refs(spec)))
    if options and spec.id != VIX_OPTIONAL:
        return "a real option price does not fit a simulated market"
    return None


def first_redrawn(window: Window) -> pd.Timestamp:
    """Return the day from which `window`'s paths are redrawn."""
    return pd.Timestamp(window.first_test_year, 1, 1) if window.frozen_fit else FIRST_DAY


@dataclass(frozen=True)
class RealMarket:
    """The real data paths are drawn from. `days`: S&P 500 trading days to the label date;
    `first`: position of the first redrawn day; `pool`: number of days that can be drawn (from
    `first` to the window's grid end or the last industry return known). `volume_before`,
    `nasdaq_before`: the real days before the first redrawn one. Per drawable day: log returns of
    the S&P 500 and the Nasdaq (NaN before it exists), log open over the previous close (a day
    before `OPEN_FROM` has that of the later day with the closest S&P 500 return), log volume
    change (NaN on a day without volume; the next day's is over both), and percent returns of the
    industries (NaN where missing), Mkt-RF and RF, French-only days compounded in."""

    days: pd.DatetimeIndex
    first: int
    pool: int
    close: Floats
    open_: Floats
    volume_before: pd.Series
    volume_first: float
    nasdaq_before: pd.Series
    nasdaq_days: pd.DatetimeIndex
    nasdaq_first: float
    r_spx: Floats
    r_ndx: Floats
    r_open: Floats
    r_volume: Floats
    r_ind: Floats
    r_mkt: Floats
    r_rf: Floats
    panel: pd.DataFrame  # real industries, all French days
    factors: pd.DataFrame  # Mkt-RF and RF, all French days
    month_mean: pd.Series  # real monthly mean close, by month start
    month_last: pd.Series  # real last close of the month, by month start
    feature_end: pd.Timestamp


def _series(con: duckdb.DuckDBPyConnection, sid: str, as_of: date) -> pd.Series:
    s = asof(con, sid, as_of)["value"]
    if s.empty:
        raise DataError(f"{sid}: no data as of {as_of}")
    s.index = pd.DatetimeIndex(s.index).as_unit("ns")
    return s


def _onto_days(x: pd.DataFrame, days: pd.DatetimeIndex) -> Floats:
    """Return percent returns on `days`, rows between two of them compounded into the later one
    (NaN only where every row is missing)."""
    pos = np.asarray(days.searchsorted(pd.DatetimeIndex(x.index)))
    kept = pos < len(days)
    logs = pd.DataFrame(np.log1p(x.to_numpy(dtype="float64")[kept] / 100.0))
    logs.index = pd.Index(pos[kept])
    total = logs.groupby(level=0).sum(min_count=1)
    logs_on = total.reindex(range(len(days))).to_numpy(dtype="float64")
    return np.asarray(100.0 * np.expm1(logs_on), dtype="float64")


def _real_opens(r_open: Floats, r_spx: Floats, real: NDArray[np.bool_]) -> Floats:
    """Return `r_open` with each day outside `real` given that of the `real` day whose S&P 500
    return is closest."""
    if not real.any():
        raise DataError("no day with a real S&P 500 open can be drawn")
    days = np.flatnonzero(real)
    days = days[np.argsort(r_spx[days], kind="stable")]
    have = r_spx[days]
    at = np.searchsorted(have, r_spx)
    low, high = np.clip(at - 1, 0, None), np.clip(at, None, len(have) - 1)
    nearest = np.where(r_spx - have[low] <= have[high] - r_spx, low, high)
    return np.where(real, r_open, r_open[days[nearest]])


def load_market(
    con: duckdb.DuckDBPyConnection, window: Window = TRAINING, french_as_of: date | None = None
) -> RealMarket:
    """Return the real data for paths over `window` (features to its grid end, labels to its
    label date). Only days before the window's grid end are ever drawn. `french_as_of`: the
    industry and market returns are those known on this date (default: the label date)."""
    end = window.grid_end
    known = french_as_of or window.label_as_of
    label_spx = _series(con, "yahoo:^GSPC:close", window.label_as_of)
    days = pd.DatetimeIndex(label_spx.index)
    first = int(days.searchsorted(first_redrawn(window)))
    close = _series(con, "yahoo:^GSPC:close", end).to_numpy(dtype="float64")
    # French files come out about 75 days late: read them on the label date, or the last days of
    # the pool would have no industries. Only days to the grid end are kept.
    panel = load_input(con, SeriesRef(provider="french", series=PANEL_KEY[7:]), known)
    if not isinstance(panel, pd.DataFrame):
        raise DataError("the industry panel is not a panel")
    panel = panel.loc[: pd.Timestamp(end)]
    factors = pd.DataFrame({k: _series(con, k, known) for k in (MKT, RF)})
    factors = factors.loc[: pd.Timestamp(end)]
    last = min(pd.Timestamp(end), panel.index[-1], factors.index[-1])
    pool = int(days.searchsorted(last, side="right")) - first
    if pool < 1:
        raise DataError(f"no industry return from {first_redrawn(window):%Y-%m-%d} is known")
    drawable = days[first : first + pool]
    since = drawable[0]
    prev = close[first - 1 : first - 1 + pool]
    open_ = _series(con, "yahoo:^GSPC:open", end).reindex(days[: first + pool]).to_numpy()
    volumes = _series(con, "yahoo:^GSPC:volume", end)
    volume = volumes.reindex(drawable).to_numpy(dtype="float64")
    ndx = _series(con, "yahoo:^IXIC:close", end)
    steps = np.r_[np.nan, np.diff(np.log(ndx.to_numpy(dtype="float64")))]
    r_ndx = pd.Series(steps, index=ndx.index).reindex(drawable).to_numpy(dtype="float64")
    nasdaq_days = days[(days >= ndx.index[0]) & (days >= since)]
    if np.isnan(volume[0]) or np.isnan(open_[first:]).any():
        raise DataError("an S&P 500 day has no open, or the first that can be drawn no volume")
    fac = _onto_days(factors[factors.index >= since], drawable)
    if np.isnan(fac).any():
        raise DataError("a day that can be drawn has no market return")
    spx = pd.Series(close, index=days[: len(close)])
    r_spx = np.log(close[first : first + pool] / prev)
    r_open = _real_opens(
        np.log(open_[first:] / prev), r_spx, np.asarray(drawable >= OPEN_FROM, dtype=bool)
    )
    return RealMarket(
        days=days, first=first, pool=pool, close=close, open_=np.asarray(open_, dtype="float64"),
        volume_before=volumes[volumes.index < since], volume_first=float(volume[0]),
        nasdaq_before=ndx[ndx.index < since], nasdaq_days=nasdaq_days,
        nasdaq_first=float(ndx.iloc[0]),
        r_spx=r_spx, r_ndx=r_ndx, r_open=r_open,
        r_volume=_volume_changes(volume),
        r_ind=_onto_days(panel[panel.index >= since], drawable), r_mkt=fac[:, 0], r_rf=fac[:, 1],
        panel=panel, factors=factors, month_mean=_month_mean(spx), month_last=_month_last(spx),
        feature_end=pd.Timestamp(end),
    )  # fmt: skip


def _volume_changes(volume: Floats) -> Floats:
    """Return log volume changes (0 on the first day): NaN on a day without volume, and the next
    day's over the whole gap."""
    logs = pd.Series(np.log(volume))
    changes = logs - logs.ffill().shift(1)
    changes.iloc[0] = 0.0
    return changes.to_numpy(dtype="float64")


def _month_mean(close: pd.Series) -> pd.Series:
    return close.groupby(_month(close.index)).mean()


def _month_last(close: pd.Series) -> pd.Series:
    return close.groupby(_month(close.index)).last()


def _month(dates: pd.Index) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(dates).to_period("M").to_timestamp()


# --- Drawing a path -----------------------------------------------------------------------------


@dataclass(frozen=True)
class MarketPath:
    """One redrawn market: closes to the label date, and the days drawn (positions in the pool),
    from which the industries are built only when an indicator needs them."""

    real: RealMarket
    spx: pd.Series
    nasdaq: pd.Series
    open_: pd.Series
    volume: pd.Series
    drawn: Ints
    industry_seed: int


def bootstrap_days(n: int, pool: int, mean_block: float, rng: np.random.Generator) -> Ints:
    """Return n day positions in range(pool): a stationary bootstrap (Politis & Romano 1994),
    blocks of geometric length with the given mean, wrapping round at the end of the pool."""
    if n < 1 or pool < 1 or mean_block < 1.0:
        raise DataError("bootstrap_days needs n, pool and mean_block of at least 1")
    new = rng.random(n) < 1.0 / mean_block
    new[0] = True
    start = np.flatnonzero(new)
    block = np.cumsum(new) - 1
    first = rng.integers(0, pool, len(start))
    return np.asarray((first[block] + np.arange(n) - start[block]) % pool, dtype="int64")


def _garch_returns(r: Floats, n: int, rng: np.random.Generator) -> tuple[Floats, Ints]:
    """Return n GJR-GARCH returns with r's mean and variance and innovations resampled from r's
    standardised returns, and the day each innovation came from."""
    a, g, b = GARCH
    sd = np.sqrt(pd.Series(r**2).ewm(halflife=20).mean().shift(1).bfill().to_numpy())
    z = r / sd
    z = (z - z.mean()) / z.std()
    day = rng.integers(0, len(r), n)
    e = z[day]
    var = float(r.var())
    omega = var * (1.0 - a - g / 2.0 - b)
    out, h = np.empty(n), var
    for t in range(n):
        q = e[t] * h**0.5
        out[t] = q
        h = omega + (a + g * (q < 0)) * q * q + b * h
    return out + float(r.mean()), np.asarray(day, dtype="int64")


def draw_path(real: RealMarket, rng: np.random.Generator, kind: Kind = "bootstrap") -> MarketPath:
    """Return a redrawn market."""
    n = len(real.days) - real.first
    if kind == "garch":
        r, drawn = _garch_returns(real.r_spx, n, rng)
    else:
        drawn = bootstrap_days(n, real.pool, MEAN_BLOCK_DAYS, rng)
        r = real.r_spx[drawn]
    return build_path(real, drawn, r, rng)


def build_path(real: RealMarket, drawn: Ints, r: Floats, rng: np.random.Generator) -> MarketPath:
    """Return the market with S&P 500 log returns `r` from the first redrawn day, everything
    else taken from the `drawn` days."""
    k = real.first
    level = np.log(real.close[k - 1]) + np.cumsum(r)
    prev = np.r_[np.log(real.close[k - 1]), level[:-1]]
    close = np.r_[real.close[:k], np.exp(level)]
    open_ = np.r_[real.open_[:k], np.exp(prev + real.r_open[drawn])]
    change = real.r_volume[drawn]
    volume = real.volume_first * np.exp(np.cumsum(np.r_[0.0, np.nan_to_num(change[1:])]))
    # A day drawn without volume has no row, as in the store: a NaN would be read differently.
    traded = pd.Series(volume, index=real.days[k:])[~np.isnan(change)]
    # Nasdaq: the drawn day's return, or before it existed the S&P 500's plus a random residual.
    gap = real.r_ndx - real.r_spx
    known = np.flatnonzero(~np.isnan(gap))
    extra = gap[drawn]
    lost = np.isnan(extra)
    extra[lost] = gap[rng.choice(known, int(lost.sum()))]
    m = len(real.nasdaq_days)
    steps = (r + extra)[len(r) - m :]
    start = real.nasdaq_first
    if len(real.nasdaq_before):
        start = float(real.nasdaq_before.iloc[-1])
    else:
        steps[0] = 0.0  # its first day has a close and no return
    nasdaq = start * np.exp(np.cumsum(steps))
    days = real.days
    return MarketPath(
        real, pd.Series(close, index=days),
        _joined(real.nasdaq_before, pd.Series(nasdaq, index=real.nasdaq_days)),
        pd.Series(open_, index=days),
        _joined(real.volume_before, traded), drawn,
        int(rng.integers(0, 2**63)),
    )  # fmt: skip


def _joined(before: pd.Series, after: pd.Series) -> pd.Series:
    return pd.concat([before, after]) if len(before) else after


def industry_draws(path: MarketPath) -> tuple[Floats, Ints]:
    """Return the path's industry returns (percent, redrawn days x industries) and the pool day
    whose industry each came from: the drawn day, or the day of the residual where the industry
    did not exist on it (that day's market return plus the residual). Missing before the
    industry's real first day."""
    real = path.real
    rng = np.random.default_rng(path.industry_seed)
    days = real.days[real.first : real.first + real.pool]
    drawn = path.drawn[: real.pool]
    market = real.r_mkt + real.r_rf
    out = real.r_ind[drawn]
    source = np.repeat(drawn[:, None], out.shape[1], axis=1)
    real_days = pd.DatetimeIndex(real.panel.index)
    for j, name in enumerate(real.panel.columns):
        start = real_days[int(np.argmax(real.panel[name].notna().to_numpy()))]
        col = real.r_ind[:, j]
        lost = np.flatnonzero(np.isnan(out[:, j]))
        if len(lost):
            known = np.flatnonzero(~np.isnan(col))
            pick = rng.choice(known, len(lost))
            out[lost, j] = market[drawn[lost]] + col[pick] - market[pick]
            source[lost, j] = pick
        out[: int(days.searchsorted(start)), j] = np.nan
    return out, source


def industries(path: MarketPath) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the path's industry returns and (Mkt-RF, RF), percent: real before the first
    redrawn day, drawn after (`industry_draws`)."""
    return french_frames(path, industry_draws(path)[0])


def french_frames(path: MarketPath, out: Floats) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the industry returns `out` of the redrawn days after the real ones before them,
    and (Mkt-RF, RF), percent."""
    real = path.real
    days = real.days[real.first : real.first + real.pool]
    drawn = path.drawn[: real.pool]
    before = np.asarray(pd.DatetimeIndex(real.panel.index) < days[0])
    panel = pd.concat(
        [real.panel[before], pd.DataFrame(out, index=days, columns=real.panel.columns)]
    )
    fac = pd.DataFrame({MKT: real.r_mkt[drawn], RF: real.r_rf[drawn]}, index=days)
    return panel, pd.concat([real.factors[pd.DatetimeIndex(real.factors.index) < days[0]], fac])


# --- Labels on a path ---------------------------------------------------------------------------


def path_labels(path: MarketPath, weeks: pd.DatetimeIndex) -> dict[str, Floats]:
    """Return the four price-based labels on the grid weeks, as `scorecards.score_labels`."""
    spx, ndx = path.spx, path.nasdaq
    at = pd.DatetimeIndex(spx.index).get_indexer(weeks)
    if (at < 0).any():
        raise DataError("a grid week has no S&P 500 close")
    out = {
        "correction_risk": lb.drawdown_label(spx, ndx, lb.CORRECTION, HORIZON_MONTHS),
        "bear_risk": lb.drawdown_label(spx, ndx, lb.BEAR, HORIZON_MONTHS),
        "bottoming": lb.bottoming_label(spx),
        "rebound": lb.rebound_label(spx),
    }
    return {k: v.to_numpy(dtype="float64")[at] for k, v in out.items()}


def path_calm(path: MarketPath, weeks: pd.DatetimeIndex) -> NDArray[np.bool_]:
    """Return the weeks within 5% of the path's 365-day high (`scorecards.common_inputs`)."""
    near = path.spx / path.spx.rolling("365D").max() - 1.0 >= NEAR_HIGH
    return near.reindex(weeks).to_numpy(dtype=bool)


# --- Features on a path -------------------------------------------------------------------------


@dataclass(frozen=True)
class FeaturePlan:
    """How to read one indicator on a path as the pipeline reads it on real data: the real
    inputs that stay (`fixed`), the main input's publication delay in days, and how much later
    than it each other input comes (`late`, only those that do). `real_value` and `real_full`
    are the pipeline's weekly values and the one-pass transform on real data."""

    spec: IndicatorSpec
    keys: tuple[str, ...]
    fixed: Mapping[str, Data]
    lag_days: int
    late: Mapping[str, int]
    real_value: Floats
    real_full: pd.Series


def _lag_days(con: duckdb.DuckDBPyConnection, ref: SeriesRef, last: date) -> int:
    """Return the days from a period to its first publication: one delay for every period of an
    input that paths redraw, the most common one for an input that stays real."""
    lags: list[pd.Series] = []
    for sid in ft._store_ids(con, ref):
        frame = asof(con, sid, last)
        usable = ft._counts_from(frame["first_available_at"])
        lags.append((usable - pd.DatetimeIndex(frame.index)).dt.days)
    counts = pd.concat(lags).value_counts()
    if len(counts) != 1 and _is_simulated(series_key(ref)):
        seen = sorted(counts.index)[:5]
        raise DataError(f"{series_key(ref)}: published after different delays {seen}")
    return int(counts.index[0])


ADDITIVE_LATE = "stock_bond_gap"  # price part minus bond part: a late yield moves the bond part
DIVIDEND_LATE = "sum_of_parts"  # dividend / price plus real earnings growth
SHIFT_LATE = ("industry_runup", "industry_runup_accel")  # firm counts are read at the date only


def plan_feature(
    con: duckdb.DuckDBPyConnection,
    spec: IndicatorSpec,
    weekly_value: Floats,
    window: Window = TRAINING,
) -> FeaturePlan:
    """Return the plan; `weekly_value` is the pipeline's own weekly value on the real data."""
    last = window.grid_end
    refs = [r for r in input_refs(spec) if series_key(r) != VIX]
    if not refs or series_key(input_refs(spec)[0]) == VIX or spec.source.splice is not None:
        raise DataError(f"{spec.id}: cannot be simulated")
    keys = tuple(series_key(r) for r in refs)
    data = {series_key(r): load_input(con, r, last) for r in refs}
    data |= {series_key(r): pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
             for r in input_refs(spec) if series_key(r) == VIX}  # fmt: skip
    lags = {series_key(r): _lag_days(con, r, last) for r in refs}
    main = lags[keys[0]]
    late = {k: v - main for k, v in lags.items() if v > main}
    fn = getattr(spec.transform, "function", "")
    if late and fn not in (ADDITIVE_LATE, DIVIDEND_LATE, *SHIFT_LATE):
        raise DataError(f"{spec.id}: no rule for its later inputs {sorted(late)}")
    full = apply_transform(spec.transform, input_series(spec, data), data).dropna()
    fixed = {k: v for k, v in data.items() if not _is_simulated(k) or k in SCALED}
    return FeaturePlan(spec, keys, fixed, main, late, weekly_value, full)


def _scaled(path: MarketPath, key: str, real: pd.Series) -> pd.Series:
    """Return a monthly series that moves with the price, scaled by the path's over the real
    S&P 500 of its month: the mean close for Shiller's, the last one for margin debt (a month-end
    figure, published in the next month)."""
    if key == MARGIN:
        ratio = _month_last(path.spx) / path.real.month_last
    else:
        ratio = _month_mean(path.spx) / path.real.month_mean
    scale = ratio.dropna().reindex(_month(real.index)).fillna(1.0).to_numpy(dtype="float64")
    return pd.Series(real.to_numpy(dtype="float64") * scale, index=real.index, name=real.name)


def path_inputs(path: MarketPath, plans: Sequence[FeaturePlan]) -> dict[str, Data]:
    """Return every redrawn input the plans need, cut at the feature end."""
    need = {k for p in plans for k in p.keys}
    end = path.real.feature_end
    out: dict[str, Data] = {
        SPX: path.spx.loc[:end], VOLUME: path.volume.loc[:end], OPEN: path.open_.loc[:end],
    }  # fmt: skip
    if any(reads_industries(k) for k in need):
        panel, factors = industries(path)
        out[PANEL_KEY] = panel
        out |= {f"{PANEL_KEY[:-1]}{c}": panel[c].dropna() for c in panel.columns}
        out |= {k: factors[k] for k in (MKT, RF)}
    return out


@dataclass(frozen=True)
class PathFeature:
    """`value`, `pct` as `WeeklyFeature`'s; `tested`: what the tests rank."""

    value: Floats
    pct: Floats
    tested: Floats


def path_feature(
    path: MarketPath, plan: FeaturePlan, inputs: Mapping[str, Data], weeks: pd.DatetimeIndex
) -> PathFeature:
    """Return the indicator on the path as known on each week."""
    spec = plan.spec
    data: dict[str, Data] = dict(plan.fixed)
    data |= {k: inputs[k] for k in plan.keys if k in inputs}
    for k in SCALED:
        if k in plan.keys:
            real = plan.fixed[k]
            if isinstance(real, pd.DataFrame):
                raise DataError(f"{k}: expected one series")
            data[k] = _scaled(path, k, real)

    def full_of(d: Mapping[str, Data]) -> pd.Series:
        return apply_transform(spec.transform, input_series(spec, d), d).dropna()

    full = full_of(data)
    if full.empty:
        raise DataError(f"{spec.id}: no value on this path")
    periods = pd.DatetimeIndex(full.index)
    known = weeks - pd.Timedelta(days=plan.lag_days)
    at = periods.searchsorted(known, side="right") - 1
    fresh = (at >= 0) & np.asarray(
        (known - periods[np.clip(at, 0, None)]).days <= spec.max_staleness_days
    )
    v = full.to_numpy(dtype="float64")
    value = np.where(fresh, v[np.clip(at, 0, None)], np.nan)
    if plan.late:
        value = np.where(fresh, _late_value(plan, data, full_of, value, periods, at, weeks), np.nan)
    long = periods[np.clip(at, 0, None)] >= periods[0] + pd.DateOffset(
        months=spec.min_history_months
    )
    ready = fresh & np.asarray(long)
    pct = _rank_at(v, at, value, ready)
    tested = pct
    if spec.resting_value is not None:
        ranked = ft.resting_rank(pd.Series(value), spec.resting_value).to_numpy()
        tested = np.where(ready, ranked, np.nan)
    return PathFeature(value, pct, tested)


def _late_value(
    plan: FeaturePlan,
    data: Mapping[str, Data],
    full_of: Callable[[Mapping[str, Data]], pd.Series],
    value: Floats,
    periods: pd.DatetimeIndex,
    at: Ints,
    weeks: pd.DatetimeIndex,
) -> Floats:
    """Return each week's newest value with its later inputs as known that week."""
    fn = getattr(plan.spec.transform, "function", "")
    pos = np.clip(at, 0, None)
    if fn in SHIFT_LATE:
        moved = dict(data)
        for k, days in plan.late.items():
            # Date each count by the period the first week that knows it reads, so that period
            # sees exactly what was public. Counts known before the first week stay put.
            x = data[k].copy()
            own = pd.DatetimeIndex(x.index)
            week = weeks.searchsorted(own + pd.Timedelta(days=plan.lag_days + days))
            x = x[week < len(weeks)]
            own, week = own[week < len(weeks)], week[week < len(weeks)]
            x.index = own.where(week == 0, periods[pos[week]])
            moved[k] = x[~x.index.duplicated(keep="last")]
        shifted = full_of(moved).reindex(periods).to_numpy(dtype="float64")
        return np.asarray(shifted[pos], dtype="float64")
    real = plan.real_full.reindex(periods).to_numpy(dtype="float64")[pos]
    if fn == ADDITIVE_LATE:
        return np.asarray(value + (plan.real_value - real), dtype="float64")
    # dividend / price + growth: growth holds no price, so only the dividend part moves
    price, dividend = "shiller:price", "shiller:dividend"
    d = data[dividend]
    known = weeks - pd.Timedelta(days=plan.lag_days + plan.late[dividend])
    ends = pd.DatetimeIndex(d.index).searchsorted(known, side="right") - 1
    paid = np.where(ends >= 0, d.to_numpy(dtype="float64").ravel()[np.clip(ends, 0, None)], np.nan)
    now = data[price].reindex(periods).to_numpy(dtype="float64").ravel()[pos]
    then = plan.fixed[price].reindex(periods).to_numpy(dtype="float64").ravel()[pos]
    return np.asarray(plan.real_value + paid * (1.0 / now - 1.0 / then), dtype="float64")


def _rank_at(v: Floats, at: Ints, value: Floats, ready: NDArray[np.bool_]) -> Floats:
    """Return each week's percentile (0-100) of `value` among itself and v[: at] (newest counts
    as half a tie), NaN where not `ready`."""
    out = np.full(len(at), np.nan)
    rows = np.flatnonzero(ready)
    if len(rows) == 0:
        return out
    q, n = value[rows], np.asarray(at[rows], dtype="int64")
    asked, which = np.unique(q[~np.isnan(q)], return_inverse=True)
    # Code of a value: 2k + 1 if it equals asked[k], 2k if it lies just below asked[k].
    code = np.searchsorted(asked, v) + np.searchsorted(asked, v, side="right")
    limit = np.zeros(len(q), dtype="int64")  # nothing is below or equal to a missing value
    limit[~np.isnan(q)] = 2 * which + 1
    below, upto = np.split(
        _count_below(code, np.r_[n, n], np.r_[limit, np.where(limit > 0, limit + 1, 0)]), 2
    )
    out[rows] = 100.0 * (below + 0.5 * (upto - below + 1)) / (n + 1)
    return out


def _count_below(code: Ints, n: Ints, limit: Ints) -> Ints:
    """Return, for each pair (n, limit), how many of code[:n] are below `limit` (codes and limits
    are at least 0).

    A wavelet matrix: bit by bit from the top, the codes are split into those with a 0 and those
    with a 1, and only the part that agrees with `limit` so far (from `a` to `b`) is followed."""
    a, b = np.zeros(len(n), dtype="int64"), n
    out = np.zeros(len(n), dtype="int64")
    top = int(np.r_[0, code, limit].max())
    for bit in range(top.bit_length() - 1, -1, -1):
        one = (code >> bit) & 1 == 1
        zeros = np.r_[0, np.cumsum(~one)]
        up = (limit >> bit) & 1 == 1
        za, zb = zeros[a], zeros[b]
        out += np.where(up, zb - za, 0)
        a, b = np.where(up, zeros[-1] + a - za, za), np.where(up, zeros[-1] + b - zb, zb)
        code = np.concatenate([code[~one], code[one]])
    return out


def training_weeks(window: Window = TRAINING) -> pd.DatetimeIndex:
    """Return the weekly grid as an index."""
    return pd.DatetimeIndex(grid(window)).as_unit("ns")
