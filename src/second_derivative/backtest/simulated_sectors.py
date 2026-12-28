"""The sector indicators on simulated markets (repair 2 for the sector cards,
spec/decisions.md 2026-12-24).

A path is one of `backtest.simulated`: real to 1949, then whole days redrawn. This module adds
what the sector indicators read besides daily returns (average firm size, book-to-market,
returns without dividends, gold), moved with the path's prices, and reads each indicator as the
pipeline would read that market: the project's own functions, at the real publication times.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import duckdb
import numpy as np
import pandas as pd

from second_derivative.backtest import features as ft
from second_derivative.backtest import sector_features as sf
from second_derivative.backtest import sector_scorecards as ss
from second_derivative.backtest import simulated as sm
from second_derivative.backtest.simulated import Floats, Ints, MarketPath, RealMarket
from second_derivative.backtest.window import TRAINING, Window
from second_derivative.errors import DataError
from second_derivative.indicators.compute import input_refs
from second_derivative.indicators.custom import (
    _positions_back,
    _take,
    bsadf_stats,
    relative_return,
)
from second_derivative.indicators.registry import (
    Data,
    apply_transform,
    input_series,
    series_key,
)
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.indicators.transforms import align
from second_derivative.sectors import history as hist
from second_derivative.sectors import inputs as si
from second_derivative.sectors.registry import FRENCH_49, SectorConfig
from second_derivative.store.asof import asof

GOLD = "worldbank:gold"
LEVEL, MARKET = "sector:total_return", "sector:market"
MONTH_IN_PROGRESS = "bsadf"  # its newest point is the month so far, so it changes every day
How = Literal["by_period", "month_in_progress", "gold"]


def reads_sector_prices(spec: IndicatorSpec) -> bool:
    """Return True if the indicator is built from the industry files the labels come from."""
    return any(r.provider == "sector" for r in input_refs(spec))


# --- Real data ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class SectorMarket:
    """The real sector data behind the paths, to the window's grid end. Frames have the 49
    industries as columns. Per pool day and industry, `paid`: that day's dividends as a fraction
    of the price (its month's, spread evenly over the month's days). `real_price`: log
    ex-dividend price at the end of each of `months`, from the pool days. `gold_step`: the day's
    log change of a gold price drawn through the middle of each month's average."""

    market: RealMarket
    firms: pd.DataFrame
    size: pd.DataFrame
    be_me: pd.DataFrame
    with_div: pd.DataFrame
    without_div: pd.DataFrame
    gold: pd.Series
    months: pd.DatetimeIndex
    month_of_day: Ints
    paid: Floats
    real_price: Floats
    gold_step: Floats


def _month_ends(month_of_day: Ints) -> Ints:
    return np.flatnonzero(np.r_[month_of_day[1:] != month_of_day[:-1], True])


def _gold_steps(gold: pd.Series, days: pd.DatetimeIndex) -> Floats:
    """Return each day's log change of gold: monthly averages placed mid-month and joined by
    straight lines, flat before the first and after the last."""
    middle = pd.DatetimeIndex(gold.index) + pd.Timedelta(days=15)
    level = np.interp(
        days.as_unit("ns").asi8.astype("float64"),
        middle.as_unit("ns").asi8.astype("float64"),
        np.log(gold.to_numpy(dtype="float64")),
    )
    return np.asarray(np.r_[0.0, np.diff(level)], dtype="float64")


def _gold_month_mean(steps: Floats, month_of_day: Ints) -> Floats:
    level = pd.Series(np.exp(np.cumsum(steps)))
    return np.asarray(level.groupby(month_of_day).mean(), dtype="float64")


def load_sector_market(
    con: duckdb.DuckDBPyConnection, market: RealMarket, window: Window = TRAINING
) -> SectorMarket:
    """Return the sector data of the drawable days, as known on `ss.LABEL_DATE` and cut at the
    window's grid end (nothing later is kept)."""
    end = pd.Timestamp(window.grid_end)
    names = tuple(str(c) for c in market.panel.columns)
    if set(names) != set(FRENCH_49):
        raise DataError("the industry panel does not hold the 49 French industries")

    def frame(dataset: str) -> pd.DataFrame:
        return pd.DataFrame(
            {i: si._plain(con, f"{dataset}:{i}", ss.LABEL_DATE) for i in names}
        ).loc[:end]

    firms, size, with_div, without_div = (
        frame(d) for d in (si.FIRMS, si.SIZE, si.VW_MONTHLY, si.EX_DIV_MONTHLY)
    )
    be_me = frame(si.BE_ME).dropna(how="all")
    gold = asof(con, GOLD, ss.LABEL_DATE)["value"].loc[:end]
    gold.index = pd.DatetimeIndex(gold.index)
    days = market.days[market.first : market.first + market.pool]
    month_of_day, months = pd.factorize(sm._month(days))
    yields = (with_div - without_div).reindex(months).fillna(0.0).to_numpy(dtype="float64")
    paid = yields / 100.0 / np.bincount(month_of_day)[:, None]
    paid = paid[month_of_day]
    logs = np.nan_to_num(np.log1p(market.r_ind / 100.0 - paid))
    return SectorMarket(
        market, firms, size, be_me, with_div, without_div, gold,
        pd.DatetimeIndex(months), np.asarray(month_of_day, dtype="int64"), paid,
        np.cumsum(logs, axis=0)[_month_ends(month_of_day)], _gold_steps(gold, days),
    )  # fmt: skip


# --- A path -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SectorPath:
    """What the sector indicators read on one path; frames as in the store, returns in percent."""

    daily: pd.DataFrame
    factors: pd.DataFrame
    firms: pd.DataFrame
    size: pd.DataFrame
    be_me: pd.DataFrame
    with_div: pd.DataFrame
    without_div: pd.DataFrame
    gold: pd.Series


def draw_sectors(data: SectorMarket, path: MarketPath) -> SectorPath:
    """Return the path's sector data. The ex-dividend price of an industry follows its drawn
    days less their own dividends; `scale` is that price over the real one at a month's end (1
    before 1950). Firm counts, book equity and dividends in dollars stay real, so firm size moves
    with the scale, and book-to-market and the dividend yield against it."""
    out, source = sm.industry_draws(path)
    daily, factors = sm.french_frames(path, out)
    logs = np.nan_to_num(np.log1p(out / 100.0 - np.take_along_axis(data.paid, source, axis=0)))
    price = np.cumsum(logs, axis=0)[_month_ends(data.month_of_day)]
    at_end = pd.DataFrame(
        np.exp(price - data.real_price), index=data.months, columns=data.size.columns
    )
    at_start = at_end.shift(1).fillna(1.0)

    def on(scale: pd.DataFrame, like: pd.DataFrame) -> Floats:
        return scale.reindex(like.index).fillna(1.0).to_numpy(dtype="float64")

    before, after = on(at_start, data.without_div), on(at_end, data.without_div)
    price_return = 100.0 * ((1.0 + data.without_div / 100.0) * (after / before) - 1.0)
    steps = data.gold_step[path.drawn[: data.market.pool]]
    ratio = pd.Series(
        _gold_month_mean(steps, data.month_of_day)
        / _gold_month_mean(data.gold_step, data.month_of_day),
        index=data.months,
    )
    return SectorPath(
        daily=daily, factors=factors, firms=data.firms,
        size=data.size * on(at_start, data.size),
        be_me=data.be_me * (1.0 / on(at_start, data.be_me)),
        with_div=price_return + (data.with_div - data.without_div) / before,
        without_div=price_return,
        gold=data.gold * ratio.reindex(data.gold.index).fillna(1.0),
    )  # fmt: skip


def path_levels(
    p: SectorPath, sectors: Sequence[SectorConfig]
) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Return the market's total-return index and each sector's."""
    market = hist.total_return_index(hist.market_returns(p.factors[sm.MKT], p.factors[sm.RF]))
    return market, {
        c.id: si.level_from(*(f[list(c.industries)] for f in (p.daily, p.firms, p.size)))
        for c in sectors
    }


def sector_input(p: SectorPath, series: str, cfg: SectorConfig) -> pd.Series:
    """Return a monthly or annual `sector` series on the path (`sectors.inputs`)."""
    if series == "relative_value":
        return si.price_to_book_vs_market(p.firms, p.size, p.be_me, cfg.industries)
    if series == "dividend_yield":
        return si.dividend_yield_vs_market(
            p.with_div, p.without_div, p.firms, p.size, cfg.industries
        )
    if series == "net_issuance":
        return si.net_issuance_vs_market(p.without_div, p.firms, p.size, cfg.industries)
    if series == "firm_share":
        return si.firm_share(p.firms, cfg.industries)
    if series == "market_value_share":
        return si.market_value_share(p.firms, p.size, cfg.industries)
    raise DataError(f"sector:{series}: no path for it")


# --- Reading an indicator on a path -------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    """When the pipeline reads one indicator x sector: `at` = per week, the position in
    `periods` of the newest value public that week (-1: none, or stale). `periods` are the
    transform's dates, or for `month_in_progress` and `gold` the sector's days; every path must
    have the same ones. `gold_at`: per week, the newest gold month public."""

    spec: IndicatorSpec
    sector: SectorConfig
    how: How
    periods: pd.DatetimeIndex
    at: Ints
    gold_at: Ints | None = None


def _path_data(
    p: SectorPath, spec: IndicatorSpec, cfg: SectorConfig, level: pd.Series, market: pd.Series
) -> dict[str, Data]:
    known: dict[str, Data] = {LEVEL: level, MARKET: market, GOLD: p.gold}
    return {
        (k := series_key(r)): known[k] if k in known else sector_input(p, r.series, cfg)
        for r in input_refs(spec)
    }


def _full(spec: IndicatorSpec, data: Mapping[str, Data]) -> pd.Series:
    return apply_transform(spec.transform, input_series(spec, data), data).dropna()


def plan_reading(
    con: duckdb.DuckDBPyConnection,
    spec: IndicatorSpec,
    cfg: SectorConfig,
    p: SectorPath,
    level: pd.Series,
    market: pd.Series,
    grid: list[date],
    seen: dict[object, Any],
) -> Reading:
    """Return when the pipeline reads the indicator, from the real publication times. `p` (with
    its `level` and `market`) is any path: only its dates are used. `seen` (empty at first) keeps
    publication times and positions between calls with the same grid."""
    refs = input_refs(spec)
    others = {series_key(r) for r in refs if r.provider != "sector"}
    fn = getattr(spec.transform, "function", "")
    how: How = "by_period"
    if fn == MONTH_IN_PROGRESS:
        how = "month_in_progress"
    elif others == {GOLD} and fn == relative_return.__name__:
        how = "gold"
    elif others:
        raise DataError(f"{spec.id}: no rule for its other inputs {sorted(others)}")
    periods = pd.DatetimeIndex(
        _full(spec, _path_data(p, spec, cfg, level, market)).index
        if how == "by_period"
        else level.index
    )
    known = ss.LABEL_DATE
    series = [r for r in refs if r.provider == "sector"]
    # Only the sector's own index comes from its industries alone; the rest reads all 49.
    of = {r.series: (r.series, cfg.id if series_key(r) == LEVEL else "all") for r in series}
    for r in series:
        if of[r.series] not in seen:
            seen[of[r.series]] = sf._availability(con, r, cfg, known)
    if ("fresh", cfg.id, spec.max_staleness_days) not in seen:
        first = si.freshness_frame(con, cfg, known)["first_available_at"]
        seen["fresh", cfg.id, spec.max_staleness_days] = ft.fresh_from(
            first, grid, spec.max_staleness_days
        )
    dates = periods.as_unit("ns").asi8.tobytes()
    key = (tuple(r.series for r in series), cfg.id, spec.max_staleness_days, dates)
    if key not in seen:
        place = pd.Series(np.arange(len(periods), dtype="float64"), index=periods)
        avail = [seen[of[r.series]] for r in series]
        fresh = seen["fresh", cfg.id, spec.max_staleness_days]
        seen[key] = ft.read_weekly(spec, place, avail, grid, fresh)[0]
    at = seen[key]
    gold_at = None
    if how == "gold":
        months = pd.Series(np.arange(len(p.gold), dtype="float64"), index=p.gold.index)
        when = asof(con, GOLD, known)["first_available_at"]
        every = np.ones(len(grid), dtype=bool)
        newest = ft.read_weekly(spec, months, [when], grid, every)[0]
        gold_at = np.nan_to_num(newest, nan=-1.0).astype("int64")
    return Reading(spec, cfg, how, periods, np.nan_to_num(at, nan=-1.0).astype("int64"), gold_at)


@dataclass(frozen=True)
class SectorFeature:
    """`value`, `pct` and `tested` on the weeks asked for, as `features.WeeklyFeature`'s."""

    value: Floats
    pct: Floats
    tested: Floats


def _long_enough(periods: pd.DatetimeIndex, first: int, months: int) -> np.ndarray:
    return np.asarray(periods >= periods[first] + pd.DateOffset(months=months))


def read_path(
    r: Reading, p: SectorPath, level: pd.Series, market: pd.Series, weeks: Ints
) -> SectorFeature:
    """Return the indicator on the path as known on the grid weeks at positions `weeks`."""
    at = r.at[weeks]
    if r.how != "by_period" and r.spec.resting_value is not None:
        raise DataError(f"{r.spec.id}: no rule for a resting value read {r.how}")
    if r.how == "month_in_progress":
        return _read_bsadf(r, level, market, at)
    if r.how == "gold":
        if r.gold_at is None:
            raise DataError(f"{r.spec.id}: planned without gold")
        return _read_gold(r, level, p.gold, at, r.gold_at[weeks])
    full = _full(r.spec, _path_data(p, r.spec, r.sector, level, market))
    if not pd.DatetimeIndex(full.index).equals(r.periods):
        raise DataError(f"{r.spec.id} ({r.sector.id}): a path has other dates than planned")
    v = full.to_numpy(dtype="float64")
    known = at >= 0
    value = np.where(known, v[np.clip(at, 0, None)], np.nan)
    long = _long_enough(r.periods, 0, r.spec.min_history_months)
    pct = sm._rank_at(v, at, value, known & long[np.clip(at, 0, None)])
    if r.spec.resting_value is None:
        return SectorFeature(value, pct, pct)
    # Ranked among every week so far, as the pipeline does, not only the weeks asked for.
    every = pd.Series(np.where(r.at >= 0, v[np.clip(r.at, 0, None)], np.nan))
    ranked = ft.resting_rank(every, r.spec.resting_value).to_numpy()[weeks]
    return SectorFeature(value, pct, np.where(np.isnan(pct), np.nan, ranked))


def _read_bsadf(r: Reading, level: pd.Series, market: pd.Series, at: Ints) -> SectorFeature:
    """`custom.bsadf` read in mid-month: the completed months, then the month so far as its
    newest point."""
    if not pd.DatetimeIndex(level.index).equals(r.periods):
        raise DataError(f"{r.spec.id} ({r.sector.id}): a path has other dates than planned")
    params = getattr(r.spec.transform, "params", {})
    min_n, max_n = int(params["min_months"]), int(params["max_months"])
    rel = np.log(level.to_numpy(dtype="float64") / align(market, r.periods).to_numpy())
    if np.isnan(rel).any():
        raise DataError(f"{r.spec.id} ({r.sector.id}): a day without a market level")
    month = r.periods.year.to_numpy() * 12 + r.periods.month.to_numpy()
    ends = np.flatnonzero(np.r_[month[1:] != month[:-1], True])
    done = bsadf_stats(rel[ends], min_n, max_n)
    value, pct = np.full(len(at), np.nan), np.full(len(at), np.nan)
    c = np.searchsorted(ends, at)  # months completed before the week's own
    rows = np.flatnonzero((at >= 0) & (c >= max_n))
    if len(rows) == 0:
        return SectorFeature(value, pct, pct)
    window = rel[ends][c[rows][:, None] + np.arange(-max_n, 0)]
    value[rows] = _last_bsadf(np.column_stack([window, rel[at[rows]]]), min_n)
    # The history starts with its first value: a finished month, or the first one so far.
    start = np.where(c[rows] > max_n, r.periods[ends[max_n]], r.periods[at[rows]])
    long = r.periods[at[rows]] >= pd.DatetimeIndex(start) + pd.DateOffset(
        months=r.spec.min_history_months
    )
    for i in rows[long]:
        past = done[max_n : c[i]]
        equal = np.count_nonzero(past == value[i]) + 1
        pct[i] = 100.0 * (np.count_nonzero(past < value[i]) + 0.5 * equal) / (len(past) + 1)
    return SectorFeature(value, pct, pct)


def _last_bsadf(z: Floats, min_n: int) -> Floats:
    """Return `custom.bsadf_stats` at the last point of each row of z, whose windows hold `min_n`
    changes up to all of them."""
    lag, dz = z[:, :-1], np.diff(z, axis=1)

    def sums(v: Floats) -> Floats:  # over the last n changes, n = min_n ...
        return np.asarray(np.cumsum(v[:, ::-1], axis=1)[:, min_n - 1 :], dtype="float64")

    n = np.arange(min_n, z.shape[1], dtype="float64")
    s_lag, s_dz = sums(lag), sums(dz)
    sxx_c = sums(lag * lag) - s_lag * s_lag / n
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (sums(lag * dz) - s_lag * s_dz / n) / sxx_c
        a = (s_dz - b * s_lag) / n
        rss = np.maximum(sums(dz * dz) - a * s_dz - b * sums(lag * dz), 0.0)
        t_stat = b / np.sqrt(rss / (n - 2.0) / sxx_c)
    return np.asarray(np.nanmax(np.where(np.isfinite(t_stat), t_stat, np.nan), axis=1))


def _read_gold(
    r: Reading, level: pd.Series, gold: pd.Series, at: Ints, gold_at: Ints
) -> SectorFeature:
    """`custom.relative_return` of the sector over gold, with the gold months public each week:
    later days of its history then hold the newest month known, as in the pipeline."""
    if not pd.DatetimeIndex(level.index).equals(r.periods):
        raise DataError(f"{r.spec.id} ({r.sector.id}): a path has other dates than planned")
    months = int(getattr(r.spec.transform, "params", {})["months"])
    x, g = level.to_numpy(dtype="float64"), gold.to_numpy(dtype="float64")
    back = _positions_back(r.periods, months)
    own = x / _take(x, back) - 1.0
    now = pd.DatetimeIndex(gold.index).searchsorted(r.periods, side="right") - 1
    then = np.where(back >= 0, now[np.clip(back, 0, None)], -1)
    usable = np.flatnonzero((then >= 0) & (back >= 0))
    value, pct = np.full(len(at), np.nan), np.full(len(at), np.nan)
    if len(usable) == 0:
        raise DataError(f"{r.spec.id}: no value on this path")
    first = int(usable[0])
    long = _long_enough(r.periods, first, r.spec.min_history_months)
    known = first + np.arange(len(x) - first)
    settled = own[known] - (g[now[known]] / g[then[known]] - 1.0)
    for i in np.flatnonzero((at >= first) & (gold_at >= 0)):
        v = settled[: at[i] - first + 1].copy()
        late = first + int(np.searchsorted(now[first : at[i] + 1], gold_at[i], side="right"))
        days = np.arange(late, at[i] + 1)  # days of months whose gold is not public yet
        newest = np.minimum(then[days], gold_at[i])
        v[late - first :] = own[days] - (g[gold_at[i]] / g[newest] - 1.0)
        value[i] = v[-1]
        if long[at[i]]:
            equal = np.count_nonzero(v == v[-1])
            pct[i] = 100.0 * (np.count_nonzero(v < v[-1]) + 0.5 * equal) / len(v)
    return SectorFeature(value, pct, pct)
