"""Volatility forecasts as of a date: inputs, the walk-forward fit, the likely range and the
selection of the published rung (spec/20.3-20.5; design in spec/decisions.md 2026-12-18).

Every input row is built from data known at its own as-of date (18:00 New York): returns and
targets from the S&P 500 closes, the implied input from FRED's VIX (VXO before 1990), weekly
inputs carried from their grid Friday, scheduled events as known. The walk-forward refits each
January 1 on rows whose target window ended before it; the fit made on 2000-01-01 is the frozen
fit used for live readings. `predict` is the one function that turns fits and inputs into
forecasts, for the walk-forward and for `sd vol --as-of` alike (CLAUDE.md §2 rule 6).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import structlog

from second_derivative.conventions.calendar import asof_cutoff
from second_derivative.errors import DataError, ValidationError
from second_derivative.store.asof import asof
from second_derivative.validation.tests import diebold_mariano
from second_derivative.volatility import evaluate as ev
from second_derivative.volatility import models as vm
from second_derivative.volatility import realised as rv
from second_derivative.volatility.config import VolatilityConfig

log = structlog.get_logger()

CLOSE_SERIES = "yahoo:^GSPC:close"
VIX_SERIES = "fred:VIXCLS"
VXO_SERIES = "fred:VXOCLS"
VIX_START = pd.Timestamp("1990-01-02")
EVENT_SERIES = ("events:cpi", "events:payrolls", "events:fomc")
IMPLIED_MAX_AGE_DAYS = 5
WEEKLY_MAX_AGE_DAYS = 10
# Nothing after this date is used before phase 4 (CLAUDE.md §2 rule 3).
TRAINING_END = date(1999, 12, 31)
FROZEN_REFIT_YEAR = 2000
FIRST_REFIT_YEAR_REALISED = 1940
FIRST_REFIT_YEAR_IMPLIED = 1990
SELECTION_START = pd.Timestamp("1990-01-01")
REALISED_ONLY = ("vol_rw", "vol_ewma", "vol_garch", "vol_har")
UNFITTED = ("vol_rw", "vol_ewma", "vol_garch")
LADDER = ("vol_rw", "vol_ewma", "vol_garch", "vol_implied", "vol_har", "vol_har_iv")
BRANCHES = ("vol_har_iv_mood", "vol_har_iv_x")
NEVER_PUBLISHED = ("vol_rw", "vol_ewma", "vol_garch")
DM_HORIZON_SESSIONS = {9: 6, 30: 21, 93: 64}
BEATS_P = 0.10
RANGE_QUANTILES = (0.10, 0.90)
RANGE_MIN_YEARS = 2
WEEKLY_COLUMNS = ("crs", "crs_slope_13w", "regime_stressed", "mood")


# ---- inputs ------------------------------------------------------------------------------


def _latest(frame: pd.DataFrame) -> tuple[pd.Timestamp, float] | None:
    if frame.empty:
        return None
    return pd.Timestamp(frame.index[-1]), float(frame["value"].iloc[-1])


def implied_known(con: duckdb.DuckDBPyConnection, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return the implied volatility (index points) known at each date's cutoff.

    VIX when its latest known value is from 1990-01-02 on, else VXO (`proxy` True). NaN when
    the latest known value is more than `IMPLIED_MAX_AGE_DAYS` older than the date.
    """
    values, proxies = [], []
    for stamp in dates:
        day = stamp.date()
        got = _latest(asof(con, VIX_SERIES, day))
        proxy = False
        if got is None or got[0] < VIX_START:
            got = _latest(asof(con, VXO_SERIES, day))
            proxy = True
        if got is None or (stamp - got[0]).days > IMPLIED_MAX_AGE_DAYS:
            values.append(np.nan)
        else:
            values.append(got[1])
        proxies.append(proxy)
    return pd.DataFrame({"implied_pct": values, "proxy": proxies}, index=dates)


def events_known(con: duckdb.DuckDBPyConnection, data_end: date) -> pd.DataFrame:
    """Return every scheduled event day known by `data_end` with its first publication time."""
    frames = []
    for series in EVENT_SERIES:
        rows = asof(con, series, data_end)
        frames.append(
            pd.DataFrame({"day": pd.DatetimeIndex(rows.index), "known": rows["first_available_at"]})
        )
    return pd.concat(frames, ignore_index=True)


def event_counts(events: pd.DataFrame, dates: pd.DatetimeIndex, calendar_days: int) -> np.ndarray:
    """Return, per date A, the events in (A, A + calendar_days] already known at A's cutoff."""
    day = pd.DatetimeIndex(events["day"]).as_unit("s").to_numpy()
    known = pd.DatetimeIndex(events["known"]).tz_convert("America/New_York")
    out = np.zeros(len(dates), dtype="float64")
    for i, stamp in enumerate(dates):
        cutoff = pd.Timestamp(asof_cutoff(stamp.date()))
        lo = np.datetime64(stamp.as_unit("s"))
        hi = np.datetime64((stamp + pd.Timedelta(days=calendar_days)).as_unit("s"))
        out[i] = float(np.sum((day > lo) & (day <= hi) & (known <= cutoff)))
    return out


def carry_weekly(weekly: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return each date's latest weekly row on or before it; NaN when more than
    `WEEKLY_MAX_AGE_DAYS` old or before the first week."""
    weeks = pd.DatetimeIndex(weekly.index).as_unit("s")
    pos = weeks.searchsorted(dates, side="right") - 1
    rows = weekly.to_numpy(dtype="float64")[np.maximum(pos, 0)]
    age = (dates - weeks[np.maximum(pos, 0)]).days.to_numpy()
    rows[(pos < 0) | (age > WEEKLY_MAX_AGE_DAYS)] = np.nan
    return pd.DataFrame(rows, index=dates, columns=weekly.columns)


def weekly_frame(crs: pd.Series, regime_states: pd.Series, mood: pd.Series) -> pd.DataFrame:
    """Return the weekly inputs: Correction Risk (0-100), its 13-week change, stressed regime
    (1 in Decline or Capitulation, 0 in another state, NaN before the first state) and mood,
    on every week that has Correction Risk or mood."""
    index = (
        pd.DatetimeIndex(crs.index).as_unit("s").union(pd.DatetimeIndex(mood.index).as_unit("s"))
    )
    states = regime_states.set_axis(pd.DatetimeIndex(regime_states.index).as_unit("s"))
    states = states.reindex(index)
    stressed = np.where(
        states.isna(), np.nan, states.isin(["decline", "capitulation"]).astype("float64")
    )
    crs_values = (
        crs.set_axis(pd.DatetimeIndex(crs.index).as_unit("s")).reindex(index).astype("float64")
    )
    return pd.DataFrame(
        {
            "crs": crs_values,
            "crs_slope_13w": crs_values - crs_values.shift(13),
            "regime_stressed": stressed,
            "mood": mood.set_axis(pd.DatetimeIndex(mood.index).as_unit("s"))
            .reindex(index)
            .astype("float64"),
        },
        index=index,
    )


@dataclass(frozen=True)
class Inputs:
    """Data known at `data_end`, from which each row's own as-of inputs are taken."""

    data_end: date
    returns: pd.Series  # daily log returns on sessions
    implied: pd.DataFrame  # by date: implied_pct, proxy
    weekly: pd.DataFrame  # by grid Friday: WEEKLY_COLUMNS
    events: pd.DataFrame  # day, known


def features(
    inputs: Inputs, dates: pd.DatetimeIndex, calendar_days: int, cfg: VolatilityConfig
) -> pd.DataFrame:
    """Return the regression features (config.FEATURES) at each as-of date; NaN where unknown."""
    har = vm.har_features(
        inputs.returns,
        floor_share=cfg.har_floor_share,
        trading_days_per_year=cfg.trading_days_per_year,
    )
    sessions = rv.last_session_on_or_before(dates)
    frame = har.reindex(sessions).set_axis(dates)
    implied = inputs.implied["implied_pct"].reindex(dates)
    frame["log_implied_var"] = np.log((implied.to_numpy() / 100.0) ** 2)
    weekly = carry_weekly(inputs.weekly, dates)
    frame["fear"] = (50.0 - weekly["mood"]) / 50.0
    frame["crs_above_normal"] = (weekly["crs"] - 50.0) / 50.0
    frame["crs_slope_13w"] = weekly["crs_slope_13w"] / 50.0
    frame["regime_stressed"] = weekly["regime_stressed"]
    frame["events_in_window"] = event_counts(inputs.events, dates, calendar_days)
    return frame


# ---- fits and forecasts ------------------------------------------------------------------


def _squared(returns: pd.Series) -> pd.Series:
    return pd.Series(np.square(returns.to_numpy()), index=returns.index, name="variance")


@dataclass(frozen=True)
class Range:
    """Tercile cut-offs of log median forecasts and the log-error quantiles in each tercile."""

    cuts: tuple[float, float]
    low: tuple[float, float, float]
    high: tuple[float, float, float]


@dataclass(frozen=True)
class YearFit:
    """Everything fitted on one January 1 (`refit`), used for that year's forecasts."""

    refit: date
    garch: vm.GarchFit
    rungs: Mapping[tuple[str, int], vm.FittedRung]
    ranges: Mapping[tuple[str, int], Range] = field(default_factory=dict)


def _range_bounds(rng: Range, log_median: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tercile = np.searchsorted(np.array(rng.cuts), log_median, side="right")
    low = np.array(rng.low)[tercile]
    high = np.array(rng.high)[tercile]
    return np.exp(log_median + low), np.exp(log_median + high)


def predict(
    fit: YearFit,
    inputs: Inputs,
    dates: pd.DatetimeIndex,
    cfg: VolatilityConfig,
) -> dict[int, pd.DataFrame]:
    """Return, per window, each model's forecast at each date (annualised variance).

    Columns `<model>:median`, `<model>:mean` and, when the fit has a range, `<model>:low` and
    `<model>:high` (the 80% range). The unfitted rungs and GARCH give one forecast, used as both
    median and mean. NaN where an input is unknown.
    """
    dates = pd.DatetimeIndex(dates).as_unit("s")
    year = cfg.trading_days_per_year
    c2c = _squared(inputs.returns)
    ewma = vm.ewma_variance(
        inputs.returns, lam=cfg.ewma_lambda, seed_sessions=cfg.ewma_seed_sessions
    )
    sessions = rv.last_session_on_or_before(dates)
    out: dict[int, pd.DataFrame] = {}
    for days in cfg.windows_calendar_days:
        cols: dict[str, np.ndarray] = {}
        single = {
            "vol_rw": rv.window_variance(
                c2c, dates, days, side="trailing", trading_days_per_year=year
            ),
            "vol_ewma": year * ewma.reindex(sessions).set_axis(dates),
            "vol_garch": vm.garch_window_variance(
                inputs.returns, fit.garch, dates, days, trading_days_per_year=year
            ),
        }
        for name, values in single.items():
            cols[f"{name}:median"] = cols[f"{name}:mean"] = values.to_numpy(dtype="float64")
        frame = features(inputs, dates, days, cfg)
        for rung in cfg.rungs:
            fitted = fit.rungs.get((rung.id, days))
            if fitted is None:
                continue
            log_var = vm.predict_log_variance(fitted, frame)
            cols[f"{rung.id}:median"] = vm.median_variance(log_var).to_numpy()
            cols[f"{rung.id}:mean"] = vm.mean_variance(log_var, fitted.residual_variance).to_numpy()
        for model in [c.split(":")[0] for c in cols if c.endswith(":median")]:
            rng = fit.ranges.get((model, days))
            if rng is None:
                continue
            low, high = _range_bounds(rng, np.log(cols[f"{model}:median"]))
            cols[f"{model}:low"], cols[f"{model}:high"] = low, high
        out[days] = pd.DataFrame(cols, index=dates)
    return out


def _fit_range(log_error: np.ndarray, log_median: np.ndarray) -> Range:
    cuts = np.quantile(log_median, [1 / 3, 2 / 3])
    tercile = np.searchsorted(cuts, log_median, side="right")
    low, high = [], []
    for t in range(3):
        errors = log_error[tercile == t]
        lo, hi = np.quantile(errors, RANGE_QUANTILES)
        low.append(float(lo))
        high.append(float(hi))
    return Range(
        cuts=(float(cuts[0]), float(cuts[1])),
        low=(low[0], low[1], low[2]),
        high=(high[0], high[1], high[2]),
    )


def _first_refit_year(model: str) -> int:
    return FIRST_REFIT_YEAR_REALISED if model in REALISED_ONLY else FIRST_REFIT_YEAR_IMPLIED


@dataclass(frozen=True)
class WalkForward:
    """Out-of-sample forecasts per window (rows: sessions; `target` and model columns) and the
    fit made on each January 1, the last of which (2000) is the frozen fit."""

    forecasts: Mapping[int, pd.DataFrame]
    fits: Mapping[int, YearFit]


def window_targets(
    returns: pd.Series, sessions: pd.DatetimeIndex, cfg: VolatilityConfig
) -> dict[int, pd.Series]:
    """Return, per window, the realised close-to-close variance over the window after each
    session (annualised; NaN where the window passes the last return)."""
    c2c = _squared(returns)
    return {
        d: rv.window_variance(c2c, sessions, d, side="forward",
                              trading_days_per_year=cfg.trading_days_per_year)
        for d in cfg.windows_calendar_days
    }  # fmt: skip


def walk_forward(
    inputs: Inputs,
    cfg: VolatilityConfig,
    sessions: pd.DatetimeIndex,
    first_year: int = FIRST_REFIT_YEAR_REALISED,
    last_year: int = FROZEN_REFIT_YEAR,
) -> WalkForward:
    """Return the expanding walk-forward from `first_year` to `last_year` (both refit years).

    `sessions`: the as-of dates to forecast (every NYSE session). Training rows for a refit on
    January 1 of Y: sessions whose target window ended before that day. Targets come from
    `inputs.returns`, which must end by `inputs.data_end`.
    """
    targets = window_targets(inputs.returns, sessions, cfg)
    panels = {d: features(inputs, sessions, d, cfg) for d in cfg.windows_calendar_days}
    log_target = {d: np.log(t) for d, t in targets.items()}
    done: dict[int, list[pd.DataFrame]] = {d: [] for d in cfg.windows_calendar_days}
    fits: dict[int, YearFit] = {}
    for refit_year in range(first_year, last_year + 1):
        refit = pd.Timestamp(refit_year, 1, 1)
        garch = vm.fit_garch(inputs.returns[inputs.returns.index < refit])
        rungs: dict[tuple[str, int], vm.FittedRung] = {}
        ranges: dict[tuple[str, int], Range] = {}
        for days in cfg.windows_calendar_days:
            ended = sessions + pd.Timedelta(days=days) < refit
            for rung in cfg.rungs:
                if refit_year < _first_refit_year(rung.id):
                    continue
                rows = panels[days].loc[ended]
                rungs[(rung.id, days)] = vm.fit_rung(rung, rows, log_target[days][ended])
            past = pd.concat(done[days]) if done[days] else None
            if past is None:
                continue
            past = past.loc[pd.DatetimeIndex(past.index) + pd.Timedelta(days=days) < refit]
            for model in [c.split(":")[0] for c in past.columns if c.endswith(":median")]:
                if refit_year < _first_refit_year(model) + RANGE_MIN_YEARS:
                    continue
                pair = past[[f"{model}:median", "target"]].dropna()
                ranges[(model, days)] = _fit_range(
                    np.log(pair["target"].to_numpy() / pair[f"{model}:median"].to_numpy()),
                    np.log(pair[f"{model}:median"].to_numpy()),
                )
        fit = YearFit(refit=refit.date(), garch=garch, rungs=rungs, ranges=ranges)
        fits[refit_year] = fit
        in_year = sessions[(sessions >= refit) & (sessions < pd.Timestamp(refit_year + 1, 1, 1))]
        if in_year.empty:
            continue
        year_end = pd.Timestamp(refit_year + 1, 1, 1)
        known = replace(inputs, returns=inputs.returns[inputs.returns.index < year_end])
        for days, frame in predict(fit, known, in_year, cfg).items():
            frame["target"] = targets[days].reindex(in_year).to_numpy()
            done[days].append(frame)
        log.info("vol_walk_forward_year", year=refit_year)
    forecasts = {d: pd.concat(v) if v else pd.DataFrame() for d, v in done.items()}
    return WalkForward(forecasts=forecasts, fits=fits)


# ---- selection ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """One Diebold-Mariano comparison on QLIKE of mean forecasts: does `upper` beat `lower`?"""

    upper: str
    lower: str
    mean_qlike_upper: float
    mean_qlike_lower: float
    p_upper_better: float

    @property
    def beats(self) -> bool:
        """Return True when the one-sided p-value is below `BEATS_P`."""
        return self.p_upper_better < BEATS_P


@dataclass(frozen=True)
class Selection:
    """The published rung for one window and the comparisons that chose it."""

    calendar_days: int
    published: str
    candidate: str | None
    comparisons: tuple[Comparison, ...]
    n_rows: int
    adds_nothing: bool  # True when vol_implied is published (spec/20.3 rule 3)


def common_rows(frame: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Return the selection rows: from 1990 on, where every model and the target are known."""
    cols = [f"{m}:mean" for m in models] + ["target"]
    rows = frame.loc[frame.index >= SELECTION_START, cols].dropna()
    if rows.empty:
        raise ValidationError("no rows where every model and the target are known")
    return rows


def compare(rows: pd.DataFrame, upper: str, lower: str, horizon: int) -> Comparison:
    """Return the Diebold-Mariano comparison of two models' daily QLIKE on `rows`."""
    loss_u = ev.qlike(rows["target"].to_numpy(), rows[f"{upper}:mean"].to_numpy())
    loss_l = ev.qlike(rows["target"].to_numpy(), rows[f"{lower}:mean"].to_numpy())
    dm = diebold_mariano(loss_u, loss_l, horizon)
    return Comparison(upper, lower, float(loss_u.mean()), float(loss_l.mean()), dm.p_a_better)


def select(frame: pd.DataFrame, calendar_days: int) -> Selection:
    """Return the published rung for one window under the pre-registered rule (module doc;
    spec/decisions.md 2026-12-18)."""
    horizon = DM_HORIZON_SESSIONS[calendar_days]
    rows = common_rows(frame, (*LADDER, *BRANCHES))
    chain = [compare(rows, LADDER[i], LADDER[i - 1], horizon) for i in range(1, len(LADDER))]
    branches = [compare(rows, b, "vol_har_iv", horizon) for b in BRANCHES]
    winners = [c for c in branches if c.beats]
    candidate: str | None
    if winners:
        candidate = min(winners, key=lambda c: c.mean_qlike_upper).upper
    else:
        beaten = [c.upper for c in chain if c.beats]
        candidate = beaten[-1] if beaten else None
    comparisons = [*chain, *branches]
    published = "vol_implied"
    if candidate is not None and candidate not in (*NEVER_PUBLISHED, "vol_implied"):
        check = compare(rows, candidate, "vol_implied", horizon)
        comparisons.append(check)
        if check.beats:
            published = candidate
    return Selection(
        calendar_days=calendar_days,
        published=published,
        candidate=candidate,
        comparisons=tuple(comparisons),
        n_rows=len(rows),
        adds_nothing=published == "vol_implied",
    )


def load_inputs(
    con: duckdb.DuckDBPyConnection,
    data_end: date,
    weekly: pd.DataFrame,
    implied_dates: pd.DatetimeIndex,
) -> Inputs:
    """Return the inputs known at `data_end`: returns from the closes, the implied input at
    each of `implied_dates` (each as known on its own date), the weekly frame and the events."""
    closes = asof(con, CLOSE_SERIES, data_end)["value"]
    if closes.empty:
        raise DataError(f"{CLOSE_SERIES}: nothing known by {data_end}")
    returns = rv.log_returns(closes)
    return Inputs(
        data_end=data_end,
        returns=returns,
        implied=implied_known(con, implied_dates),
        weekly=weekly,
        events=events_known(con, data_end),
    )


def weekly_from_cache(
    con: duckdb.DuckDBPyConnection, score_cache: Path, mood_grid: list[date]
) -> pd.DataFrame:
    """Return the weekly inputs (`weekly_frame`) from the cached weekly score outputs (each
    week as known that week, 1950-1999) and market mood on `mood_grid`, each as known on its
    own grid date. The regime machine runs on the cached Correction Risk, Bottoming and
    Rebound outputs and the S&P 500 trend, as `sd regime` does."""
    from second_derivative.backtest import baselines as bl
    from second_derivative.backtest import regime_report as rgr
    from second_derivative.backtest.baselines import Target
    from second_derivative.backtest.composite_report import Run
    from second_derivative.indicators.compute import weekly_values
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.scores import regime as rg
    from second_derivative.scores.composite import Member
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.scores.readout import load_outputs

    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)

    def cached(score: Target) -> Run:
        ids = cfg.display(score).members
        members = tuple(Member(i, specs[i].category, int(specs[i].feeds[score])) for i in ids)
        return load_outputs(score_cache / f"{score}.parquet", members)

    crs, bts, rbs = cached("correction_risk"), cached("bottoming"), cached("rebound")
    spx_vs_ma = weekly_values(con, specs["spx_trend"], bl.grid())
    inputs = rgr.regime_inputs(
        crs,
        bts,
        rbs,
        spx_vs_ma.set_axis(pd.DatetimeIndex(spx_vs_ma.index)),
        cfg.display("correction_risk").min_rank_weeks,
    )
    states = rg.states(inputs, rg.load_regime())
    mood = weekly_values(con, specs["market_mood"], mood_grid)
    return weekly_frame(crs.score, states, mood.set_axis(pd.DatetimeIndex(mood.index)))


def mood_only_weekly(con: duckdb.DuckDBPyConnection, weeks: list[date]) -> pd.DataFrame:
    """Return weekly inputs for live readings after 1999: market mood on `weeks`, each as known
    on its own grid date; Correction Risk and the regime are not cached after 1999 (NaN)."""
    from second_derivative.indicators.compute import weekly_values
    from second_derivative.indicators.registry import load_indicators

    mood = weekly_values(con, load_indicators()["market_mood"], weeks)
    empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([]).as_unit("s"))
    return weekly_frame(empty, empty.astype(object), mood.set_axis(pd.DatetimeIndex(mood.index)))
