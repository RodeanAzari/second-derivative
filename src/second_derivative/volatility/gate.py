"""The phase-3d gate: tests, grade and level-calculator grading on the pre-2000 walk-forward
(spec/20.5; design fixed in spec/decisions.md 2026-12-18, step 7)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from second_derivative.errors import DataError
from second_derivative.validation import metrics
from second_derivative.validation.bootstrap import pessimistic, stationary_bootstrap
from second_derivative.validation.coverage import coverage
from second_derivative.validation.tests import holm
from second_derivative.volatility import evaluate as ev
from second_derivative.volatility import forecast as fc
from second_derivative.volatility import models as vm
from second_derivative.volatility import realised as rv
from second_derivative.volatility import touch as vt
from second_derivative.volatility.config import VolatilityConfig

GATE_ALPHA = 0.05
BENCHMARKS = ("vol_ewma", "vol_garch")
RANGE_START = pd.Timestamp("1992-01-01")
RANGE_OUTSIDE = 0.20
CV_TOLERANCE = 0.15
Q_FULL_SKILL = 0.10
BOOT_REPS = 2000
SEED = 20261218
HALVES = ((pd.Timestamp("1990-01-01"), pd.Timestamp("1995-01-01")),
          (pd.Timestamp("1995-01-01"), pd.Timestamp("2000-01-01")))  # fmt: skip
MISSES = 20
GRID_LEVELS_PCT = (-10.0, -7.0, -5.0, -3.0, 3.0, 5.0, 7.0)
GRID_CALENDAR_DAYS = (9, 30, 93)
PROB_CLIP = 1e-4


def _common(frame: pd.DataFrame, models: Sequence[str] | None = None) -> pd.DataFrame:
    return fc.common_rows(frame, (*fc.LADDER, *fc.BRANCHES) if models is None else models)


def benchmark_tests(
    forecasts: Mapping[int, pd.DataFrame],
    published: Mapping[int, str],
    models: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return the gate's Diebold-Mariano tests: the published rung against each benchmark, on
    the rows where every model of `models` (default: the whole ladder) and the target exist."""
    rows = []
    for days, frame in forecasts.items():
        common = _common(frame, models)
        for bench in BENCHMARKS:
            c = fc.compare(common, published[days], bench, fc.DM_HORIZON_SESSIONS[days])
            rows.append(
                {
                    "window": days,
                    "published": published[days],
                    "against": bench,
                    "qlike": c.mean_qlike_upper,
                    "qlike_against": c.mean_qlike_lower,
                    "p": c.p_upper_better,
                    "beats": c.beats,
                }
            )
    return pd.DataFrame(rows)


def range_hits(
    frame: pd.DataFrame, model: str, days: int, start: pd.Timestamp = RANGE_START
) -> pd.Series:
    """Return 1 where the realised variance fell outside the model's 80% range, on
    non-overlapping windows from `start` (1992 in training)."""
    cols = [f"{model}:low", f"{model}:high", "target"]
    rows = frame.loc[frame.index >= start, cols].dropna()
    rows = rows.loc[ev.non_overlapping(pd.DatetimeIndex(rows.index), days)]
    outside = (rows["target"] < rows[f"{model}:low"]) | (rows["target"] > rows[f"{model}:high"])
    return outside.astype("int64")


def coverage_tests(
    forecasts: Mapping[int, pd.DataFrame],
    published: Mapping[int, str],
    start: pd.Timestamp = RANGE_START,
) -> pd.DataFrame:
    """Return Kupiec and Christoffersen for each window, Holm-adjusted across all of them."""
    rows = []
    for days, frame in forecasts.items():
        hits = range_hits(frame, published[days], days, start)
        cov = coverage(hits.to_numpy(), RANGE_OUTSIDE)
        share = cov.hits / cov.n
        rows += [
            {"window": days, "test": "Kupiec", "n": cov.n, "outside": share, "p": cov.p_pof},
            {"window": days, "test": "Christoffersen", "n": cov.n, "outside": share,
             "p": cov.p_ind},
        ]  # fmt: skip
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"].to_numpy())
    table["rejects"] = table["p_holm"] <= GATE_ALPHA
    return table


@dataclass(frozen=True)
class Grade:
    """The §10c.8 distribution-forecast grade of one window's published rung."""

    window: int
    outside_share: float
    cv: float
    skill: float
    skill_10: float
    q: float
    s: float
    accuracy: float
    letter: str


def _skill(target: np.ndarray, model: np.ndarray, implied: np.ndarray) -> float:
    return ev.qlike_skill(ev.qlike(target, model), ev.qlike(target, implied))


def grade(
    frame: pd.DataFrame,
    published: str,
    days: int,
    cov: pd.DataFrame,
    periods: Sequence[tuple[pd.Timestamp, pd.Timestamp]] = HALVES,
    start: pd.Timestamp = RANGE_START,
    models: Sequence[str] | None = None,
) -> Grade:
    """Return the training grade (C or U; A and B need the holdout, §10c.7). S is the share of
    `periods` (the two halves of the 1990s in training) where the skill is positive; the range
    hits count from `start`; skill rows need every model of `models` (default: the ladder)."""
    hits = range_hits(frame, published, days, start)
    share = float(hits.mean())
    raw = cov.loc[cov["window"] == days, "p"]
    cv = float(np.clip(1.0 - abs(share - RANGE_OUTSIDE) / CV_TOLERANCE, 0.0, 1.0))
    if (raw <= GATE_ALPHA).any():
        cv = min(cv, 0.5)
    common = _common(frame, models)
    target = common["target"].to_numpy()
    model = common[f"{published}:mean"].to_numpy()
    implied = common["vol_implied:mean"].to_numpy()
    skill = _skill(target, model, implied)

    def stat(idx: np.ndarray) -> float:
        return _skill(target[idx], model[idx], implied[idx])

    draws = stationary_bootstrap(
        stat, len(target), float(fc.DM_HORIZON_SESSIONS[days]), BOOT_REPS,
        np.random.default_rng(SEED),
    )  # fmt: skip
    skill_10 = pessimistic(draws)
    q = float(np.clip(skill_10 / Q_FULL_SKILL, 0.0, 1.0))
    positive = []
    for lo, hi in periods:
        part = common.loc[(common.index >= lo) & (common.index < hi)]
        positive.append(
            _skill(
                part["target"].to_numpy(),
                part[f"{published}:mean"].to_numpy(),
                part["vol_implied:mean"].to_numpy(),
            )
            > 0.0
        )
    s = max(0.0, 2.0 * float(np.mean(positive)) - 1.0)
    accuracy = 100.0 * (0.40 * cv + 0.40 * q + 0.20 * s)
    return Grade(days, share, cv, skill, skill_10, q, s, accuracy, "C" if accuracy >= 25 else "U")


def condition_table(
    frame: pd.DataFrame, published: str, models: Sequence[str], events: np.ndarray
) -> pd.DataFrame:
    """Return mean QLIKE by starting condition (terciles of the published median forecast)
    and by whether the window holds a scheduled event. `events`: counts on the common rows."""
    common = _common(frame)
    if len(events) != len(common):
        raise DataError("one event count per common row")
    log_median = np.log(frame.loc[common.index, f"{published}:median"].to_numpy())
    cuts = np.quantile(log_median, [1 / 3, 2 / 3])
    tercile = np.searchsorted(cuts, log_median, side="right")
    groups = {
        "calm start": tercile == 0,
        "middle start": tercile == 1,
        "stressed start": tercile == 2,
        "with a scheduled event": events > 0,
        "no scheduled event": events == 0,
    }
    target = common["target"].to_numpy()
    rows = []
    for name, mask in groups.items():
        row: dict[str, float | str | int] = {"condition": name, "rows": int(mask.sum())}
        for m in models:
            row[m] = (
                float(ev.qlike(target[mask], common[f"{m}:mean"].to_numpy()[mask]).mean())
                if mask.any()
                else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def largest_misses(
    frame: pd.DataFrame, published: str, days: int, implied_pct: pd.Series
) -> pd.DataFrame:
    """Return the `MISSES` non-overlapping windows with the largest |log(realised / median)|."""
    rows = frame[[f"{published}:median", "target"]].dropna()
    rows = rows.loc[ev.non_overlapping(pd.DatetimeIndex(rows.index), days)]
    err = pd.Series(
        np.log(rows["target"].to_numpy() / rows[f"{published}:median"].to_numpy()), index=rows.index
    )
    top = err.abs().sort_values(ascending=False).index[:MISSES]
    out = pd.DataFrame(
        {
            "as_of": top,
            "forecast_pct": 100 * np.sqrt(rows.loc[top, f"{published}:median"].to_numpy()),
            "implied_pct": implied_pct.reindex(top).to_numpy(),
            "realised_pct": 100 * np.sqrt(rows.loc[top, "target"].to_numpy()),
            "log_error": err.loc[top].to_numpy(),
        }
    )
    return out.sort_values("as_of").reset_index(drop=True)


# ---- level calculator ----------------------------------------------------------------------


def grading_dates(
    sessions: pd.DatetimeIndex,
    end: date = fc.TRAINING_END,
    start: pd.Timestamp = fc.SELECTION_START,
) -> pd.DatetimeIndex:
    """Return the Friday sessions from `start` whose 93-day window ends by `end` (1990-1999 and
    1999-12-31 in training)."""
    last = pd.Timestamp(end) - pd.Timedelta(days=max(GRID_CALENDAR_DAYS))
    keep = (sessions >= start) & (sessions <= last) & (sessions.day_of_week == 4)
    return sessions[keep]


def calculator_table(
    dates: pd.DatetimeIndex,
    inputs: fc.Inputs,
    forecasts: Mapping[int, pd.DataFrame],
    published: Mapping[int, str],
    garch_by_year: Mapping[int, vm.GarchFit],
    cfg: VolatilityConfig,
) -> pd.DataFrame:
    """Return the level calculator's graded rows (`calculator_rows`) on each of `dates`: the
    model surface from the published rung's mean forecasts and the GARCH fit of the date's
    year, the implied lognormal and EWMA chances beside it."""
    cond_var = {
        y: vm.garch_conditional_variance(inputs.returns, garch_by_year[y])
        for y in sorted({d.year for d in dates})
    }
    rows: list[dict[str, float | int | bool | pd.Timestamp]] = []
    for stamp in dates:
        day = stamp.date()
        means = {
            d: (
                int(rv.window_sessions([day], d, side="forward")[0]),
                float(
                    forecasts[d][f"{published[d]}:mean"].to_numpy()[
                        forecasts[d].index.get_loc(stamp)
                    ]
                ),
            )
            for d in cfg.windows_calendar_days
        }
        model = vt.model_surface(
            inputs.returns, cond_var[day.year], means, day, cfg.trading_days_per_year,
            np.random.default_rng([SEED, day.toordinal()]),
        )  # fmt: skip
        implied = float(
            inputs.implied["implied_pct"].to_numpy()[inputs.implied.index.get_loc(stamp)]
        )
        ewma = float(forecasts[30]["vol_ewma:mean"].to_numpy()[forecasts[30].index.get_loc(stamp)])
        rows += calculator_rows(stamp, model, implied, ewma, inputs.returns)
    return pd.DataFrame(rows)


def touch_outcome(returns: pd.Series, as_of: pd.Timestamp, level_pct: float, until: date) -> bool:
    """Return True if a close in (as_of, until] was at or beyond the level from as_of's close."""
    window = returns[(returns.index > as_of) & (returns.index <= pd.Timestamp(until))]
    if window.empty:
        raise DataError(f"no closes after {as_of.date()}")
    path = np.cumsum(window.to_numpy())
    log_level = np.log1p(level_pct / 100.0)
    return bool(path.min() <= log_level) if level_pct < 0 else bool(path.max() >= log_level)


def _cells(surface: vt.Surface) -> dict[tuple[float, int], float]:
    out = {}
    for days in GRID_CALENDAR_DAYS:
        on = vt.last_session_within(surface, days)
        col = surface.dates.get_loc(pd.Timestamp(on))
        for level in GRID_LEVELS_PCT:
            row = int(np.flatnonzero(surface.levels_pct == level)[0])
            out[(level, days)] = float(surface.touch[row, col])
    return out


def calculator_rows(
    as_of: pd.Timestamp,
    model: vt.Surface,
    implied_pct: float,
    ewma_variance: float,
    returns: pd.Series,
) -> list[dict[str, float | int | bool | pd.Timestamp]]:
    """Return one row per grid cell: the model's touch chance, both baselines' and the outcome."""
    day = as_of.date()
    implied = vt.option_surface(dict.fromkeys(GRID_CALENDAR_DAYS, implied_pct), day)
    ewma_pct = 100.0 * float(np.sqrt(ewma_variance))
    ewma = vt.option_surface(dict.fromkeys(GRID_CALENDAR_DAYS, ewma_pct), day)
    chances = {"model": _cells(model), "implied": _cells(implied), "ewma": _cells(ewma)}
    rows: list[dict[str, float | int | bool | pd.Timestamp]] = []
    for days in GRID_CALENDAR_DAYS:
        until = vt.last_session_within(model, days)
        for level in GRID_LEVELS_PCT:
            rows.append(
                {
                    "as_of": as_of,
                    "level_pct": level,
                    "days": days,
                    "model": chances["model"][(level, days)],
                    "implied": chances["implied"][(level, days)],
                    "ewma": chances["ewma"][(level, days)],
                    "touched": touch_outcome(returns, as_of, level, until),
                }
            )
    return rows


def score_cells(rows: pd.DataFrame) -> pd.DataFrame:
    """Return Brier, log loss and Brier skill per cell and pooled (`level_pct` NaN = pooled)."""
    out = []
    pairs = sorted(
        {(float(a), int(b)) for a, b in zip(rows["level_pct"], rows["days"], strict=True)}
    )
    groups = [
        ((lv, d), rows.loc[(rows["level_pct"] == lv) & (rows["days"] == d)]) for lv, d in pairs
    ]
    groups.append(((float("nan"), 0), rows))
    for (level, days), g in groups:
        y = g["touched"].to_numpy(dtype="float64")
        row: dict[str, float | int] = {
            "level_pct": float(level), "days": int(days), "n": len(g), "touched": float(y.mean()),
        }  # fmt: skip
        for m in ("model", "implied", "ewma"):
            p = np.clip(g[m].to_numpy(), PROB_CLIP, 1.0 - PROB_CLIP)
            row[f"brier_{m}"] = metrics.brier(y, p)
            row[f"logloss_{m}"] = metrics.log_loss(y, p)
        for b in ("implied", "ewma"):
            row[f"bss_vs_{b}"] = 1.0 - row["brier_model"] / row[f"brier_{b}"]
        out.append(row)
    return pd.DataFrame(out)


def reliability(rows: pd.DataFrame, column: str = "model") -> pd.DataFrame:
    """Return tenths of the predicted chance: rows, mean predicted and share observed."""
    p = rows[column].to_numpy()
    tenth = np.minimum((p * 10).astype("int64"), 9)
    frame = pd.DataFrame({"tenth": tenth, "p": p, "y": rows["touched"].astype(float)})
    table = frame.groupby("tenth").agg(rows=("p", "size"), predicted=("p", "mean"),
                                       observed=("y", "mean"))  # fmt: skip
    return table.reset_index()
