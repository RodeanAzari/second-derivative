"""Readings of the volatility outlook and level calculator, their caches and the live log
(phase 3d step 6b; spec/20.7 "Serving", CLAUDE.md §2 rules 6-7).

- The walk-forward's fits, ranges and selection are cached as JSON per code version
  (`VOL_CACHE_INPUTS`); pre-2000 data do not change, so a cache is reused until the code does.
- `reading` assembles the outlook and both surfaces for one as-of date, the same way for any
  date: `sd vol` and the daily job both call it.
- The daily job saves the surfaces (`data/derived/vol/surfaces/<date>.npz`) and appends the
  reading, with the surface file's SHA-256, to the live log once per date.
"""

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from second_derivative.analog.library import SCORE_CACHE_INPUTS
from second_derivative.errors import DataError
from second_derivative.livelog import JsonValue
from second_derivative.volatility import forecast as fc
from second_derivative.volatility import implied as vi
from second_derivative.volatility import models as vm
from second_derivative.volatility import realised as rv
from second_derivative.volatility import touch as vt
from second_derivative.volatility.config import VolatilityConfig

# Code and config the walk-forward depends on (§15.6: a change invalidates the cache).
VOL_CACHE_INPUTS = (
    *SCORE_CACHE_INPUTS,
    "src/second_derivative/volatility",
    "src/second_derivative/validation/tests.py",
    "src/second_derivative/backtest/regime_report.py",
    "src/second_derivative/portfolio/engine.py",
    "config/volatility.yaml",
    "config/regime.yaml",
)
WALKFORWARD_FILE = "walkforward.json"
LIVE_KIND = "volatility"


@dataclass(frozen=True)
class Chosen:
    """The selection for one window, as cached."""

    published: str
    candidate: str | None
    adds_nothing: bool


@dataclass(frozen=True)
class Frozen:
    """What readings need from the walk-forward: every year's fit and the selection."""

    fits: Mapping[int, fc.YearFit]
    chosen: Mapping[int, Chosen]

    def fit_for(self, as_of: date) -> fc.YearFit:
        """Return the fit in force at `as_of`: that year's before 2000, the frozen one after."""
        return self.fits[min(as_of.year, fc.FROZEN_REFIT_YEAR)]


def frozen_from(wf: fc.WalkForward, cfg: VolatilityConfig) -> Frozen:
    """Return the cached form of a walk-forward, running the selection for every window."""
    chosen = {}
    for days in cfg.windows_calendar_days:
        sel = fc.select(wf.forecasts[days], days)
        chosen[days] = Chosen(sel.published, sel.candidate, sel.adds_nothing)
    return Frozen(fits=dict(wf.fits), chosen=chosen)


def to_json(frozen: Frozen) -> str:
    """Return the cache file's text."""
    fits = {}
    for year, f in frozen.fits.items():
        fits[str(year)] = {
            "refit": f.refit.isoformat(),
            "garch": {k: getattr(f.garch, k) for k in ("omega", "alpha", "gamma", "beta", "nu")}
            | {"n_obs": f.garch.n_obs},
            "rungs": [
                {
                    "rung": r.rung_id,
                    "days": days,
                    "intercept": r.intercept,
                    "coefficients": r.coefficients,
                    "residual_variance": r.residual_variance,
                    "n_obs": r.n_obs,
                }
                for (_, days), r in f.rungs.items()
            ],
            "ranges": [
                {"model": m, "days": d, "cuts": g.cuts, "low": g.low, "high": g.high}
                for (m, d), g in f.ranges.items()
            ],
        }
    chosen = {
        str(d): {"published": c.published, "candidate": c.candidate, "adds_nothing": c.adds_nothing}
        for d, c in frozen.chosen.items()
    }
    return json.dumps({"fits": fits, "chosen": chosen}, sort_keys=True, indent=1)


def from_json(text: str) -> Frozen:
    """Return the walk-forward summary from a cache file's text."""
    raw = json.loads(text)
    fits: dict[int, fc.YearFit] = {}
    for year, f in raw["fits"].items():
        rungs = {
            (r["rung"], int(r["days"])): vm.FittedRung(
                rung_id=r["rung"],
                intercept=float(r["intercept"]),
                coefficients={k: float(v) for k, v in r["coefficients"].items()},
                residual_variance=float(r["residual_variance"]),
                n_obs=int(r["n_obs"]),
            )
            for r in f["rungs"]
        }
        ranges = {
            (g["model"], int(g["days"])): fc.Range(
                cuts=(float(g["cuts"][0]), float(g["cuts"][1])),
                low=(float(g["low"][0]), float(g["low"][1]), float(g["low"][2])),
                high=(float(g["high"][0]), float(g["high"][1]), float(g["high"][2])),
            )
            for g in f["ranges"]
        }
        g = f["garch"]
        garch = vm.GarchFit(
            omega=float(g["omega"]),
            alpha=float(g["alpha"]),
            gamma=float(g["gamma"]),
            beta=float(g["beta"]),
            nu=float(g["nu"]),
            n_obs=int(g["n_obs"]),
        )
        fits[int(year)] = fc.YearFit(date.fromisoformat(f["refit"]), garch, rungs, ranges)
    chosen = {
        int(d): Chosen(c["published"], c["candidate"], bool(c["adds_nothing"]))
        for d, c in raw["chosen"].items()
    }
    return Frozen(fits=fits, chosen=chosen)


def load_or_build(cache_dir: Path | None, build: Callable[[], Frozen]) -> Frozen:
    """Return the cached walk-forward from `cache_dir`, or build it and save it there.

    `cache_dir` None (a dirty tree): build without saving."""
    path = cache_dir / WALKFORWARD_FILE if cache_dir is not None else None
    if path is not None and path.exists():
        return from_json(path.read_text(encoding="utf-8"))
    frozen = build()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(to_json(frozen), encoding="utf-8")
        tmp.replace(path)
    return frozen


@dataclass(frozen=True)
class Reading:
    """The outlook and the level calculator for one as-of date."""

    as_of: date
    fit_made: date
    windows: list[vi.WindowOutlook]
    model: vt.Surface
    option: vt.Surface | None  # None when an implied index is unknown


def reading(
    con: duckdb.DuckDBPyConnection,
    as_of: date,
    cfg: VolatilityConfig,
    frozen: Frozen,
    weekly: pd.DataFrame,
) -> Reading:
    """Return the outlook and both surfaces as of `as_of`, from data known then."""
    dates = pd.DatetimeIndex([as_of]).as_unit("s")
    inputs = fc.load_inputs(con, as_of, weekly, dates)
    last_session = rv.last_session_on_or_before(dates)[0]
    if inputs.returns.index[-1] != last_session:
        raise DataError(
            f"the close of {last_session.date()} is not in the store yet "
            f"(latest {inputs.returns.index[-1].date()}): no reading for {as_of}"
        )
    fit = frozen.fit_for(as_of)
    out = fc.predict(fit, inputs, dates, cfg)
    windows: list[vi.WindowOutlook] = []
    means: dict[int, tuple[int, float]] = {}
    for days in cfg.windows_calendar_days:
        chosen = frozen.chosen[days]
        row = out[days].iloc[0]
        low, high = row.get(f"{chosen.published}:low"), row.get(f"{chosen.published}:high")
        shown = days in cfg.range_shown_calendar_days
        if not shown:
            low = high = None
        windows.append(
            vi.WindowOutlook(
                calendar_days=days,
                published=chosen.published,
                median_variance=float(row[f"{chosen.published}:median"]),
                low_variance=float(low) if low is not None and np.isfinite(low) else None,
                high_variance=float(high) if high is not None and np.isfinite(high) else None,
                adds_nothing=chosen.adds_nothing,
                implied=vi.matching_implied(con, as_of, days),
                every_rung={
                    m: float(row[f"{m}:median"])
                    for m in (*fc.LADDER, *fc.BRANCHES)
                    if f"{m}:median" in row
                },
                range_shown=shown,
            )
        )
        n = int(rv.window_sessions([as_of], days, side="forward")[0])
        means[days] = (n, float(row[f"{chosen.published}:mean"]))
    model = vt.model_surface(
        inputs.returns,
        vm.garch_conditional_variance(inputs.returns, fit.garch),
        means,
        as_of,
        cfg.trading_days_per_year,
        np.random.default_rng(vt.SEED),
    )
    readings = [w.implied for w in windows]
    option = None
    if all(r is not None for r in readings):
        option = vt.option_surface(
            {w.calendar_days: w.implied.value_pct for w in windows if w.implied is not None},
            as_of,
            stand_in=any(r is not None and r.stand_in for r in readings),
        )
    return Reading(as_of, fit.refit, windows, model, option)


def surface_path(data_dir: Path, as_of: date) -> Path:
    """Return where the daily job caches the surfaces of `as_of`."""
    return data_dir / "derived" / "vol" / "surfaces" / f"{as_of.isoformat()}.npz"


def save_surfaces(path: Path, r: Reading) -> str:
    """Write both surfaces to `path` and return the file's SHA-256."""
    arrays: dict[str, np.ndarray] = {
        "levels_pct": r.model.levels_pct,
        "dates": r.model.dates.as_unit("s").asi8,
        "model_touch": r.model.touch,
        "model_finish": r.model.finish,
    }
    if r.option is not None:
        arrays["option_touch"] = r.option.touch
        arrays["option_finish"] = r.option.finish
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, allow_pickle=False, **arrays)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_surface(path: Path, entry: Mapping[str, JsonValue]) -> None:
    """Raise `DataError` unless the cached surface file is the one the live-log entry names."""
    body = entry.get("payload")
    logged = body.get("surface_sha256") if isinstance(body, dict) else None
    if not path.exists():
        raise DataError(f"logged reading for {entry.get('as_of')} has no cached surface: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != logged:
        raise DataError(f"cached surface {path} differs from the one logged ({logged})")


def load_surfaces(
    path: Path, as_of: date, option_note: str
) -> tuple[vt.Surface, vt.Surface | None]:
    """Return the cached (model, option-priced) surfaces of `as_of`."""
    if not path.exists():
        raise DataError(f"no cached surface for {as_of}: {path}")
    with np.load(path, allow_pickle=False) as data:
        levels = data["levels_pct"]
        dates = pd.DatetimeIndex(pd.to_datetime(data["dates"], unit="s")).as_unit("s")
        model = vt.Surface("model", as_of, levels, dates, data["model_touch"], data["model_finish"])
        option = None
        if "option_touch" in data:
            option = vt.Surface(
                "option-priced", as_of, levels, dates, data["option_touch"],
                data["option_finish"], option_note,
            )  # fmt: skip
    return model, option


def _finite(x: float | None) -> float | None:
    return None if x is None or not np.isfinite(x) else float(x)


def payload(r: Reading, surface_sha256: str) -> dict[str, JsonValue]:
    """Return the live-log payload of a reading: what was published, nothing derived later."""
    windows: list[JsonValue] = []
    for w in r.windows:
        implied: JsonValue = None
        if w.implied is not None:
            implied = {
                "series": w.implied.series_id,
                "period": w.implied.period.isoformat(),
                "value_pct": w.implied.value_pct,
                "stand_in": w.implied.stand_in,
            }
        windows.append(
            {
                "calendar_days": w.calendar_days,
                "published": w.published,
                "median_variance": _finite(w.median_variance),
                "low_variance": _finite(w.low_variance),
                "high_variance": _finite(w.high_variance),
                "adds_nothing": w.adds_nothing,
                "range_shown": w.range_shown,
                "implied": implied,
            }
        )
    return {
        "fit_made": r.fit_made.isoformat(),
        "windows": windows,
        "surface_sha256": surface_sha256,
        "option_priced": r.option is not None,
    }
