"""The §10 baselines a score must beat, with their training scorecards (phase 1 step 9).

Every baseline is turned into a probability the way a score will be: a sign-constrained
logistic fit of the label on the baseline's feature, refitted each January on all earlier
weeks whose label window has closed (purged walk-forward, §10c.3), from 1950 (the first fit
uses 1950-1969); the weeks of 1970-1999 are scored. Features are read week by week through
`history_as_of`, the live code path, so nothing published after a week is used for it.

Signs are fixed here, before any result was seen (§2 rule 4); where an indicator YAML gives
the sign for the target, it is the same:
- volatility-only (`vol_touch_prob`, the 10% version for Correction Risk, 20% for Bear Risk):
  + (higher volatility, larger chance of touching the depth; YAML CRS +). Fitted on the logit
  of the stated probability, and also scored as stated.
- drawdown state (S&P 500 at least 5% below its 52-week high, `spx_drawdown`): + (declines
  cluster with high volatility; the label is measured from the as-of close).
- 200-day rule (S&P 500 below its 200-day average, `spx_trend`): + (YAML CRS -1 on the
  distance above the average).
- Baa-10Y spread level (`baa_spread` inputs, level instead of its 6-month change): + (YAML
  CRS and BRS +).
- yield curve (`curve_10y3m`, 10-year minus 3-month): - for Recession Risk (YAML RRS -1).
- base rate: the mean label of the training weeks (the intercept-only fit).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from second_derivative.backtest.labels import (
    BEAR,
    CORRECTION,
    drawdown_label,
    recession_label,
)
from second_derivative.backtest.window import TRAINING, Window, splits
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.compute import weekly_values
from second_derivative.indicators.schema import Custom, IndicatorSpec, Level
from second_derivative.store.asof import asof
from second_derivative.validation import bootstrap as bs
from second_derivative.validation.mapping import fit_logit
from second_derivative.validation.metrics import (
    auc,
    brier,
    calibration_fit,
    expected_calibration_error,
    log_loss,
    warning_quality,
)
from second_derivative.validation.pooled_study import event_count
from second_derivative.validation.tests import diebold_mariano

Target = Literal["correction_risk", "bear_risk", "recession_risk", "bottoming", "rebound"]
Form = Literal["constant", "level", "logit_prob", "flag_below"]

# The training window's values (`window.TRAINING`), for the reports and callers that name them.
FIT_START = TRAINING.fit_start
FIRST_TEST_YEAR = TRAINING.first_test_year
TRAINING_END = TRAINING.grid_end
# Labels may use later data (spec/10 "Labels"); `recession_label` treats the last 21 months
# before the label date as undated.
LABEL_AS_OF = TRAINING.label_as_of
NBER_DATING_LAG_MONTHS = 21
HORIZON_MONTHS = 12
HORIZON_WEEKS = 52
SAMPLES: dict[str, tuple[str, str]] = dict(TRAINING.samples)
BOOT_REPS = 1000
EPS = 1e-6


@dataclass(frozen=True)
class Baseline:
    """One baseline: the feature it reads for each target, how, and its fixed sign."""

    id: str
    name: str
    features: Mapping[Target, str]  # target -> feature key ("" for the constant)
    form: Form
    sign: int
    threshold: float | None = None  # for flag_below: flag = value <= threshold
    stated: bool = False  # the feature is itself a probability: also score it as stated
    gaps: bool = False  # states the base rate on a scored week without its feature


BASELINES: tuple[Baseline, ...] = (
    Baseline(
        "base_rate", "Base rate",
        {"correction_risk": "", "bear_risk": "", "recession_risk": ""}, "constant", 1,
    ),
    Baseline(
        "vol_only", "Volatility only",
        {"correction_risk": "vol_touch_prob", "bear_risk": "vol_touch_prob_20"},
        "logit_prob", 1, stated=True,
    ),
    Baseline(
        "drawdown_state", "Drawdown state (5%+ below 52-week high)",
        {"correction_risk": "spx_drawdown", "bear_risk": "spx_drawdown"},
        "flag_below", 1, threshold=-0.05,
    ),
    Baseline(
        "ma200_rule", "200-day rule (below the average)",
        {"correction_risk": "spx_trend", "bear_risk": "spx_trend"},
        "flag_below", 1, threshold=0.0,
    ),
    Baseline(
        "baa_spread_level", "Baa - 10Y spread",
        {"correction_risk": "baa_spread_level", "bear_risk": "baa_spread_level"}, "level", 1,
        gaps=True,  # FRED published no Baa yield from October 2016 to March 2017
    ),
    Baseline("yield_curve", "Yield curve (10Y - 3M)", {"recession_risk": "curve_10y3m"},
             "level", -1),
)  # fmt: skip

TARGETS: tuple[Target, ...] = ("correction_risk", "bear_risk", "recession_risk")


def feature_specs(specs: Mapping[str, IndicatorSpec]) -> dict[str, IndicatorSpec]:
    """Return the indicator specs the baselines read, keyed by feature: four pre-registered
    indicators as they are, the 20% volatility version, and the Baa spread level."""
    vol = specs["vol_touch_prob"]
    if not isinstance(vol.transform, Custom):
        raise DataError("vol_touch_prob must be a custom transform")
    vol20 = vol.model_copy(
        update={
            "id": "vol_touch_prob_20",
            "transform": vol.transform.model_copy(
                update={"params": {**vol.transform.params, "depth": 0.20}}
            ),
        }
    )
    baa = specs["baa_spread"].model_copy(
        update={"id": "baa_spread_level", "transform": Level(type="level")}
    )
    out = {k: specs[k] for k in ("vol_touch_prob", "spx_drawdown", "spx_trend", "curve_10y3m")}
    out["vol_touch_prob_20"] = vol20
    out["baa_spread_level"] = baa
    return out


def grid(window: Window = TRAINING) -> list[date]:
    """Return the weekly grid of the fits and the scored weeks (1950 to 1999 in training)."""
    return weekly_grid(window.fit_start, window.grid_end)


def weekly_features(
    con: duckdb.DuckDBPyConnection,
    specs: Mapping[str, IndicatorSpec],
    window: Window = TRAINING,
) -> pd.DataFrame:
    """Return every baseline feature as known on each grid week (one column per feature)."""
    g = grid(window)
    return pd.DataFrame({k: weekly_values(con, s, g) for k, s in feature_specs(specs).items()})


def weekly_labels(con: duckdb.DuckDBPyConnection, window: Window = TRAINING) -> pd.DataFrame:
    """Return the 12-month labels of the three targets on the grid, from data as known on the
    window's label date (labels may look ahead in training; features never do). NaN where the
    window is still open on that date."""
    as_of = window.label_as_of
    spx = asof(con, "yahoo:^GSPC:close", as_of)["value"]
    ndx = asof(con, "yahoo:^IXIC:close", as_of)["value"]
    usrec = asof(con, "fred:USREC", as_of)["value"]
    g = pd.DatetimeIndex(grid(window))
    dated = pd.Timestamp(as_of) - pd.DateOffset(months=NBER_DATING_LAG_MONTHS)
    out = pd.DataFrame(
        {
            "correction_risk": drawdown_label(spx, ndx, CORRECTION, HORIZON_MONTHS),
            "bear_risk": drawdown_label(spx, ndx, BEAR, HORIZON_MONTHS),
            "recession_risk": recession_label(
                pd.DatetimeIndex(spx.index), usrec, HORIZON_MONTHS, dated
            ),
        }
    )
    missing = g.difference(pd.DatetimeIndex(out.index))
    if len(missing):
        raise DataError(f"grid weeks without an S&P 500 close: {list(missing[:5])}")
    return out.loc[g]


def model_input(b: Baseline, raw: pd.Series | None, n: int) -> np.ndarray:
    """Return the signed feature the logit is fitted on (NaN where the feature is missing)."""
    if b.form == "constant":
        return np.zeros(n)
    if raw is None:
        raise DataError(f"{b.id}: feature missing")
    v = raw.to_numpy(dtype="float64")
    if b.form == "level":
        x = v
    elif b.form == "logit_prob":
        q = np.clip(v, EPS, 1.0 - EPS)
        x = np.log(q / (1.0 - q))
    else:
        if b.threshold is None:
            raise DataError(f"{b.id}: a flag needs a threshold")
        x = np.where(np.isnan(v), np.nan, (v <= b.threshold).astype("float64"))
    return b.sign * x


@dataclass(frozen=True)
class WalkForward:
    """Walk-forward probabilities and how many yearly fits used the feature."""

    prob: np.ndarray
    years: int
    years_with_slope: int  # fits whose slope was positive (the rest fell back to the base rate)


def walk_forward(
    x: np.ndarray, y: np.ndarray, dates: pd.DatetimeIndex, window: Window = TRAINING
) -> WalkForward:
    """Return the out-of-sample probability of every week from the window's first scored year
    (NaN before it and where the feature or label is missing): in training each year is
    predicted by a fit on the earlier weeks whose label window closed more than the embargo
    before 1 January; in a frozen window one such fit predicts every scored week."""
    ok = ~np.isnan(x) & ~np.isnan(y)
    rows = np.flatnonzero(ok)
    prob = np.full(len(x), np.nan)
    fits = splits(dates[rows], window, HORIZON_MONTHS)
    used = 0
    for s in fits:
        train, test = rows[s.train], rows[s.test]
        fit = fit_logit(x[train], y[train])
        used += fit.slope > 0
        prob[test] = fit.predict(x[test])
    return WalkForward(prob, len(fits), int(used))


@dataclass(frozen=True)
class Card:
    """One baseline's scorecard for one target on one sample."""

    baseline: str
    target: Target
    sample: str
    weeks: int
    spells: int  # independent positive spells of the label (runs of 1s)
    base_rate: float
    auc: float
    auc_ci: tuple[float, float]  # wider of the block and episode 95% intervals
    log_loss: float
    brier: float
    bss: float  # Brier skill score against the base-rate baseline on the same weeks
    ece: float
    calib_intercept: float  # NaN when the forecast barely varies
    calib_slope: float
    dm_p_vs_base: float  # one-sided p that log loss is below the base rate's (NaN for it)
    dm_p_vs_vol: float  # same against volatility only (NaN where none, itself or identical)
    years_with_slope: str = ""  # e.g. "12/30": walk-forward fits that used the feature
    hit_rate: float = float("nan")  # flag baselines only
    false_alarm_rate: float = float("nan")


@dataclass(frozen=True)
class Study:
    """All scorecards and the inputs that made them."""

    cards: list[Card]
    probs: pd.DataFrame  # one column per baseline x target, walk-forward probabilities
    labels: pd.DataFrame
    features: pd.DataFrame
    flags: dict[str, pd.Series] = field(default_factory=dict)
    filled: dict[str, int] = field(default_factory=dict)  # weeks a baseline stated the base rate


def _spells(y: np.ndarray) -> int:
    return int(np.sum((y[1:] == 1) & (y[:-1] == 0)) + (y[0] == 1)) if len(y) else 0


def _ci(y: np.ndarray, p: np.ndarray, rng: np.random.Generator, reps: int) -> tuple[float, float]:
    def stat(idx: np.ndarray) -> float:
        return auc(y[idx], p[idx])

    block = bs.interval(bs.stationary_bootstrap(stat, len(y), HORIZON_WEEKS, reps, rng))
    episode = bs.interval(bs.episode_bootstrap(stat, y == 1, reps, rng))
    return bs.wider(block, episode)


def _calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Return the calibration intercept and slope, NaN when they are undefined: a forecast
    that barely varies on these weeks, or one that separates them perfectly."""
    if np.ptp(p) < 1e-3:
        return float("nan"), float("nan")
    try:
        c = calibration_fit(y, p)
    except DataError:
        return float("nan"), float("nan")
    return c.intercept, c.slope


def dm_p(y: np.ndarray, p: np.ndarray, other: np.ndarray | None) -> float:
    """One-sided DM p that `p` has lower log loss than `other`; NaN when there is no other
    forecast or the two are the same forecast (nothing to test)."""
    if other is None or np.allclose(p, other, rtol=0.0, atol=1e-12):
        return float("nan")
    return diebold_mariano(_losses(y, p), _losses(y, other), HORIZON_WEEKS).p_a_better


def _losses(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return np.asarray(-(y * np.log(q) + (1 - y) * np.log(1 - q)), dtype="float64")


def score_card(
    name: str, target: Target, sample: str, y: np.ndarray, p: np.ndarray, base: np.ndarray,
    vol: np.ndarray | None, flag: np.ndarray | None, slope_years: str,
    rng: np.random.Generator, reps: int,
) -> Card:  # fmt: skip
    ci, cs = _calibration(y, p)
    dm_base = float("nan") if name == "base_rate" else dm_p(y, p, base)
    dm_vol = float("nan") if name == "vol_only" else dm_p(y, p, vol)
    hit = fa = float("nan")
    if flag is not None:
        wq = warning_quality(y, flag)
        hit, fa = wq.hit_rate, wq.false_alarm_rate
    return Card(
        baseline=name, target=target, sample=sample, weeks=len(y), spells=_spells(y),
        base_rate=float(y.mean()), auc=auc(y, p), auc_ci=_ci(y, p, rng, reps),
        log_loss=log_loss(y, p), brier=brier(y, p),
        bss=1.0 - brier(y, p) / brier(y, base), ece=expected_calibration_error(y, p),
        calib_intercept=ci, calib_slope=cs, dm_p_vs_base=dm_base, dm_p_vs_vol=dm_vol,
        years_with_slope=slope_years, hit_rate=hit, false_alarm_rate=fa,
    )  # fmt: skip


def run_study(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    rng: np.random.Generator,
    boot_reps: int = BOOT_REPS,
    baselines: Sequence[Baseline] = BASELINES,
    targets: Sequence[Target] = TARGETS,
    window: Window = TRAINING,
) -> Study:
    """Return every baseline's walk-forward probabilities and scorecards on each sample
    (`baselines` may add forecasts scored the same way, such as a composite score; `targets`
    names the label columns scored)."""
    dates = pd.DatetimeIndex(labels.index)
    n = len(dates)
    probs: dict[str, np.ndarray] = {}
    slope_years: dict[str, str] = {}
    flags: dict[str, pd.Series] = {}
    filled: dict[str, int] = {}
    scored = np.asarray(dates.year >= window.first_test_year)
    for target in targets:
        y = labels[target].to_numpy(dtype="float64")
        for b in baselines:
            if target not in b.features:
                continue
            key = b.features[target]
            raw = features[key] if key else None
            x = model_input(b, raw, n)
            wf = walk_forward(x, y, dates, window)
            prob = wf.prob
            if b.gaps:
                gap = scored & np.isnan(x) & ~np.isnan(y)
                prob = np.where(gap, walk_forward(np.zeros(n), y, dates, window).prob, prob)
                if gap.any():
                    filled[f"{b.id}:{target}"] = int(gap.sum())
            probs[f"{b.id}:{target}"] = prob
            if b.form != "constant":
                slope_years[f"{b.id}:{target}"] = f"{wf.years_with_slope}/{wf.years}"
            if b.stated and raw is not None:
                probs[f"{b.id}_stated:{target}"] = raw.to_numpy(dtype="float64")
            if b.form == "flag_below":
                flags[f"{b.id}:{target}"] = pd.Series(b.sign * x, index=dates)
    p = pd.DataFrame(probs, index=dates)
    cards: list[Card] = []
    for target in targets:
        cols = [c for c in p.columns if c.endswith(f":{target}")]
        y_all = labels[target].to_numpy(dtype="float64")
        for sample, (a, b_end) in window.samples.items():
            in_s = (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b_end))
            ok = in_s & ~np.isnan(y_all)
            for c in cols:
                if np.isnan(p.loc[ok, c].to_numpy()).any():
                    raise DataError(f"{c}: no probability on some {sample} weeks")
            y = y_all[ok]
            base = p.loc[ok, f"base_rate:{target}"].to_numpy()
            vol_col = f"vol_only:{target}"
            vol = p.loc[ok, vol_col].to_numpy() if vol_col in p else None
            for c in cols:
                name = c.split(":")[0]
                flag = flags.get(c)
                f = None if flag is None else flag[ok].to_numpy()
                prob = p.loc[ok, c].to_numpy()
                card = score_card(
                    name,
                    target,
                    sample,
                    y,
                    prob,
                    base,
                    vol,
                    f,
                    slope_years.get(c, ""),
                    rng,
                    boot_reps,
                )
                # Counted on the whole label: a gap in it ends an event.
                cards.append(replace(card, spells=event_count(y_all, ok)))
    return Study(cards, p, labels, features, flags, filled)
