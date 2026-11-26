"""The regime state machine run over the training weeks, and `reports/regime_v1.md` (phase 2
step 4; spec/07 §7, spec/10 §10b.8 "Regime states").

Thresholds are frozen in `config/regime.yaml` before this runs; nothing here is searched or
fitted. The report lists the states through every pre-2000 S&P 500 decline of 10% or more and
describes each state by what followed it (forward drawdown and return at 3, 6 and 12 months),
its persistence, and the concordance between the pre-declared risk order of the states and
the forward 12-month drawdown.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from second_derivative.analog.events import declines_from_highs
from second_derivative.backtest.composite_report import Run
from second_derivative.backtest.labels import add_months, forward_min_return
from second_derivative.errors import DataError
from second_derivative.provenance import git_hash, library_versions
from second_derivative.scores.composite import rank
from second_derivative.scores.regime import STATES, RegimeConfig, State
from second_derivative.scores.trend import slope
from second_derivative.validation.bootstrap import (
    block_length,
    interval,
    stationary_bootstrap,
)

# Declared before the machine was first run (2026-11-26): the order in which the states are
# expected to carry more risk of a further drop over the next 12 months. Concordance is
# measured against this order and never re-ordered after seeing results.
RISK_ORDER: Mapping[State, int] = {
    "expansion": 0,
    "recovery": 1,
    "late_cycle": 2,
    "capitulation": 3,
    "decline": 4,
}
NAMES: Mapping[str, str] = {
    "expansion": "Expansion",
    "late_cycle": "Late cycle",
    "decline": "Decline",
    "capitulation": "Capitulation",
    "recovery": "Recovery",
}
HORIZONS = (3, 6, 12)
EPISODE_DEPTH = 0.10
LEAD_WEEKS = 26  # the episode path starts this many weeks before the peak
SAMPLES = {
    "All weeks": (None, None),
    "Discovery (1970-1989)": ("1970-01-01", "1989-12-31"),
    "Replication (1990-1999)": ("1990-01-01", "1999-12-31"),
}
BOOT_REPS = 1000
MIN_BLOCK_WEEKS = 52.0  # the 12-month outcome window
SEED = 20261126


def regime_inputs(
    crs: Run, bts: Run, rbs: Run, spx_vs_ma: pd.Series, min_rank_weeks: int
) -> pd.DataFrame:
    """Return the machine's weekly inputs (`scores.regime.INPUTS`) from the Correction Risk,
    Bottoming and Rebound runs and the S&P 500's distance from its 200-day average. Credit and
    breadth are the Correction Risk composite's category scores, each ranked against its own
    history like the fragile-or-triggered sub-scores."""
    idx = pd.DatetimeIndex(crs.score.index)
    for name, r in (("bottoming", bts), ("rebound", rbs)):
        if not pd.DatetimeIndex(r.score.index).equals(idx):
            raise DataError(f"{name} run is on a different grid from correction_risk")
    cats = crs.comp.categories
    for c in ("credit", "breadth"):
        if c not in cats.columns:
            raise DataError(f"correction_risk has no {c} category")
    return pd.DataFrame(
        {
            "crs": crs.score,
            "crs_slope": slope(crs.score),
            "bts": bts.score.to_numpy(),
            "rbs": rbs.score.to_numpy(),
            "spx_vs_ma": spx_vs_ma.reindex(idx).to_numpy(),
            "credit_rank": rank(cats["credit"], min_rank_weeks),
            "breadth_rank": rank(cats["breadth"], min_rank_weeks),
        },
        index=idx,
    )


def forward_outcomes(closes: pd.Series, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Return, for each week and horizon h in `HORIZONS`, the forward drawdown `dd_{h}m` (the
    lowest close in the next h months below the week's close, a positive fraction, 0 if none
    is lower) and the forward return `ret_{h}m` (the last close on or before the week + h
    months over the week's close, minus 1). NaN where the window has not passed."""
    dates = pd.DatetimeIndex(closes.index)
    v = closes.to_numpy(dtype="float64")
    out = {}
    for h in HORIZONS:
        fmin = forward_min_return(closes, h).reindex(weeks)
        out[f"dd_{h}m"] = (-fmin).clip(lower=0.0)
        ends = add_months(weeks, h)
        at = dates.searchsorted(ends, side="right") - 1
        now = dates.searchsorted(weeks, side="right") - 1
        ok = (ends <= dates[-1]) & (now >= 0) & (dates[np.maximum(now, 0)] == weeks)
        ret = np.full(len(weeks), np.nan)
        ret[ok] = v[at[ok]] / v[now[ok]] - 1.0
        out[f"ret_{h}m"] = pd.Series(ret, index=weeks)
    return pd.DataFrame(out, index=weeks)


def concordance(order: np.ndarray, outcome: np.ndarray) -> float:
    """Return Harrell's C: among pairs of weeks in states of different risk order, the share
    where the riskier state had the larger outcome (ties in outcome count one half). 0.5 =
    no ordering; 1 = perfect. Raises DataError with no such pair."""
    x = np.asarray(order, dtype="float64")
    y = np.asarray(outcome, dtype="float64")
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    dx = np.sign(x[:, None] - x[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    pairs = dx > 0
    n = int(pairs.sum())
    if n == 0:
        raise DataError("no pairs of weeks in states of different order")
    return float(((dy[pairs] > 0).sum() + 0.5 * (dy[pairs] == 0).sum()) / n)


@dataclass(frozen=True)
class Persistence:
    weeks: int
    spells: int
    mean_spell_weeks: float
    stay_prob: float  # share of the state's weeks followed by the same state


def persistence(states: pd.Series) -> dict[State, Persistence]:
    """Return each state's weeks, spells, mean spell length and week-to-week stay share."""
    s = states.dropna()
    v = s.to_numpy(dtype="object")
    starts = np.r_[True, v[1:] != v[:-1]]
    out = {}
    for st in STATES:
        here = v == st
        n = int(here.sum())
        spells = int((starts & here).sum())
        nxt = here[:-1]
        stay = float((v[1:][nxt] == st).mean()) if nxt.any() else float("nan")
        out[st] = Persistence(n, spells, n / spells if spells else float("nan"), stay)
    return out


@dataclass(frozen=True)
class Episode:
    peak: pd.Timestamp
    trough: pd.Timestamp
    depth: float
    at_peak: str
    at_known: str  # the state the week the index first closed 10% below the peak
    at_trough: str
    decline_lead_weeks: float | None  # first Decline week minus the peak (negative = before)
    path: list[tuple[pd.Timestamp, str]]  # each state change from 26 weeks before the peak


def _state_at(states: pd.Series, t: pd.Timestamp) -> str:
    s = states.loc[:t].dropna()
    return str(s.iloc[-1]) if len(s) else "-"


def episodes(states: pd.Series, closes: pd.Series, end: pd.Timestamp) -> list[Episode]:
    """Return every S&P 500 decline of 10% or more whose peak falls on or after the machine's
    first state and on or before `end`, with the states through it."""
    valid = pd.DatetimeIndex(states.dropna().index)
    if len(valid) == 0:
        return []
    first = valid[0]
    out = []
    for d in declines_from_highs(closes, min_depth=EPISODE_DEPTH):
        if not (first <= d.peak <= end):
            continue
        after = closes.loc[d.peak :]
        known = after[after <= d.peak_close * (1.0 - EPISODE_DEPTH) + 1e-12].index[0]
        stop = d.recovery if d.recovery is not None else d.trough + pd.Timedelta(weeks=52)
        lo = d.peak - pd.Timedelta(weeks=LEAD_WEEKS)
        window = states.loc[lo:stop].dropna()
        changed = window[window != window.shift(1)]
        path = [
            (t, str(s))
            for t, s in zip(pd.DatetimeIndex(changed.index), changed.to_numpy(), strict=True)
        ]
        dec = window[window == "decline"]
        lead = float((dec.index[0] - d.peak).days / 7.0) if len(dec) else None
        out.append(
            Episode(
                pd.Timestamp(d.peak), pd.Timestamp(d.trough), d.depth,
                _state_at(states, d.peak), _state_at(states, known),
                _state_at(states, d.trough), lead, path,
            )
        )  # fmt: skip
    return out


@dataclass(frozen=True)
class Concordance:
    sample: str
    weeks: int
    value: float
    low: float
    high: float


def concordance_by_sample(
    states: pd.Series, outcome: pd.Series, rng: np.random.Generator
) -> list[Concordance]:
    """Return the concordance of the risk order with `outcome` in each of `SAMPLES`, with a 95%
    stationary-bootstrap interval (mean block from Politis-White, at least 52 weeks)."""
    order = states.map(lambda s: RISK_ORDER.get(s, np.nan)).astype("float64")
    out = []
    for name, (lo, hi) in SAMPLES.items():
        x = order.loc[lo:hi].to_numpy()
        y = outcome.reindex(order.index).loc[lo:hi].to_numpy(dtype="float64")
        ok = ~(np.isnan(x) | np.isnan(y))
        x, y = x[ok], y[ok]
        if len(x) < 2:
            continue
        value = concordance(x, y)
        block = block_length(y, MIN_BLOCK_WEEKS)

        def stat(i: np.ndarray, x: np.ndarray = x, y: np.ndarray = y) -> float:
            return concordance(x[i], y[i])

        boots = stationary_bootstrap(stat, len(x), block, BOOT_REPS, rng)
        low, high = interval(boots)
        out.append(Concordance(name, len(x), value, low, high))
    return out


def _name(state: str) -> str:
    return NAMES.get(state, state)


def _pct(x: float, digits: int = 1) -> str:
    return "-" if np.isnan(x) else f"{100 * x:.{digits}f}"


def build_report(
    cfg: RegimeConfig,
    states: pd.Series,
    outcomes: pd.DataFrame,
    eps: Sequence[Episode],
    conc: Sequence[Concordance],
    generated_at: datetime,
    snapshot: str,
) -> str:
    """Return `reports/regime_v1.md`."""
    versions = ", ".join(
        f"{k} {v}" for k, v in library_versions(("numpy", "pandas", "duckdb")).items()
    )
    valid = pd.DatetimeIndex(states.dropna().index)
    first = valid[0] if len(valid) else None
    pers = persistence(states)
    n = cfg.normal_level
    lines = [
        "# Regime state machine v1 (phase 2 step 4)",
        "",
        "Generated by `uv run sd regime`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
        f"- Grid: training weeks only, the machine's first state on "
        f"{first:%Y-%m-%d} to 1999-12-31 (§2 rule 3). Forward outcomes use S&P 500 closes as "
        "known on 2003-01-31, like the training labels."
        if first is not None
        else "- No state.",
        "",
        "## Frozen thresholds (`config/regime.yaml`, owner 2026-11-26)",
        "",
        "The spec/07 placeholder table as written, restated relative to the normal level "
        f"({n:g}, the median of a percentile score), committed before the first run; nothing "
        "searched or fitted.",
        "",
        "| From | To | When (weekly, as known that week) |",
        "|---|---|---|",
        f"| Expansion | Late cycle | CRS > {n + cfg.late_cycle.crs_above_normal:g} and its "
        f"13-week slope > 0, {cfg.late_cycle.rising_weeks} weeks running |",
        f"| Late cycle | Expansion | CRS < {n - cfg.expansion_from_late.crs_below_normal:g} |",
        f"| Expansion, Late cycle, Recovery | Decline | S&P 500 below its 200-day average "
        f"{cfg.decline.below_ma_weeks} weeks running, and the credit or breadth category at or "
        f"above its {cfg.decline.confirm_rank:g}th percentile |",
        f"| Decline | Capitulation | BTS > {n + cfg.capitulation.bts_above_normal:g} |",
        f"| Capitulation | Recovery | RBS > {n + cfg.recovery.rbs_above_normal:g} |",
        f"| Capitulation | Decline (failed bottom) | BTS < "
        f"{n - cfg.failed_bottom.bts_below_normal:g} |",
        f"| Recovery | Expansion | credit and breadth both below their "
        f"{cfg.decline.confirm_rank:g}th percentile, "
        f"{cfg.expansion_from_recovery.normal_weeks} weeks running |",
        "",
        "Start: the first week with every input, in Decline if a trend break is confirmed, else "
        "Late cycle if CRS is above normal and rising, else Expansion. A missing input makes "
        "its condition false.",
        "",
        "## What followed each state",
        "",
        "Forward drawdown = how far the S&P 500 closed below the week's close at its lowest in "
        "the window (median, and the share of weeks with 10% or more). Weeks overlap, so these "
        "are descriptions, not independent observations.",
        "",
        "| State | Weeks | Spells | Mean spell (weeks) | Stays next week | "
        + " | ".join(f"Median drawdown {h}m (%)" for h in HORIZONS)
        + " | 10%+ drop in 12m (%) | "
        + " | ".join(f"Median return {h}m (%)" for h in HORIZONS)
        + " |",
        "|---|" + "---:|" * (5 + 2 * len(HORIZONS)),
    ]
    joined = outcomes.reindex(states.index)
    for st in sorted(STATES, key=lambda s: RISK_ORDER[s]):
        p = pers[st]
        o = joined[states == st]
        dd12 = o["dd_12m"].dropna()
        cells = [NAMES[st], str(p.weeks), str(p.spells),
                 "-" if np.isnan(p.mean_spell_weeks) else f"{p.mean_spell_weeks:.1f}",
                 _pct(p.stay_prob, 0)]  # fmt: skip
        cells += [_pct(float(o[f"dd_{h}m"].median())) for h in HORIZONS]
        cells.append(_pct(float((dd12 >= EPISODE_DEPTH).mean())) if len(dd12) else "-")
        cells += [_pct(float(o[f"ret_{h}m"].median())) for h in HORIZONS]
        lines.append("| " + " | ".join(cells) + " |")
    allw = joined[states.notna()]
    dd12 = allw["dd_12m"].dropna()
    lines.append(
        "| All weeks | " + str(int(states.notna().sum())) + " | | | | "
        + " | ".join(_pct(float(allw[f"dd_{h}m"].median())) for h in HORIZONS)
        + f" | {_pct(float((dd12 >= EPISODE_DEPTH).mean()))} | "
        + " | ".join(_pct(float(allw[f"ret_{h}m"].median())) for h in HORIZONS)
        + " |"
    )  # fmt: skip
    order = ", ".join(NAMES[s] for s in sorted(STATES, key=lambda s: RISK_ORDER[s]))
    lines += [
        "",
        "## Concordance with the forward 12-month drawdown",
        "",
        f"Risk order declared before the first run: {order} (least to most). Harrell's C: "
        "among pairs of weeks in states of different order, the share where the riskier state "
        "was followed by the deeper 12-month drawdown; 0.5 = no ordering. 95% interval from "
        f"the stationary bootstrap ({BOOT_REPS} resamples, mean block from Politis-White, at "
        f"least {MIN_BLOCK_WEEKS:g} weeks, seed {SEED}). Not an Accuracy Score: spec/10 §10b.8 "
        "grades the regime with D, S and R parts, which come with the gate report.",
        "",
        "| Sample | Weeks | C | 95% interval |",
        "|---|---:|---:|---|",
    ]
    lines += [
        f"| {c.sample} | {c.weeks} | {c.value:.3f} | {c.low:.3f} to {c.high:.3f} |" for c in conc
    ]
    lines += [
        "",
        "## States through every pre-2000 decline of 10% or more",
        "",
        "Known = the first close 10% below the peak. First Decline = weeks from the peak to the "
        f"first Decline week between {LEAD_WEEKS} weeks before the peak and the recovery "
        "(negative = before the peak; '-' = never).",
        "",
        "| Peak | Trough | Depth (%) | At peak | When known | At trough | First Decline (weeks) "
        "| Path |",
        "|---|---|---:|---|---|---|---:|---|",
    ]
    for e in eps:
        path = " → ".join(f"{_name(s)} {t:%Y-%m-%d}" for t, s in e.path)
        lead = "-" if e.decline_lead_weeks is None else f"{e.decline_lead_weeks:+.0f}"
        lines.append(
            f"| {e.peak:%Y-%m-%d} | {e.trough:%Y-%m-%d} | {100 * e.depth:.1f} "
            f"| {_name(e.at_peak)} | {_name(e.at_known)} | {_name(e.at_trough)} | {lead} "
            f"| {path} |"
        )
    caught = sum(e.decline_lead_weeks is not None for e in eps)
    before = sum(e.decline_lead_weeks is not None and e.decline_lead_weeks <= 0 for e in eps)
    lines += [
        "",
        f"Decline was reached in {caught} of {len(eps)} episodes, {before} of them on or "
        "before the peak week.",
        "",
    ]
    return "\n".join(lines)
