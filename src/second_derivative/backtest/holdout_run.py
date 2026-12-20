"""The holdout run, component by component (phase 4 steps 2 and 4; spec/decisions.md 2026-12-20).

Each component runs the studies of its phase gate on a `Window`: the dry run on training data
(`window.DRY_RUN`) or the holdout itself (`window.holdout(as_of)`, only through
`holdout.open_holdout`). The code path is the training one; only the window differs.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import composite_report as cr
from second_derivative.backtest import gate_report as gr
from second_derivative.backtest import scores_report as sr
from second_derivative.backtest.scorecards import score_labels
from second_derivative.backtest.window import Window
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.provenance import git_hash, library_versions
from second_derivative.scores.config import CategoryTable, ScoresConfig
from second_derivative.store.schema import connect

GATE_SEED = 20261120  # the phase-1 gate's bootstrap seed (`cli.BASELINES_SEED`)


@dataclass(frozen=True)
class MarketScores:
    """The market-score component on one window: Correction and Bear Risk against the §10
    baselines (the phase-1 gate study) and Recession Risk, Bottoming and Rebound against their
    base rate and simple baseline (the phase-2 scores study)."""

    window: Window
    gate: bl.Study
    dropped: list[str]  # look-ahead-risk members left out of the second composite
    scores: list[sr.ScoreResult]
    weekly: pd.DataFrame  # coverage, raw composite and published score per score, per week


def market_scores(
    db: str,
    specs: Mapping[str, IndicatorSpec],
    table: CategoryTable,
    cfg: ScoresConfig,
    window: Window,
    workers: int,
    boot_reps: int = bl.BOOT_REPS,
) -> MarketScores:
    """Return the market-score component on `window`: every feature read as known each week of
    the window's grid, labels as known on its label date, fits by its rule."""
    con = connect(db)
    try:
        features = bl.weekly_features(con, specs, window)
        labels = score_labels(con, window)
    finally:
        con.close()
    grid = bl.grid(window)
    frames: dict[str, pd.Series] = {}
    crs = cr.run(db, specs, cfg, table, grid, workers)
    comp = gr.composite_features(crs, specs, table.weights("correction_risk"),
                                 cfg.correction_risk.min_rank_weeks)  # fmt: skip
    gate = bl.run_study(
        features.join(comp.set_axis(features.index)), labels[list(bl.TARGETS)],
        np.random.default_rng(GATE_SEED), boot_reps, (*bl.BASELINES, *gr.COMPOSITES),
        window=window,
    )  # fmt: skip
    frames["correction_risk:coverage"] = crs.comp.coverage
    frames["correction_risk:composite"] = crs.comp.raw
    frames["correction_risk:score"] = crs.score
    results = []
    for score in sr.SCORES:
        r = cr.run(db, specs, cfg, table, grid, workers, score)
        results.append(sr.study(score, r, cfg.display(score).graded, table.weights(score),
                                features, labels, window))  # fmt: skip
        frames[f"{score}:coverage"] = r.comp.coverage
        frames[f"{score}:composite"] = r.comp.raw
        frames[f"{score}:score"] = r.score
    weekly = pd.DataFrame(frames)
    weekly.index.name = "week"
    return MarketScores(window, gate, gr.lookahead_members(crs, specs), results, weekly)


def _p(v: float) -> str:
    if math.isnan(v):
        return "n/a"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _forecast_rows(results: Sequence[sr.ScoreResult]) -> list[str]:
    rows = [
        "| Score | Forecast | Weeks | Spells | AUC | Log loss (base, simple) | BSS "
        "| DM p vs base | DM p vs simple | Beats both |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for res in results:
        for f in res.forecasts:
            beats = "" if f.name == "simple" else ("yes" if f.passes else "no")
            rows.append(
                f"| {sr.NAMES[res.score]} | {f.name} | {f.weeks} | {f.spells} | {f.auc:.3f} | "
                f"{f.log_loss:.3f} ({f.log_loss_base:.3f}, {f.log_loss_simple:.3f}) | "
                f"{f.bss:+.3f} | {_p(f.dm_p_vs_base)} | {_p(f.dm_p_vs_simple)} | {beats} |"
            )
    return rows


def market_scores_report(
    ms: MarketScores, generated_at: datetime, snapshot: str, command: str
) -> str:
    """Return the component's Markdown report: the gate table for Correction and Bear Risk and
    the forecast table of the other three scores, on the window's sample(s)."""
    w = ms.window
    versions = ", ".join(f"{k} {v}" for k, v in library_versions(("numpy", "pandas")).items())
    fit = (
        f"one frozen fit on the weeks whose label closed before {w.first_test_year}"
        if w.frozen_fit
        else f"refitted each January from {w.first_test_year}"
    )
    lines = [
        f"# Market scores on the {w.name} window",
        "",
        f"Generated by `{command}`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
        f"- Window: grid {w.fit_start} to {w.grid_end}; weeks from {w.first_test_year} scored; "
        f"labels as known on {w.label_as_of}; {fit}.",
        f"- Look-ahead-risk members left out of the second composite: "
        f"{', '.join(f'`{m}`' for m in ms.dropped) or 'none'}.",
        "",
        "Same studies as the phase-1 gate (`reports/phase1_gate.md`) and the phase-2 scores "
        "(`reports/scores_v1.md`); gate rule: lower log loss than the base rate and volatility "
        f"only, one-sided Diebold-Mariano p < {gr.GATE_P:.2f} each.",
    ]
    for sample in w.samples:
        for target in bl.TARGETS:
            cards = [c for c in ms.gate.cards if c.sample == sample and c.target == target]
            if not cards:
                continue
            first = cards[0]
            lines += [
                "",
                f"## {target.replace('_', ' ').title()}, {sample}",
                "",
                f"{first.weeks} weeks, {first.spells} positive spells, base rate "
                f"{first.base_rate:.3f}.",
                "",
                *gr.gate_table(cards),
            ]
    lines += ["", "## Recession Risk, Bottoming and Rebound", "", *_forecast_rows(ms.scores)]
    return "\n".join(lines) + "\n"
