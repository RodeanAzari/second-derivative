"""The holdout run, component by component (phase 4 steps 2 and 4; spec/decisions.md 2026-12-20).

Each component runs the studies of its phase gate on a `Window`: the dry run on training data
(`window.DRY_RUN`) or the holdout itself (`window.holdout(as_of)`, only through
`holdout.open_holdout`). The code path is the training one; only the window differs.
"""

import math
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, datetime
from functools import partial
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from second_derivative.analog import forecast as af
from second_derivative.analog import gate as gt
from second_derivative.analog import library as lib
from second_derivative.analog.events import declines_from_highs
from second_derivative.backtest import baselines as bl
from second_derivative.backtest import composite_report as cr
from second_derivative.backtest import gate_report as gr
from second_derivative.backtest import heldout_markets as hm
from second_derivative.backtest import portfolio_gate as pg
from second_derivative.backtest import recession as rc
from second_derivative.backtest import scorecards as scs
from second_derivative.backtest import scores_report as sr
from second_derivative.backtest import sector_gate as sg
from second_derivative.backtest import sector_ranking as rk
from second_derivative.backtest import sector_scorecards as sec
from second_derivative.backtest import sector_scores_report as ssr
from second_derivative.backtest import simulated as sm
from second_derivative.backtest import simulated_run as sim_run
from second_derivative.backtest import simulated_sector_run as sim_sec
from second_derivative.backtest.controls import drawdown_from_high
from second_derivative.backtest.events_v1_report import grid_of
from second_derivative.backtest.scorecards import score_labels
from second_derivative.backtest.window import Window
from second_derivative.conventions.calendar import trading_days, weekly_grid
from second_derivative.errors import DataError, ValidationError
from second_derivative.indicators.compute import weekly_values
from second_derivative.indicators.schema import IndicatorSpec, SectorScore
from second_derivative.portfolio import engine as en
from second_derivative.portfolio import model as pm
from second_derivative.portfolio import returns as pr
from second_derivative.portfolio.config import ModelPortfolios
from second_derivative.provenance import git_hash, library_versions
from second_derivative.scores import readout as ro
from second_derivative.scores.config import CategoryTable, ScoresConfig
from second_derivative.sectors import inputs as si
from second_derivative.sectors import scores as ss
from second_derivative.sectors.registry import SectorConfig
from second_derivative.store.asof import asof
from second_derivative.store.schema import connect
from second_derivative.validation import scorecard as sc
from second_derivative.validation.international import load_international
from second_derivative.validation.markets import load_markets
from second_derivative.volatility import daily as vd
from second_derivative.volatility import forecast as fc
from second_derivative.volatility import gate as vg
from second_derivative.volatility.config import VolatilityConfig

GATE_SEED = 20261120  # the phase-1 gate's bootstrap seed (`cli.BASELINES_SEED`)
SCORECARD_SEED = 20261121  # the training scorecards' seed (`sd scorecards --seed`)
TRAINING_CARDS = Path("reports/scorecards_v2.csv")  # the training hurdle of each test
# Every pre-registered indicator, as `sd scorecards` selects them.
SCORECARD_STATUSES = ("mvp", "paid", "phase2", "control")
SECTOR_SCORECARD_SEED = 20261202  # the sector training scorecards' seed (both batches)
SECTOR_TRAINING_CARDS = (
    Path("reports/sector_scorecards_v1.csv"), Path("reports/sector_scorecards_v2.csv"),
)  # fmt: skip
# The volatility dry run uses the fit made on 1995-01-01 on 1995-1999: implied volatility
# starts in 1990, so a 1975 fit has nothing to fit (spec/decisions.md 2026-12-20).
VOL_DRY_RUN_REFIT_YEAR = 1995
# Letters from the Accuracy Score (§10c.7 cut-offs), capped by `letter`; the event-count and Monte
# Carlo conditions of A and B are defined for indicators only.
LETTER_CUTS = ((70.0, "A"), (50.0, "B"), (25.0, "C"))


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
        scored = {f.name for f in res.forecasts}
        rows += [
            f"| {sr.NAMES[res.score]} | {name} | 0 | | | not scored: too little history before the "
            "fit, or one outcome only | | | | |"
            for name in ("simple", "composite", *(("graded",) if res.graded else ()))
            if name not in scored
        ]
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
    if ms.gate.filled:
        gaps = ", ".join(f"`{k}` {v}" for k, v in ms.gate.filled.items())
        lines += ["", f"Weeks on which a baseline had no feature and stated the base rate: {gaps}."]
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


@dataclass(frozen=True)
class Volatility:
    """The volatility component: the training-selected rung of each window, frozen at the fit
    of `refit_year`, forecast every session from 1 January of that year to `end`, against the
    step-7 benchmarks, its 80% range coverage, its grade and the level calculator."""

    refit_year: int
    end: date
    published: dict[int, str]
    targets: dict[int, int]  # sessions whose target window closed by `end`, per window
    dm: pd.DataFrame
    coverage: pd.DataFrame
    grades: dict[int, vg.Grade]
    cells: pd.DataFrame
    calculator_dates: int


def decades(first_year: int, end: date) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return [start, stop) periods of ten calendar years from `first_year`, the last cut at
    the day after `end` (the stability periods S of the volatility grade, spec/20)."""
    stop = pd.Timestamp(end) + pd.Timedelta(days=1)
    out = []
    for year in range(first_year, end.year + 1, 10):
        out.append((pd.Timestamp(year, 1, 1), min(pd.Timestamp(year + 10, 1, 1), stop)))
    return out


def letter(accuracy: float, beats_both: bool) -> str:
    """Return the grade letter of an Accuracy Score (0-100): C at most unless the forecast beats
    both benchmarks (owner, spec/decisions.md 2026-12-31)."""
    by_score = next((g for cut, g in LETTER_CUTS if accuracy >= cut), "U")
    return by_score if beats_both or by_score == "U" else "C"


def volatility(
    con: duckdb.DuckDBPyConnection,
    cfg: VolatilityConfig,
    wf: fc.WalkForward,
    refit_year: int,
    end: date,
) -> Volatility:
    """Return the volatility component. `wf` is the training walk-forward (its selection picks
    each window's rung; its fit of `refit_year` is frozen). Weekly inputs come from the live
    path (`fc.mood_only_weekly`: market mood, no Correction Risk or regime), as after 1999."""
    if refit_year not in wf.fits:
        raise ValidationError(f"the walk-forward has no fit made on {refit_year}-01-01")
    fit = wf.fits[refit_year]
    published = {d: c.published for d, c in vd.frozen_from(wf, cfg).chosen.items()}
    start = pd.Timestamp(refit_year, 1, 1)
    sessions = pd.DatetimeIndex(trading_days(start.date(), end)).as_unit("s")
    weekly = fc.mood_only_weekly(con, weekly_grid(date(refit_year - 1, 1, 1), end))
    inputs = fc.load_inputs(con, end, weekly, sessions)
    forecasts = fc.predict(fit, inputs, sessions, cfg)
    targets = fc.window_targets(inputs.returns, sessions, cfg)
    for d, frame in forecasts.items():
        frame["target"] = targets[d].reindex(sessions).to_numpy()
    # Only the models the tests compare: other rungs may lack inputs after 1999.
    models = tuple(sorted({*published.values(), *vg.BENCHMARKS, "vol_implied"}))
    dm = vg.benchmark_tests(forecasts, published, models)
    cov = vg.coverage_tests(forecasts, published, start)
    periods = decades(refit_year, end)
    grades = {
        d: vg.grade(forecasts[d], published[d], d, cov, periods, start, models) for d in published
    }
    dates = vg.grading_dates(sessions, end, start)
    garch = {y: fit.garch for y in sorted({d.year for d in dates})}
    table = vg.calculator_table(dates, inputs, forecasts, published, garch, cfg)
    return Volatility(
        refit_year, end, published,
        {d: int(f["target"].notna().sum()) for d, f in forecasts.items()},
        dm, cov, grades, vg.score_cells(table), len(dates),
    )  # fmt: skip


def _frame_rows(frame: pd.DataFrame) -> list[str]:
    """Return a DataFrame as a Markdown table: p values (columns `p`, `p_*`) as `_p` writes
    them, other floats with three decimals and their sign."""

    def cell(col: str, v: object) -> str:
        if isinstance(v, float):
            return _p(v) if col == "p" or col.startswith("p_") else f"{v:.3f}"
        return str(v)

    cols = [str(c) for c in frame.columns]
    rows = [f"| {' | '.join(cols)} |", f"|{'---|' * len(cols)}"]
    rows += [
        f"| {' | '.join(cell(c, v) for c, v in zip(cols, r, strict=True))} |"
        for r in frame.itertuples(index=False)
    ]
    return rows


def volatility_report(v: Volatility, generated_at: datetime, snapshot: str, command: str) -> str:
    """Return the volatility component's Markdown report."""
    versions = ", ".join(f"{k} {v_}" for k, v_ in library_versions(("numpy", "pandas")).items())
    beats = v.dm.groupby("window")["beats"].all()
    grades = pd.DataFrame([
        {"window": d, "outside 80% range": g.outside_share, "Cv": g.cv, "skill": g.skill,
         "skill (10th pct)": g.skill_10, "Q": g.q, "S": g.s, "accuracy": g.accuracy,
         "beats both": bool(beats[d]), "letter": letter(g.accuracy, bool(beats[d]))}
        for d, g in v.grades.items()
    ])  # fmt: skip
    lines = [
        f"# Volatility forecasts, fit of {v.refit_year}-01-01, {v.refit_year} to {v.end}",
        "",
        f"Generated by `{command}`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
        "- Published rung per window (training selection): "
        + ", ".join(f"{d} days `{m}`" for d, m in v.published.items()),
        "- Sessions with a closed target window: "
        + ", ".join(f"{d} days {n}" for d, n in v.targets.items()),
        f"- Level calculator: {v.calculator_dates} Friday dates.",
        "",
        "Same tests as the phase-3d gate (`reports/volatility_gate.md`) on rows where the "
        "published rung, `vol_ewma`, `vol_garch`, `vol_implied` and the target exist; weekly "
        "inputs from the live path (no Correction Risk or regime after 1999, so "
        "`vol_har_iv_x` has no forecast). Grade: S over decades; letter from the Accuracy "
        "Score (A >= 70, B >= 50, C >= 25), C at most unless both benchmarks are beaten.",
        "",
        "## Published rung against the benchmarks (Diebold-Mariano on QLIKE)",
        "",
        *_frame_rows(v.dm),
        "",
        "## 80% range coverage (non-overlapping windows)",
        "",
        *_frame_rows(v.coverage),
        "",
        "## Grade",
        "",
        *_frame_rows(grades),
        "",
        "## Level calculator (Brier skill by level and window)",
        "",
        *_frame_rows(v.cells.reset_index()),
    ]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Portfolio:
    """The portfolio component on one window: the phase-3c-i gate study (unconditioned engine
    only) on the month-end origins of the window."""

    window: Window
    frame: pd.DataFrame  # `portfolio_gate.run` rows, variants engine and vol_scaling
    names: dict[str, str]  # series id -> name, the deciding portfolios first
    deciding: tuple[str, ...]
    notes: list[str]
    verdict: pg.Verdict


def portfolio_origins(index: pd.DatetimeIndex, window: Window) -> pd.DatetimeIndex:
    """Return the month-end origins of `window`: the last trading day of each month of `index`
    from 1 January of its first scored year to its label date."""
    ends = pg.origin_dates(index, pd.Timestamp(window.label_as_of))
    return ends[ends >= pd.Timestamp(window.first_test_year, 1, 1)]


def portfolio(
    con: duckdb.DuckDBPyConnection, cfg: ModelPortfolios, window: Window, workers: int
) -> Portfolio:
    """Return the portfolio component on `window`: each origin's forecasts from the returns
    known at its close, outcomes from the returns known on the window's label date
    (spec/decisions.md 2026-12-20, part 4). The conditioned variant is not run."""
    shown = cfg.shown()
    portfolios = (*shown, pg.MARKET_INDEX)
    spread = cfg.financing.loan_spread_pct_points
    end = window.label_as_of
    assets_end = pr.asset_returns(con, end)
    closes = asof(con, pr.SP500, end)["value"]
    inputs = []
    for o in portfolio_origins(pd.DatetimeIndex(assets_end.index), window):
        try:
            bill = pr.bill_rate_pct(con, o.date())
        except DataError:
            bill = math.nan  # no bill rate published yet
        inputs.append(pg.OriginInput(o, pr.asset_returns(con, o.date()), bill, math.nan))
    day_lab, day_ends = pg.day_labels(closes)
    settings = en.EngineSettings()
    ctx = pg.Context(
        realised={p.id: pm.portfolio_returns(assets_end, p, spread) for p in portfolios},
        labels=day_lab,
        label_ends=day_ends,
        walk=pg.walk_drawdowns(
            settings.paths, list(en.HORIZONS.values()), np.random.default_rng(en.DEFAULT_SEED)
        ),
        spread_pct_points=spread,
        conditioned=(),
        bonds=tuple(p.id for p in shown if "treasury_10y" in p.weights),
        settings=settings,
        seed=en.DEFAULT_SEED,
    )
    frame, notes = pg.run(inputs, portfolios, ctx, workers)
    deciding = tuple(p.id for p in shown)
    return Portfolio(
        window, frame, {p.id: p.name for p in portfolios}, deciding, notes,
        pg.verdict(frame, deciding),
    )  # fmt: skip


def portfolio_report(p: Portfolio, generated_at: datetime, snapshot: str, command: str) -> str:
    """Return the portfolio component's Markdown report: verdict, coverage per series and
    horizon, the Holm-adjusted deciding tests and the volatility-scaling comparison."""
    w, v = p.window, p.verdict
    versions = ", ".join(f"{k} {x}" for k, x in library_versions(("numpy", "pandas")).items())
    eng = pg.cells(p.frame, pg.ENGINE)
    vol = {(c.series, c.horizon): c for c in pg.cells(p.frame, pg.VOL)}
    t = v.engine_tests
    lines = [
        f"# Portfolio drawdown forecasts on the {w.name} window",
        "",
        f"Generated by `{command}`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
        f"- Window: month-end origins from {w.first_test_year}, each scored when its horizon "
        f"closes with every return known on {w.label_as_of} (outcomes as known then).",
        "",
        "Same study as the phase-3c-i gate (`reports/phase3c_gate.md`), unconditioned engine "
        "only (the conditioned variant was not adopted). Gate rule: none of the Kupiec and "
        "Christoffersen tests of the 90th-percentile worst drawdown rejects at "
        f"{pg.GATE_ALPHA:.0%} after Holm.",
        "",
        "## Result",
        "",
        f"- **Coverage rule: {'met' if v.engine_met else 'not met'}.** "
        f"{int((~t['rejects']).sum())} of {len(t)} deciding tests do not reject. "
        f"Rejected: {pg.rejected(t)}.",
        "",
        "## Coverage by series and horizon",
        "",
        *pg.cell_table(eng, p.names),
        "",
        "## Deciding tests, Holm-adjusted",
        "",
        "| Series | Horizon | Test | p | Holm p | Rejects at 5% |",
        "|---|---|---|---|---|---|",
    ]
    for s, h, name, pv, ph, rej in zip(t["series"], t["horizon"], t["test"],
                                       t["p"].to_numpy("float64"), t["p_holm"].to_numpy("float64"),
                                       t["rejects"], strict=True):  # fmt: skip
        lines.append(f"| {s} | {h} | {name} | {_p(float(pv))} | {_p(float(ph))} "
                     f"| {'**yes**' if rej else 'no'} |")  # fmt: skip
    lines += [
        "",
        "## Against the volatility-scaling benchmark (reported)",
        "",
        "| Series | Horizon | Engine pinball x100 | Vol scaling pinball x100 "
        "| Vol-scaling hits > 90th |",
        "|---|---|---:|---:|---:|",
    ]
    for c in eng:
        b = vol[(c.series, c.horizon)]
        lines.append(f"| {c.series} | {c.horizon} | {c.pinball * 100:.2f} "
                     f"| {b.pinball * 100:.2f} | {b.hits90 / b.n:.1%} |")  # fmt: skip
    lines += ["", "| Series | Engine minus vol scaling, x100 | DM p (engine lower) | Origins |",
              "|---|---:|---:|---:|"]  # fmt: skip
    for s in p.names:
        d, pv, n = pg.pooled_dm(p.frame, s, pg.ENGINE, pg.VOL)
        lines.append(f"| {s} | {d * 100:+.3f} | {_p(pv)} | {n} |")
    lines += ["", "## Series", ""]
    lines += [f"- `{k}`: {n}" + ("" if k in p.deciding else " (reported, not deciding)")
              for k, n in p.names.items()]  # fmt: skip
    if p.notes:
        lines += ["", "## Skipped", ""] + [f"- {n}" for n in p.notes]
    lines += ["", "Information only. Not investment advice."]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Analogs:
    """The analog component on one window: the phase-3 gate's tests run forward at the shown
    engine's setting."""

    window: Window
    result: gt.GateResult
    candidate_weeks: int  # weeks from the first scored year with a settled outcome
    skipped: list[tuple[pd.Timestamp, str]]
    censored_share: float  # share of candidate rows whose 12-month outcome is cut
    blend: float
    min_similarity: float


def score_panel(
    db: str,
    specs: Mapping[str, IndicatorSpec],
    table: CategoryTable,
    cfg: ScoresConfig,
    window: Window,
    workers: int,
) -> pd.DataFrame:
    """Return the analog engine's weekly score panel on `window`'s grid, built as `sd readouts`
    builds the score cache (`library.read_score_cache`), each value as known that week."""
    with tempfile.TemporaryDirectory() as tmp:
        # `library.SCORES`, typed for `composite_report.run`.
        for score in ("correction_risk", "recession_risk", "bottoming", "rebound"):
            r = cr.run(db, specs, cfg, table, bl.grid(window), workers, score)
            ro.save_outputs(r, Path(tmp) / f"{score}.parquet")
        return lib.read_score_cache(Path(tmp))


def analogs(
    con: duckdb.DuckDBPyConnection,
    panel: pd.DataFrame,
    window: Window,
    workers: int,
    blend: float = af.DEFAULT_BLEND,
    min_similarity: float = af.DEFAULT_MIN_SIMILARITY,
) -> Analogs:
    """Return the analog component on `window` (spec/decisions.md 2026-12-20, part 5): S&P 500
    closes and the NBER flag as known on the label date, candidates as known each test week."""
    end = pd.Timestamp(window.label_as_of)
    spx = asof(con, pr.SP500, window.label_as_of)["value"]
    usrec = asof(con, "fred:USREC", window.label_as_of)["value"]
    spx.index = pd.DatetimeIndex(spx.index).as_unit("s")
    usrec.index = pd.DatetimeIndex(usrec.index)
    grid = grid_of(spx)
    settled = gt.gate_weeks(grid, end)
    candidates = settled[settled >= pd.Timestamp(window.first_test_year, 1, 1)]
    weeks = candidates[candidates.isin(panel.index)]
    rows, skipped = gt.gather_rows(panel, spx, usrec, grid, weeks, workers, end)
    for col in ("as_of", "week", "peak", "trough", "recovery", "window_start", "window_end"):
        rows[col] = pd.to_datetime(rows[col]).dt.as_unit("s")
    test = pd.DatetimeIndex(rows["as_of"].unique()).sort_values().as_unit("s")
    outcomes = pd.Series(gt.further_declines(spx, grid, test), index=test)
    folds = pd.Series(gt.assign_folds(test, declines_from_highs(spx, lib.MIN_DEPTH)), index=test)
    base = gt.base_rate_outcomes(rows, spx, grid)
    result = gt.forward_evaluate(
        rows, outcomes, folds, base, np.random.default_rng(gt.SEED), blend, min_similarity
    )
    skipped += [
        (pd.Timestamp(w), "no score history yet") for w in candidates[~candidates.isin(panel.index)]
    ]
    return Analogs(
        window, result, len(candidates), sorted(skipped), float(rows["censored"].mean()),
        blend, min_similarity,
    )  # fmt: skip


def analogs_report(a: Analogs, generated_at: datetime, snapshot: str, command: str) -> str:
    """Return the analog component's Markdown report: coverage and skill against the base-rate
    analog forecast, with the gate's pass rules."""
    w, r = a.window, a.result
    versions = ", ".join(f"{k} {x}" for k, x in library_versions(("numpy", "pandas")).items())
    lo, hi = r.coverage80_interval
    folds = r.weeks["fold"].nunique()
    fell_back = float(r.weeks["fallback"].mean())
    lines = [
        f"# Analog forecasts on the {w.name} window",
        "",
        f"Generated by `{command}`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
        f"- Window: weeks from {w.first_test_year} whose 52-week outcome is settled by "
        f"{w.label_as_of}; candidates as known each week; blend {a.blend:g}, minimum "
        f"similarity {a.min_similarity:g} (the engine as shown).",
        f"- Test weeks: {len(r.weeks)} of {a.candidate_weeks} ({len(a.skipped)} skipped), "
        f"{folds} folds; {fell_back:.1%} fell back to the base rate (fewer than "
        f"{af.MIN_MATCHES} matches); {a.censored_share:.1%} of candidate rows have a cut "
        "12-month outcome.",
        "",
        "Same target, benchmark and tests as the phase-3 gate (`reports/phase3_gate.md`), run "
        "forward (no leave-one-out, no grid choice).",
        "",
        "## Result",
        "",
        f"- **Coverage: {'met' if r.coverage_pass else 'not met'}.** The 80% range held "
        f"{r.coverage80:.1%} of outcomes (95% interval {lo:.1%} - {hi:.1%}; rule: "
        f"{gt.COVERAGE_BAND[0]:.0%}-{gt.COVERAGE_BAND[1]:.0%} with the interval containing "
        f"{gt.NOMINAL_COVERAGE:.0%}). The 50% range held {r.coverage50:.1%}; the base rate's "
        f"80% range held {r.base_coverage80:.1%}.",
        f"- **Skill: {'met' if r.skill_pass else 'not met'}.** Mean pinball loss x100: analog "
        f"{r.loss_analog * 100:.3f}, base rate {r.loss_base * 100:.3f}; fold-clustered DM "
        f"mean difference {r.dm_mean * 100:+.3f}, t {r.dm_stat:.2f}, one-sided p "
        f"{_p(r.dm_p)} (rule: lower loss and p < {gt.DM_LEVEL:.2f}).",
    ]
    if a.skipped:
        reasons = pd.Series([s for _, s in a.skipped]).value_counts()
        lines += ["", "## Skipped weeks", ""]
        lines += [f"- {reason}: {n}" for reason, n in reasons.items()]
    lines += ["", "Information only. Not investment advice."]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Scorecards:
    """The scorecard component on one window: one row per indicator (or control) x score, from
    `scorecard.finish_holdout`."""

    window: Window
    frame: pd.DataFrame
    surrogates_by_tier: dict[str, int]
    boot_reps: int
    descriptive_paths: int = sim_run.DESCRIPTIVE_PATHS


def scorecards(
    db: str,
    specs: Mapping[str, IndicatorSpec],
    window: Window,
    workers: int,
    hurdles: Mapping[tuple[str, str], bool],
    seed: int = SCORECARD_SEED,
    counts: tuple[sc.Settings, dict[str, int]] | None = None,
) -> Scorecards:
    """Return the scorecard component on `window` (spec/decisions.md 2026-12-20, part 6):
    features as known each week on the window's grid, labels as known on its label date, the
    full card for the tests that passed their training hurdle, the descriptive part for the
    rest. `specs`: the pre-registered indicators that can be tested. `counts`: Monte Carlo
    settings and draws per tier of a rehearsal, instead of the frozen ones."""
    con = connect(db)
    try:
        first = pd.Timestamp(window.first_test_year - 2, 1, 1)
        common = scs.common_inputs(con, window, first, pd.Timestamp(window.label_as_of))
        spx = asof(con, pr.SP500, window.label_as_of)["value"]
    finally:
        con.close()
    testable = [s for s in specs.values() if scs.not_tested(s) is None]
    prepared: dict[str, scs.Prepared | str] = {
        k: r for k, s in specs.items() if (r := scs.not_tested(s)) is not None
    }
    prepared |= scs.prepare_all(
        db, common, testable, load_international(), load_markets(), workers, with_pool=False
    )
    settings, by_tier = counts or scs.frozen_settings()
    drawdown = drawdown_from_high(spx, pd.DatetimeIndex(common.grid))
    controls = scs.control_jobs(prepared, common, drawdown, settings, seed, by_tier)
    con = connect(db)
    try:
        study = sim_run.build_study(con, prepared, common, by_tier, settings.noise_reps, seed,
                                    window, {k for k, v in hurdles.items() if v})  # fmt: skip
    finally:
        con.close()
    nulls = sim_run.run_study(study, workers, garch_paths=0)
    no_paths = {(i, s): why for i, why in study.skipped.items() for s in sm.PRICE_SCORES}
    jobs, idle = scs.holdout_jobs(prepared, specs, common, settings, seed, by_tier, controls,
                                  hurdles, nulls, no_paths)  # fmt: skip
    run = partial(scs.run_holdout_job, first_test_year=window.first_test_year)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cards = list(pool.map(run, jobs, chunksize=1))
    frame = sc.finish_holdout([*cards, *idle])
    frame = frame.sort_values(["control", "score", "indicator"], kind="stable")
    return Scorecards(window, frame.reset_index(drop=True), by_tier, settings.boot_reps)


def _num(v: object, fmt: str = ".3f") -> str:
    x = float(v)  # type: ignore[arg-type]  # a frame cell
    return "-" if math.isnan(x) else format(x, fmt)


def _num_p(v: object) -> str:
    return _p(float(v))  # type: ignore[arg-type]  # a frame cell


DETECTION_NOTE = (
    "- Coincident indicators are graded on detecting a recession under way, not on forecasting "
    "one: their grade gives no weight in Recession Risk (spec/decisions.md 2026-12-27)."
)


def scorecards_report(
    sc_: Scorecards,
    generated_at: datetime,
    snapshot: str,
    command: str,
    heading: str = "Indicator scorecards",
    design: str = "2026-12-20, part 6",
    seed: int = SCORECARD_SEED,
    hurdles_from: str = f"`{TRAINING_CARDS}`",
) -> str:
    """Return a scorecard component's Markdown report (the market indicators by default, the
    sector panels with the sector arguments): the full cards with their grades, the controls'
    check, and the descriptive part of every other test."""
    w, f = sc_.window, sc_.frame
    versions = ", ".join(f"{k} {x}" for k, x in library_versions(("numpy", "pandas")).items())
    tiers = ", ".join(f"{k} {v}" for k, v in sorted(sc_.surrogates_by_tier.items()))
    tested = f[f["status"] == "tested"]
    full = tested[tested["full"].astype(bool)]
    real_full = full[full["control"] == ""]
    real = tested[tested["control"] == ""]
    pos = full[full["control"] == "positive"]
    neg = tested[tested["control"] == "negative"]
    neg_share = float((neg["p"] < 0.05).mean()) if len(neg) else math.nan
    graded = ", ".join(
        f"`{i}` ({s}) {g}"
        for i, s, g in zip(real_full["indicator"], real_full["score"], real_full["grade"],
                           strict=True)
    ) or "none"  # fmt: skip
    lines = [
        f"# {heading} on the {w.name} window",
        "",
        f"Generated by `{command}`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
        f"- Window: weeks from {w.first_test_year} with feature and label known (labels as "
        f"known on {w.label_as_of}); frozen Firth fit on the weeks from {sc.FIT_FROM} whose "
        f"label closed before {w.first_test_year}.",
        f"- Monte Carlo: IAAFT surrogates per tier ({tiers}; tier N uses A's), {sc_.boot_reps} "
        "block and episode bootstrap draws; seed "
        f"{seed}; training hurdles from {hurdles_from}.",
        "",
        "- Simulated markets (spec/decisions.md 2026-12-24): real data to "
        f"{w.first_test_year - 1}, then days redrawn from the window; as many paths as "
        "surrogates for a full card, "
        f"{min(sc_.descriptive_paths, *sc_.surrogates_by_tier.values())} for the others.",
        "",
        f"Design: `spec/decisions.md` {design}. Full card (Accuracy Score, noise "
        "line, LOEO, grade with the holdout Monte Carlo p) for the tests that passed their "
        "tier hurdle in training; every other test is capped at 20 by §10c.7 gate 2 and shows "
        "the descriptive part only. p is the larger of the surrogate p and, for an indicator made "
        "from the same prices as its label, the p against simulated markets (`p sim.`).",
        "",
        "## Result",
        "",
        f"- Full cards: {len(real_full)} indicators, grades {graded}.",
        f"- Positive controls (must earn a grade): {int((pos['grade'] != 'U').sum())} of "
        f"{len(pos)} graded.",
        f"- Negative controls: {_num(neg_share, '.1%')} with holdout p < 0.05 "
        f"({len(neg)} tested; about 5% expected).",
        *([DETECTION_NOTE] if (real["timing"] == "coincident").any() else []),
        "",
        "## Full cards",
        "",
        "| Indicator | Score | Events | AUC (interval) | p | p sim. | AUC10 | BSS10 | J10 | S | R "
        "| Noise line | LOEO | Accuracy | Grade | Gates |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for r in full.itertuples(index=False):
        lo = "rests on one episode" if r.rests_on_one_episode else ("survives" if r.loeo_run
                                                                     else "not run")  # fmt: skip
        lines.append(
            f"| `{r.indicator}` | {r.score} | {r.n_events} | {_num(r.auc)} ({_num(r.auc_lo)} - "
            f"{_num(r.auc_hi)}) | {_num_p(r.p)} | {_num_p(r.p_sim)} | {_num(r.auc10)} "
            f"| {_num(r.bss10, '+.3f')} | {_num(r.j10, '+.3f')} | {_num(r.stability, '.2f')} "
            f"| {_num(r.replication, '.0f')} "
            f"| {_num(r.noise_line, '.1f')} | {lo} | {_num(r.accuracy, '.1f')} | {r.grade} "
            f"| {r.gates} |"
        )
    lines += [
        "",
        "## Descriptive part (capped by training)",
        "",
        "| Indicator | Score | Events | AUC (interval) | p | p sim. | BSS | Hit rate "
        "| False alarms |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in tested[~tested["full"].astype(bool)].itertuples(index=False):
        lines.append(
            f"| `{r.indicator}` | {r.score} | {r.n_events} | {_num(r.auc)} ({_num(r.auc_lo)} - "
            f"{_num(r.auc_hi)}) | {_num_p(r.p)} | {_num_p(r.p_sim)} | {_num(r.bss, '+.3f')} "
            f"| {_num(r.hit_rate, '.2f')} | {_num(r.false_alarm, '.2f')} |"
        )
    lenient = tested[tested["no_paths"] != ""]
    if len(lenient):
        lines += [
            "", "## Price-based without simulated markets", "",
            "Their p is the surrogate p alone, which is too small for an indicator made from the "
            "label's own prices.", "",
        ]  # fmt: skip
        rows = zip(lenient["indicator"], lenient["score"], lenient["no_paths"], strict=True)
        lines += [f"- `{i}` ({s}): {why}" for i, s, why in rows]
    out = tested["sim_left_out"].to_numpy(dtype="int64")
    if out.any():
        k = int(np.argmax(out / np.maximum(out + tested["sim_paths"].to_numpy(dtype="int64"), 1)))
        name, score = str(tested["indicator"].iloc[k]), str(tested["score"].iloc[k])
        total = int(out[k]) + int(tested["sim_paths"].iloc[k])
        lines += ["", f"Simulated paths with fewer than {sc.MIN_EVENTS} events are left out: at "
                  f"most {out[k]} of {total} (`{name}`, {score})."]  # fmt: skip
    idle = f[f["status"] != "tested"]
    if len(idle):
        lines += ["", "## Not scored", ""]
        rows = zip(idle["indicator"], idle["score"], idle["status"], strict=True)
        lines += [f"- `{i}` ({s}): {st}" for i, s, st in rows]
    lines += ["", "Information only. Not investment advice."]
    return "\n".join(lines) + "\n"


# ---- sectors (spec/decisions.md 2026-12-21, part 7a)


@dataclass(frozen=True)
class Sectors:
    """The sector component on one window: the phase-3b gate study per tested sector."""

    window: Window
    results: list[sg.SectorResult]
    names: dict[str, str]  # tested sector id -> name, in test order
    unscored: dict[str, str]  # sector id -> why it has no scored week
    lookahead: list[str]  # look-ahead-risk members left out of the second score


def sectors(
    db: str,
    specs: Mapping[str, IndicatorSpec],
    sector_specs: Mapping[str, IndicatorSpec],
    table: CategoryTable,
    cfg: ScoresConfig,
    sector_list: Sequence[SectorConfig],
    thresholds: Mapping[str, float],
    window: Window,
    workers: int,
    boot_reps: int = bl.BOOT_REPS,
) -> Sectors:
    """Return the sector component on `window`: market Correction Risk on the window's grid,
    each tested sector's Correction Risk rebuilt from its members' features as known each week
    of the sector grid, labels from the sector data of `sector_scorecards.LABEL_DATE` cut at
    the window's label date, and the phase-3b gate study with the window's fits."""
    score: SectorScore = "sector_correction_risk"
    source = ss.MARKET_SOURCE[score]
    dates = pd.DatetimeIndex(bl.grid(window)).as_unit("s")
    sector_grid = sec.grid(window.grid_end)
    sector_dates = pd.DatetimeIndex(sector_grid).as_unit("s")
    r = cr.run(db, specs, cfg, table, bl.grid(window), workers)
    with tempfile.TemporaryDirectory() as tmp:
        ro.save_outputs(r, Path(tmp) / f"{source}.parquet")
        market = lib.read_score_cache(Path(tmp), (source,))
    pct = r.pct.astype("float64")
    pct.index = pd.DatetimeIndex(pct.index).as_unit("s")
    weights = table.weights(source)
    la_market = [m.id for m in r.members if specs[m.id].lookahead_risk]
    clean_market = sg.market_categories(pct, r.members, weights, la_market)
    cats = [c.removeprefix("market:") for c in ss.market_inputs(market, source).columns]
    scfg = ss.load_config(sector_specs)
    tested = sec.testable(sector_list)
    need = {i: sector_specs[i] for i in scfg.members[score]}
    feats = sec.features(db, need, sector_list, sector_grid, workers)
    con = connect(db)
    try:
        inputs = sec.load_sector_inputs(con, tested, thresholds, sector_dates, window.label_as_of)
        market_level = si.market_level(con, sec.LABEL_DATE)
        levels = {c.id: si.sector_level(con, c, sec.LABEL_DATE) for c in tested}
    finally:
        con.close()
    market_score = market[source].reindex(dates)
    rng = np.random.default_rng(GATE_SEED)
    results: list[sg.SectorResult] = []
    unscored: dict[str, str] = {}
    la_sector: set[str] = set()
    for c in tested:
        d, x = ssr.inputs(c, score, scfg, sector_specs, market, table, feats, sector_dates)
        run = ss.run(d, x, scfg.min_rank_weeks, c.id, score)
        clean, drop = sg.without_lookahead(c, score, scfg, sector_specs, cats, weights, run,
                                           clean_market)  # fmt: skip
        la_sector |= set(drop)
        f = sg.gate_features(run.published, clean.published, levels[c.id], market_level,
                             market_score, dates)  # fmt: skip
        y = pd.Series(inputs[c.id].labels[score], index=sector_dates).reindex(dates)
        try:
            _, out = sg.study(c.id, y, f, rng, boot_reps, window)
        except DataError as exc:
            unscored[c.id] = str(exc)
            continue
        results += out
    return Sectors(window, results, {c.id: c.name for c in tested}, unscored,
                   sorted({*la_market, *la_sector}))  # fmt: skip


def sectors_report(s: Sectors, generated_at: datetime, snapshot: str, command: str) -> str:
    """Return the sector component's Markdown report: the phase-3b gate rule on the window
    (a sector with no scored week counts as not passing)."""
    w = s.window
    versions = ", ".join(f"{k} {x}" for k, x in library_versions(("numpy", "pandas")).items())
    sample = next(iter(w.samples))
    main = [r for r in s.results if r.sample == sample]
    n = len(s.names)
    need = n // 2 + 1
    passed = [r for r in main if r.passes()]
    two = [r for r in main if r.passes((sg.BASE, sg.MA200))]
    no_la = [r for r in main if r.passes(no_la=True)]
    fit = "one frozen fit" if w.frozen_fit else "fits refitted each January"
    lines = [
        f"# Sector Correction Risk on the {w.name} window",
        "",
        f"Generated by `{command}`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
        f"- Window: weeks from {w.first_test_year} with a closed label ({sample}); {fit} on "
        f"the weeks from {w.fit_start.year} whose label closed before {w.first_test_year}; "
        f"sector data as known on {sec.LABEL_DATE}, labels cut at {w.label_as_of}.",
        "- Ken French industry data, internal research only (owner, 2026-12-01).",
        "",
        "Design: `spec/decisions.md` 2026-12-21, part 7a (the phase-3b gate study of "
        "`reports/phase3b_gate.md` with only the window moved).",
        "",
        "## Result",
        "",
        f"- **Gate: {'met' if len(passed) >= need else 'not met'}.** Sector Correction Risk "
        f"beats the sector base rate, the sector 200-day rule and market Correction Risk x "
        f"sector beta (log loss, one-sided DM p < {sg.GATE_P:.2f}) in **{len(passed)} of "
        f"{n}** tested sectors; the gate needs more than half ({need}).",
        f"- Against the base rate and the 200-day rule only: {len(two)} of {n}.",
        f"- Without the look-ahead-risk members: {len(no_la)} of {n}.",
        "- Sectors that pass: " + (", ".join(s.names[r.sector] for r in passed) or "none") + ".",
        "",
        "## Each sector",
        "",
        "| Sector | Weeks (not scored) | Spells | Base rate | Score | Score w/o LA | Base "
        "| 200-day | Market x beta | p vs base | p vs 200-day | p vs market x beta "
        "| AUC score | Pass | Pass w/o LA |",
        "|---|" + "---|" * 14,
    ]
    for r in main:
        ll = r.log_loss
        lines.append(
            f"| {s.names[r.sector]} | {r.weeks} ({r.dropped}) | {r.spells} | "
            f"{r.base_rate:.2f} | {ll[sg.SCORE]:.3f} | {ll[sg.NO_LA]:.3f} | {ll[sg.BASE]:.3f} | "
            f"{ll[sg.MA200]:.3f} | {ll[sg.BETA]:.3f} | {_p(r.p_vs[sg.BASE])} | "
            f"{_p(r.p_vs[sg.MA200])} | {_p(r.p_vs[sg.BETA])} | {r.auc[sg.SCORE]:.2f} | "
            f"{'yes' if r.passes() else 'no'} | {'yes' if r.passes(no_la=True) else 'no'} |"
        )
    fails = [(r.sector, k) for r in main for k in r.failed]
    lines += ["", "## Not scored", ""]
    lines += [f"- {s.names[k]}: {why}" for k, why in s.unscored.items()]
    lines += [f"- {s.names[k]}: {sg.NAMES[f]} has no fit" for k, f in fails]
    if not s.unscored and not fails:
        lines.append("- none")
    lines += [
        "",
        "Look-ahead-risk members left out of the second score: "
        + (", ".join(f"`{i}`" for i in s.lookahead) or "none")
        + ".",
        "",
        "Information only. Not investment advice.",
    ]
    return "\n".join(lines) + "\n"


def sector_scorecards(
    db: str,
    sector_specs: Mapping[str, IndicatorSpec],
    sector_list: Sequence[SectorConfig],
    thresholds: Mapping[str, float],
    window: Window,
    workers: int,
    hurdles: Mapping[tuple[str, str], bool],
    seed: int = SECTOR_SCORECARD_SEED,
    counts: tuple[sc.Settings, dict[str, int]] | None = None,
) -> Scorecards:
    """Return the sector scorecards on `window` (spec/decisions.md 2026-12-21, part 7b): both
    training batches rebuilt (features as known each week on the sector grid to the window's
    last week, labels cut at its label date, each batch's controls with the training seed),
    the full card for the tests that passed their training hurdle, the descriptive part for
    the rest. `counts` as in `scorecards`."""
    tested = sec.testable(sector_list)
    g = sec.grid(window.grid_end)
    dates = pd.DatetimeIndex(g)
    con = connect(db)
    try:
        inputs = sec.load_sector_inputs(con, tested, thresholds, dates, window.label_as_of)
    finally:
        con.close()
    feats = sec.features(db, sector_specs, sector_list, g, workers)
    settings, by_tier = counts or scs.frozen_settings()
    settings = replace(settings, loeo_first_break=True)  # owner, 2026-12-03 (both batches)
    jobs: list[sec.HoldoutPanelJob] = []
    idle: list[sc.HoldoutCard] = []
    every = {
        (i, str(score)): sec.build_panel(spec, score, feats, inputs, dates)
        for i, spec in sector_specs.items()
        for score in sorted({k for signs in spec.sector_feeds.values() for k in signs})
    }
    con = connect(db)
    try:
        study = sim_sec.build_study(con, every, sector_specs, tested, thresholds, by_tier, settings,
                                    seed, window, {k for k, v in hurdles.items() if v})  # fmt: skip
    finally:
        con.close()
    nulls = sim_sec.run_study(study, workers)
    for batch, control_scores in sec.BATCH_CONTROL_SCORES.items():
        panels = {k: p for k, p in every.items() if sec.in_batch(*k, batch)}
        cards, pj = sec.panel_jobs(panels, sector_specs, inputs, dates, settings, by_tier, seed,
                                   control_scores, nulls)  # fmt: skip
        j, rest = sec.holdout_jobs(cards, pj, hurdles)
        jobs += j
        idle += rest
    run = partial(sec.run_holdout_job, first_test_year=window.first_test_year)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(run, jobs, chunksize=1))
    frame = sc.finish_holdout([*done, *idle])
    frame = frame.sort_values(["control", "score", "indicator"], kind="stable")
    return Scorecards(window, frame.reset_index(drop=True), by_tier, settings.boot_reps)


def sector_scorecards_report(
    sc_: Scorecards, generated_at: datetime, snapshot: str, command: str
) -> str:
    """Return the sector scorecards' Markdown report (the scorecard report's layout)."""
    cards = " and ".join(f"`{p}`" for p in SECTOR_TRAINING_CARDS)
    return scorecards_report(sc_, generated_at, snapshot, command, "Sector scorecards",
                             "2026-12-21, part 7b", SECTOR_SCORECARD_SEED, cards)  # fmt: skip


def heldout_markets_report(
    h: hm.HeldoutMarkets, generated_at: datetime, snapshot: str, command: str
) -> str:
    """Return the held-out markets component's Markdown report (part 8): thresholds, each
    indicator's pooled and per-market result, the controls' check, and the raw files."""
    w = h.window
    versions = ", ".join(f"{k} {x}" for k, x in library_versions(("numpy", "pandas")).items())
    ind = [r for r in h.results if r.kind == "indicator"]
    pos = [r for r in h.results if r.kind == "positive"]
    neg = [r for r in h.results if r.kind == "negative" and r.status == "tested"]
    pos_ok = sum(1 for r in pos if r.status == "tested" and r.p < 0.05 and r.auc > 0.5)
    neg_share = sum(1 for r in neg if r.p < 0.05) / len(neg) if neg else math.nan
    who = ("the discovery markets standing in (dry run; already trained on)" if h.stand_in
           else "the held-out markets")  # fmt: skip
    lines = [
        f"# Held-out markets on the {w.name} window",
        "",
        f"Generated by `{command}`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
        f"- Markets: {who}: {', '.join(h.codes)}. Whole history (owner, 2026-12-22): every "
        f"month with feature and label known, labels as known on {w.label_as_of}.",
        f"- FRED rows stamped by the ALFRED rule with a {hm.LAG_FLOOR_DAYS}-day lag floor, in "
        "an in-memory store (nothing written to the main store).",
        f"- Monte Carlo: IAAFT surrogates {h.surrogates} (tier A), {h.boot_reps} calendar-block "
        f"bootstrap draws; seed {hm.HELDOUT_SEED}.",
        "",
        "Design: `spec/decisions.md` 2026-12-22, part 8. No grade changes: none of the full-card "
        "tests has an international version, and the rest are capped by training.",
        "",
        "## Result",
        "",
        f"- Positive control (must reach pooled p < 0.05): {pos_ok} of {len(pos)}.",
        f"- Negative controls: {_pct(neg_share)} with pooled p < 0.05 ({len(neg)} draws; about "
        "5% expected).",
        "",
        "## Thresholds",
        "",
        "| Market | Index from | Volatility 1970-1999 | T_m |",
        "|---|---|---:|---:|",
        *(f"| {m.code} | {m.first_month} | {m.vol:.3f} | {m.threshold:.0%} |"
          for m in h.labels.values()),
        "",
        "## Pooled, per indicator",
        "",
        "| Indicator | Markets | Events | n_eff | AUC (95% interval) | p | R (p<0.05, AUC>0.5) "
        "| S (AUC>0.5) | Status |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]  # fmt: skip
    for r in [*ind, *pos, *neg]:
        r_n, s_n, n = hm.r_s(r)
        rs = (f"{r_n} of {n}", f"{s_n} of {n}") if r.kind != "negative" else ("-", "-")
        lines.append(
            f"| `{r.name}` | {len(r.markets) or '-'} | {r.events} | {_num(r.n_eff, '.1f')} | "
            f"{_num(r.auc)} ({_num(r.ci[0])} - {_num(r.ci[1])}) | {_p(r.p)} | {rs[0]} | {rs[1]} "
            f"| {r.status} |"
        )
    lines += ["", "## Per market", "", "| Indicator | Market | Events | AUC | p |",
              "|---|---|---:|---:|---:|"]  # fmt: skip
    for r in [*ind, *pos]:
        for cc, (n, a, p) in r.markets.items():
            lines.append(f"| `{r.name}` | {cc} | {n} | {a:.3f} | {_p(p)} |")
    lines += ["", "## Not scored", ""]
    for r in ind:
        if r.too_few:
            lines.append(f"- `{r.name}`: not enough events in {', '.join(r.too_few)}")
    for k, v in h.no_series.items():
        if v:
            lines.append(f"- `{k}`: FRED has no series for {', '.join(v)}")
    lines += ["", "## Raw files", "", "| File | SHA-256 |", "|---|---|",
              *(f"| `{f}` | {d or 'already on disk'} |" for f, d in h.files),
              "", "Information only. Not investment advice.", ""]  # fmt: skip
    return "\n".join(lines)


def _pct(v: float) -> str:
    return "n/a" if math.isnan(v) else f"{v:.1%}"


def recession_curve(
    con: duckdb.DuckDBPyConnection, spec: IndicatorSpec, window: Window,
    boot_reps: int = bl.BOOT_REPS,
) -> rc.Holdout:  # fmt: skip
    """Return the test of the Recession Risk the app shows on `window` (spec/decisions.md
    2026-12-30)."""
    weeks = pd.DatetimeIndex(bl.grid(window))
    curve = weekly_values(con, spec, bl.grid(window))
    label = bl.weekly_labels(con, window)["recession_risk"]
    known = ro.label_known_at("recession_risk", weeks, pd.Series(dtype="float64"))
    normal = ro.base_rate_as_of(label, known)
    return rc.holdout(curve, label, normal, window, np.random.default_rng(rc.SEED), boot_reps)


def _verdict(checks: Sequence[rc.Check] | Sequence[rk.Check]) -> list[str]:
    return [
        f"**{'Passed' if all(c.met for c in checks) else 'NOT passed'}.** Conditions fixed "
        "before any run (spec/decisions.md 2026-12-30).",
        "",
        "| Condition | Result | Met |",
        "|---|---|---|",
        *(f"| {c.name} | {c.result} | {'yes' if c.met else '**no**'} |" for c in checks),
    ]


def _head(title: str, w: Window, generated_at: datetime, snapshot: str, command: str) -> list[str]:
    versions = ", ".join(f"{k} {v}" for k, v in library_versions(("numpy", "pandas")).items())
    return [
        f"# {title} on the {w.name} window",
        "",
        f"Generated by `{command}`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
    ]


def recession_curve_report(
    h: rc.Holdout, generated_at: datetime, snapshot: str, command: str
) -> str:
    """Return the recession component's Markdown report."""
    c, w = h.cards[rc.NORMAL], h.window
    return "\n".join([
        *_head("Recession Risk from the yield curve", w, generated_at, snapshot, command),
        f"- {c.weeks} weeks from {w.first_test_year} with a settled answer, {c.spells} recession "
        f"starts; {h.missing} more weeks had no chance and are left out. Weeks inside a recession "
        "are not asked about.",
        f"- The fit of January {w.first_test_year}, on {h.learned} weeks at least "
        f"{rc.WAIT_MONTHS} months old, stays in force.",
        "",
        "The chance as the app shows it, against the normal level beside it and against the "
        f"average of the weeks it learned from ({h.frozen_rate:.1%}). The app showed this chance "
        "for these years before the test, so this is a second look.",
        "",
        "## Result",
        "",
        *_verdict(rc.holdout_gate(h)),
        "",
        "## Reported",
        "",
        "| Weeks | Starts | Base rate | AUC (95% CI) | Log loss | Brier skill against normal level "
        "| Brier skill against frozen average | Calibration (intercept, slope) |",
        "|---:|---:|---:|---|---:|---:|---:|---|",
        f"| {c.weeks} | {c.spells} | {c.base_rate:.1%} | {c.auc:.2f} ({c.auc_ci[0]:.2f}-"
        f"{c.auc_ci[1]:.2f}) | {c.log_loss:.3f} | {c.bss:+.2f} | {h.cards[rc.FROZEN].bss:+.2f} "
        f"| {rc.p_num(c.calib_intercept)}, {rc.p_num(c.calib_slope)} |",
        "",
        "Log loss by part and by calendar decade (a start counts in each its 12 months touch):",
        "",
        *_frame_rows(h.parts),
        "",
        *_frame_rows(h.decades),
        "",
        "Information only. Not investment advice.",
        "",
    ])  # fmt: skip


@dataclass(frozen=True)
class SectorRanking:
    """The sector ranking component on one window."""

    window: Window
    results: dict[str, rk.Result]
    outcome: pd.DataFrame
    placebo: np.ndarray


def sector_ranking(con: duckdb.DuckDBPyConnection, window: Window) -> SectorRanking:
    """Return the test of the sector order the app shows on `window` (spec/decisions.md
    2026-12-30): month-ends from its first scored year, industry returns as known on its label
    date."""
    levels, market = rk.levels_on(con, window.label_as_of)
    end = pd.Timestamp(window.grid_end)
    p = rk.panel(levels.loc[:end], market.loc[:end], rk.SOURCE_LAG, window.first_test_year)
    results = {k: rk.score(o, p.outcome) for k, o in rk.orders(p).items()}
    shuffled = rk.placebo(rk.ranking(p), p.outcome, np.random.default_rng(rk.SEED))
    return SectorRanking(window, results, p.outcome, shuffled)


def sector_ranking_report(
    s: SectorRanking, generated_at: datetime, snapshot: str, command: str
) -> str:
    """Return the sector ranking component's Markdown report."""
    n = s.outcome.notna().sum(axis=1)
    decades = list(s.results[rk.RANKING].decades)
    low, high = np.quantile(s.placebo, (0.025, 0.975))
    lines = [
        *_head("Sector risk ranking", s.window, generated_at, snapshot, command),
        f"- {len(s.outcome)} month-ends, {s.outcome.index[0]:%Y-%m} to "
        f"{s.outcome.index[-1]:%Y-%m}, {n.min()} to {n.max()} sectors each; inputs end "
        f"{rk.SOURCE_LAG} days before each.",
        "",
        "## Result",
        "",
        *_verdict(rk.gate(s.results)),
        "",
        "## Reported",
        "",
        "Mean monthly rank correlation with the worst fall against the market over the next "
        f"{rk.DAYS} trading days, and the share that fell {rk.FALL:.0%} against it.",
        "",
        f"| Ordering | Mean | p | {' | '.join(f'{d}s' for d in decades)} | Riskiest third fell "
        "| Safest third fell |",
        f"|---|---:|---:|{'---:|' * len(decades)}---:|---:|",
    ]
    for name, r in s.results.items():
        by = " | ".join(f"{r.decades[d]:.3f}" for d in decades)
        lines.append(f"| {name} | {r.mean:.3f} | {_p(r.p)} | {by} | {r.top:.0%} "
                     f"| {r.bottom:.0%} |")  # fmt: skip
    return "\n".join([
        *lines,
        "",
        f"Placebo, outcomes handed to other sectors year by year ({len(s.placebo)} draws): mean "
        f"{s.placebo.mean():+.3f}, 95% between {low:+.3f} and {high:+.3f}.",
        "",
        "Information only. Not investment advice.",
        "",
    ])  # fmt: skip
