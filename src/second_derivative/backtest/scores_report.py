"""Recession Risk, Bottoming and Rebound (phase 2 step 2; owner decision 2026-11-25):
`reports/scores_v1.md`.

Each score's display is the percentile composite (`config/scores.yaml`: every tested indicator,
its fixed sign, equal weight in its category whatever its grade, §7 prior weights, nothing
fitted), as for Correction Risk. The pre-2000 walk-forward then decides whether a score may be
shown as a probability: the §7 grade-weighted version (members graded A or B only) must beat
the base rate and the score's simple baseline on log loss (one-sided Diebold-Mariano p < 0.10)
on the same weeks. A score with no graded member stays in percentile display; its composite is
scored too, as the record.

Every forecast is a sign-constrained logit of one feature, refitted each January on the earlier
weeks whose label window closed (as for the baselines, `backtest/baselines.py`). A forecast
whose feature starts late is compared with the baselines on its own weeks only, and a year
whose training weeks hold only one class is not predicted (it has nothing to fit).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from second_derivative.backtest import baselines as bl
from second_derivative.backtest.composite_report import Run
from second_derivative.backtest.window import TRAINING as TRAINING_WINDOW
from second_derivative.backtest.window import Window, splits
from second_derivative.conventions.freshness import NOT_PUBLISHED_BELOW
from second_derivative.indicators.schema import IndicatorSpec, Score
from second_derivative.provenance import git_hash, library_versions
from second_derivative.scores.composite import build
from second_derivative.scores.config import CategoryTable, ScoresConfig
from second_derivative.validation.mapping import fit_logit
from second_derivative.validation.metrics import auc, brier, log_loss

SCORES: tuple[Score, ...] = ("recession_risk", "bottoming", "rebound")
NAMES = {"recession_risk": "Recession Risk", "bottoming": "Bottoming", "rebound": "Rebound"}
GATE_P = 0.10
# The simple baseline each score must also beat: (feature in `bl.weekly_features`, name, sign).
# Signs are the indicators' pre-registered ones for the score (yield curve: inverted = risk).
SIMPLE: dict[str, tuple[str, str, int]] = {
    "recession_risk": ("curve_10y3m", "Yield curve (10Y - 3M)", -1),
    "bottoming": ("spx_drawdown", "S&P 500 drawdown from its 52-week high", -1),
    "rebound": ("spx_trend", "S&P 500 against its 200-day average", 1),
}


@dataclass(frozen=True)
class Forecast:
    """One forecast of a score on the weeks where its feature exists."""

    name: str
    weeks: int
    first: str  # first scored week
    spells: int
    base_rate: float
    auc: float
    log_loss: float
    log_loss_base: float
    log_loss_simple: float
    bss: float
    dm_p_vs_base: float
    dm_p_vs_simple: float  # NaN for the simple baseline itself

    @property
    def passes(self) -> bool:
        """Beats both the base rate and the simple baseline (DM p < 0.10 each)."""
        return self.dm_p_vs_base < GATE_P and self.dm_p_vs_simple < GATE_P


def walk_forward(
    x: np.ndarray, y: np.ndarray, dates: pd.DatetimeIndex, window: Window = TRAINING_WINDOW
) -> np.ndarray:
    """Return the out-of-sample probability of every week from the window's first scored year
    (1970 in training; NaN where x or y is missing, before that year, and in fits whose
    training weeks hold only one class). Refitted each January, or one frozen fit."""
    ok = ~np.isnan(x) & ~np.isnan(y)
    rows = np.flatnonzero(ok)
    prob = np.full(len(x), np.nan)
    if len(rows) == 0:
        return prob
    for s in splits(dates[rows], window, bl.HORIZON_MONTHS):
        train, test = rows[s.train], rows[s.test]
        if y[train].min() == y[train].max():
            continue
        prob[test] = fit_logit(x[train], y[train]).predict(x[test])
    return prob


def score_forecast(
    name: str,
    x: np.ndarray,
    simple_x: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    is_simple: bool = False,
    window: Window = TRAINING_WINDOW,
) -> Forecast | None:
    """Return the record on the window's first sample (training 1970-1999 by default) of the
    logit on `x` against the base rate and the simple baseline, all three fitted and scored on
    the weeks where `x` exists; None when no week can be scored."""
    yy = np.where(np.isnan(x), np.nan, y)
    p = walk_forward(x, yy, dates, window)
    base = walk_forward(np.zeros(len(x)), yy, dates, window)
    simple = walk_forward(simple_x, yy, dates, window)
    lo, hi = (pd.Timestamp(v) for v in next(iter(window.samples.values())))
    in_s = np.asarray((dates >= lo) & (dates <= hi))
    ok = in_s & ~np.isnan(p) & ~np.isnan(base) & ~np.isnan(simple) & ~np.isnan(yy)
    if not ok.any() or yy[ok].min() == yy[ok].max():
        return None
    t, pp, bb, ss = yy[ok], p[ok], base[ok], simple[ok]
    return Forecast(
        name=name, weeks=int(ok.sum()), first=f"{dates[ok][0]:%Y-%m-%d}",
        spells=int(np.sum(np.diff(np.concatenate([[0.0], t])) == 1)), base_rate=float(t.mean()),
        auc=auc(t, pp), log_loss=log_loss(t, pp), log_loss_base=log_loss(t, bb),
        log_loss_simple=log_loss(t, ss), bss=1.0 - brier(t, pp) / brier(t, bb),
        dm_p_vs_base=bl.dm_p(t, pp, bb),
        dm_p_vs_simple=float("nan") if is_simple else bl.dm_p(t, pp, ss),
    )  # fmt: skip


def graded_raw(r: Run, graded: Sequence[str], weights: Mapping[str, float]) -> pd.Series:
    """Return the §7 grade-weighted composite (members graded A or B, equal weight inside a
    category, prior weights across the categories they sit in): the raw value, since a
    probability is fitted to it. Computed without the §5 publication floor so its record can
    be shown; `graded_coverage` says whether it could ever be published."""
    keep = tuple(m for m in r.members if m.id in set(graded))
    w = {m.category: weights[m.category] for m in keep}
    return build(r.pct[[m.id for m in keep]], keep, w).raw


def graded_coverage(r: Run, graded: Sequence[str], weights: Mapping[str, float]) -> float:
    """Return the most coverage (0-1) the grade-weighted version can have: the prior weight of
    the categories its members sit in over the total (§5: a category with no usable indicator
    is missing)."""
    cats = {m.category for m in r.members if m.id in set(graded)}
    return sum(weights[c] for c in cats) / sum(weights.values())


@dataclass(frozen=True)
class ScoreResult:
    """One score: its composite run, its forecasts and the display the gate gives it."""

    score: str
    run: Run
    graded: tuple[str, ...]
    forecasts: tuple[Forecast, ...]
    graded_coverage: float = 0.0  # most coverage the grade-weighted version can reach (0-1)

    @property
    def publishable(self) -> bool:
        """True if the grade-weighted version can reach the §5 publication floor."""
        return self.graded_coverage >= NOT_PUBLISHED_BELOW - 1e-12

    @property
    def probability(self) -> bool:
        """True if the grade-weighted version can be published and beats both baselines."""
        return self.publishable and any(f.name == "graded" and f.passes for f in self.forecasts)


def study(
    score: str,
    r: Run,
    graded: Sequence[str],
    weights: Mapping[str, float],
    features: pd.DataFrame,
    labels: pd.DataFrame,
    window: Window = TRAINING_WINDOW,
) -> ScoreResult:
    """Return the walk-forward record of `score`: its simple baseline, its percentile
    composite and (if it has graded members) its grade-weighted version."""
    dates = pd.DatetimeIndex(labels.index)
    y = labels[score].to_numpy(dtype="float64")
    feat, _, sign = SIMPLE[score]
    simple_x = sign * features[feat].reindex(dates).to_numpy(dtype="float64")
    xs = {"simple": simple_x, "composite": r.score.reindex(dates).to_numpy(dtype="float64")}
    if graded:
        xs["graded"] = graded_raw(r, graded, weights).reindex(dates).to_numpy(dtype="float64")
    cover = graded_coverage(r, graded, weights) if graded else 0.0
    out = []
    for name, x in xs.items():
        f = score_forecast(name, x, simple_x, y, dates, name == "simple", window)
        if f is not None:
            out.append(f)
    return ScoreResult(score, r, tuple(graded), tuple(out), cover)


def _p(v: float) -> str:
    if math.isnan(v):
        return "n/a"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _first(s: pd.Series) -> str:
    have = pd.DatetimeIndex(s.dropna().index)
    return "never" if have.empty else f"{have[0]:%Y-%m-%d}"


def build_report(
    results: Sequence[ScoreResult],
    specs: Mapping[str, IndicatorSpec],
    grades: Mapping[tuple[str, str], str],
    table: CategoryTable,
    cfg: ScoresConfig,
    generated_at: datetime,
    snapshot: str,
) -> str:
    """Return `reports/scores_v1.md` as Markdown (`grades`: (indicator, score) -> grade in
    `reports/scorecards_v2.csv`)."""
    versions = ", ".join(
        f"{k} {v}" for k, v in library_versions(("numpy", "pandas", "duckdb")).items()
    )
    lines = [
        "# Recession Risk, Bottoming and Rebound v1 (phase 2 step 2)",
        "",
        "Generated by `uv run sd scores`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {versions}",
        "",
        "## Result",
        "",
        "| Score | Members | Graded A/B | Display |",
        "|---|---:|---|---|",
    ]
    for res in results:
        disp = "probability" if res.probability else "percentile"
        graded = ", ".join(f"`{g}`" for g in res.graded) or "none"
        lines.append(f"| {NAMES[res.score]} | {len(res.run.members)} | {graded} | {disp} |")
    lines += [
        "",
        "## How",
        "",
        "Owner decision 2026-11-25 (`spec/decisions.md`). **Display:** each score's composite "
        "takes every indicator tested for it in `reports/scorecards_v2.md` whose category has "
        "a weight for it (`config/scores.yaml`), oriented by its pre-registered sign, equal "
        "weight inside each category whatever its grade, the §7 prior category weights, "
        "renormalised over the categories present (§5), nothing fitted; shown as its expanding "
        "percentile from 260 published weeks on, as Correction Risk is. **Probability test:** "
        "the §7 grade-weighted version (members graded A or B only, as the raw composite) is "
        "the feature of a sign-constrained logit refitted each January on the weeks since 1950 "
        "whose label window closed (12-month purge and 4-week embargo for every score, so "
        "Bottoming's 3-month label is purged more than it needs), predicting that year, "
        "1970-1999 scored. It must beat the base rate and the score's simple baseline on log "
        f"loss, one-sided Diebold-Mariano p < {GATE_P:.2f} for each, on the weeks where it "
        "exists; both baselines are refitted on exactly those weeks. It must also reach the "
        f"{NOT_PUBLISHED_BELOW:.0%} coverage floor (§5) from the categories its members sit "
        "in. Years whose training "
        "weeks hold one class only are not predicted. The percentile composite is scored the "
        "same way as the record. Labels use prices and NBER dates as known on "
        f"{bl.LABEL_AS_OF}; Bottoming and Rebound are graded only inside drawdown episodes.",
    ]
    for res in results:
        score = res.score
        w = table.weights(score)
        simple_name = SIMPLE[score][1]
        lines += [
            "",
            f"## {NAMES[score]}",
            "",
            "| Indicator | Category (prior weight) | Sign | Grade | First week with a value |",
            "|---|---|---:|---|---|",
        ]
        for m in res.run.members:
            sign = "+1" if m.sign == 1 else "-1"
            g = grades.get((m.id, score), "-")
            lines.append(
                f"| `{m.id}` | {m.category} ({w[m.category]:g}) | {sign} | {g} | "
                f"{_first(res.run.pct[m.id])} |"
            )
        absent = sum(v for c, v in w.items() if v > 0 and not any(
            m.category == c for m in res.run.members))  # fmt: skip
        cov = res.run.comp.coverage
        lines += [
            "",
            f"- Categories with no tested indicator: {absent:g}% of the prior weight, so "
            f"coverage never exceeds {100 - absent:g}%. Mean coverage 1970-1999: "
            f"{cov.loc['1970':'1999'].mean():.0%}.",
            f"- First published week: {_first(res.run.comp.raw)}; first ranked week: "
            f"{_first(res.run.score)} (min {cfg.display(score).min_rank_weeks} weeks).",
            "",
            "| Forecast | Weeks scored (from) | Spells | Base rate | AUC | Log loss | Base rate's "
            f"| {simple_name}'s | BSS | DM p vs base rate | DM p vs simple | Beats both |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        label = {"simple": simple_name, "composite": "Percentile composite (display)",
                 "graded": "Grade-weighted (probability test)"}  # fmt: skip
        for f in res.forecasts:
            beats = "" if f.name == "simple" else ("yes" if f.passes else "no")
            lines.append(
                f"| {label[f.name]} | {f.weeks} ({f.first}) | {f.spells} | {f.base_rate:.1%} | "
                f"{f.auc:.3f} | {f.log_loss:.3f} | {f.log_loss_base:.3f} | "
                f"{f.log_loss_simple:.3f} | {f.bss:+.3f} | {_p(f.dm_p_vs_base)} | "
                f"{_p(f.dm_p_vs_simple)} | {beats} |"
            )
        if not res.graded:
            lines += ["", "No member is graded A or B, so there is no probability version: "
                      "percentile display."]  # fmt: skip
        elif not res.publishable:
            lines += ["", f"The grade-weighted version sits in categories carrying "
                      f"{res.graded_coverage:.0%} of the prior weight, below the "
                      f"{NOT_PUBLISHED_BELOW:.0%} publication floor (§5), so it could never "
                      "be published whatever its record (shown above without the floor): "
                      "percentile display."]  # fmt: skip
        if res.graded and not any(f.name == "graded" for f in res.forecasts):
            lines += ["", "The grade-weighted version has no scorable week before 2000."]
    lines += [
        "",
        "## Limits",
        "",
        "- Grades come from the same 1970-1999 data the walk-forward scores, so a pass would "
        "be in-sample selection; the frozen test (phase 4) is the real check.",
        "- Spells are few: a handful of recessions and episodes per score (the tables count them), "
        "so Diebold-Mariano p-values rest on little.",
        "- C is the highest grade before the holdout, so no member is proven; a composite combines "
        "them with prior weights, and its record here does not make any of them proven.",
        "",
    ]
    return "\n".join(lines)
