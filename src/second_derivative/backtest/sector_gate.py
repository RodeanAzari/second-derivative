"""The phase-3b gate (CLAUDE.md §13, phase 3b step 6): data in, scorecards and report out.

Test design fixed before the run (`spec/decisions.md` 2026-12-08, phase 3b step 6). Per tested
sector, four forecasts of its Correction Risk label (a fall of T_s within 12 months) go through
the phase-1 walk-forward logit (`baselines.run_study`: refitted each January on the weeks since
1950 whose label window closed, 1970 onward scored):
- the published Sector Correction Risk (step-5 cache), and again without the look-ahead-risk
  members (§5), sign +;
- the base rate (intercept only);
- the sector 200-day rule: flag when the sector's total-return index is at or below its
  200-trading-day average, sign +;
- market Correction Risk x sector beta: the published market score / 100 times the OLS beta of
  the sector's weekly total returns on the market's over the last 156 weeks (104 at least),
  sign +.
Prices are read at the last trading day before each week's date (the French proxy lag). A
sector passes when its score beats each baseline on log loss with a one-sided Diebold-Mariano
p < 0.10; the gate is met when more than half of the tested sectors pass.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from second_derivative.backtest import baselines as bl
from second_derivative.backtest.window import TRAINING, Window, splits
from second_derivative.errors import DataError
from second_derivative.indicators.schema import IndicatorSpec, SectorScore
from second_derivative.indicators.transforms import above_ma
from second_derivative.provenance import git_hash, library_versions
from second_derivative.scores.composite import Member, build
from second_derivative.sectors import scores as ss
from second_derivative.sectors.registry import SectorConfig
from second_derivative.validation.mapping import fit_logit

GATE_P = 0.10
MA_DAYS = 200
BETA_WEEKS = 156
BETA_MIN_WEEKS = 104
TARGET: bl.Target = "correction_risk"  # the label column: the sector's own Correction Risk
SCORE, NO_LA, BASE, MA200, BETA = (
    "sector_score", "sector_score_no_lookahead", "base_rate", "ma200_rule", "market_beta",
)  # fmt: skip
FORECASTS: tuple[bl.Baseline, ...] = (
    bl.Baseline(BASE, "Base rate", {TARGET: ""}, "constant", 1),
    bl.Baseline(MA200, "Sector 200-day rule (at or below the average)", {TARGET: MA200},
                "flag_below", 1, threshold=0.0),
    bl.Baseline(BETA, "Market Correction Risk x sector beta", {TARGET: BETA}, "level", 1),
    bl.Baseline(SCORE, "Sector Correction Risk", {TARGET: SCORE}, "level", 1),
    bl.Baseline(NO_LA, "Sector Correction Risk, without look-ahead-risk members",
                {TARGET: NO_LA}, "level", 1),
)  # fmt: skip
BASELINE_IDS = (BASE, MA200, BETA)
NAMES = {f.id: f.name for f in FORECASTS}


def lagged(daily: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Return `daily`'s value on the last date strictly before each of `dates` (NaN if none)."""
    idx = pd.DatetimeIndex(daily.index)
    if not idx.is_monotonic_increasing:
        raise DataError("daily series must be sorted by date")
    pos = idx.searchsorted(dates, side="left") - 1
    vals = daily.to_numpy(dtype="float64")
    out = np.where(pos >= 0, vals[np.maximum(pos, 0)], np.nan)
    return pd.Series(out, index=dates)


def ma200_distance(level: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Return the sector's total-return index over its 200-trading-day average minus 1, as
    known each week (a fraction; at or below 0 = the 200-day rule's flag)."""
    return lagged(above_ma(level, MA_DAYS), dates)


def rolling_beta(
    sector: pd.Series, market: pd.Series, dates: pd.DatetimeIndex,
    weeks: int = BETA_WEEKS, min_weeks: int = BETA_MIN_WEEKS,
) -> pd.Series:  # fmt: skip
    """Return the OLS slope of the sector's weekly total returns on the market's over the last
    `weeks` weeks (at least `min_weeks` pairs), as known each week."""
    rs = lagged(sector, dates).pct_change(fill_method=None)
    rm = lagged(market, dates).pct_change(fill_method=None)
    both = rs.notna() & rm.notna()
    rs, rm = rs.where(both), rm.where(both)
    cov = rs.rolling(weeks, min_periods=min_weeks).cov(rm)
    var = rm.rolling(weeks, min_periods=min_weeks).var()
    return cov / var


def market_categories(
    pct: pd.DataFrame,
    members: Sequence[Member],
    weights: Mapping[str, float],
    drop: Sequence[str] = (),
) -> pd.DataFrame:
    """Return the market composite's category scores as `market:<category>` columns, rebuilt
    from the cached member percentiles without the members in `drop`."""
    keep = tuple(m for m in members if m.id not in set(drop))
    comp = build(pct[[m.id for m in keep]], keep, weights)
    return comp.categories.rename(columns=lambda c: f"market:{c}")


def without_lookahead(
    sector: SectorConfig,
    score: SectorScore,
    cfg: ss.SectorScoresConfig,
    specs: Mapping[str, IndicatorSpec],
    cats: Sequence[str],
    priors: Mapping[str, float],
    run: ss.SectorRun,
    clean_market: pd.DataFrame,
) -> tuple[ss.SectorRun, list[str]]:
    """Return the sector score rebuilt without its look-ahead-risk members (§5): its own
    members with `lookahead_risk` dropped, its market categories replaced by `clean_market`'s
    (`market_categories` without the market's look-ahead-risk members); and the dropped ids."""
    own = [k for k in run.pct.columns if not k.startswith("market:")]
    drop = [k for k in own if specs[k].lookahead_risk]
    d = ss.design(sector, score, cfg, specs, cats, priors, [k for k in own if k not in drop])
    x = run.pct.copy()
    for col in [k for k in x.columns if k.startswith("market:")]:
        x[col] = clean_market[col].reindex(x.index)
    return ss.run(d, x, cfg.min_rank_weeks, sector.id, score), drop


def gate_features(
    published: pd.Series,
    clean: pd.Series,
    level: pd.Series,
    market_level: pd.Series,
    market_score: pd.Series,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Return the gate's four forecast inputs on `dates`: the published sector score, the score
    without look-ahead-risk members, the 200-day distance and market Correction Risk / 100 x
    the sector's beta (`market_score` on `dates`, 0-100; the levels are total-return indexes)."""
    lv = level.copy()
    lv.index = pd.DatetimeIndex(lv.index)
    mk = market_level.copy()
    mk.index = pd.DatetimeIndex(mk.index)
    return pd.DataFrame(
        {
            SCORE: published.reindex(dates),
            NO_LA: clean.reindex(dates),
            MA200: ma200_distance(lv, dates),
            BETA: market_score / 100.0 * rolling_beta(lv, mk, dates),
        },
        index=dates,
    )


def walk_forward(
    x: np.ndarray, y: np.ndarray, dates: pd.DatetimeIndex, window: Window = TRAINING
) -> tuple[np.ndarray, list[int]]:
    """Return `baselines.walk_forward`'s probabilities and the years whose fit failed (one
    class in the training weeks, or separated classes with no finite slope): those years get
    no probability, so their weeks are not scored, instead of stopping the run. Fits by the
    window's rule; a frozen window's failed or missing fit (no week before the scored ones) is
    reported as its first scored year."""
    ok = ~np.isnan(x) & ~np.isnan(y)
    rows = np.flatnonzero(ok)
    prob = np.full(len(x), np.nan)
    failed: list[int] = []
    fits = splits(dates[rows], window, bl.HORIZON_MONTHS)
    if window.frozen_fit and not fits:
        failed.append(window.first_test_year)  # no week to fit on before the scored weeks
    for s in fits:
        train, test = rows[s.train], rows[s.test]
        try:
            fit = fit_logit(x[train], y[train])
        except DataError:
            failed.append(window.first_test_year if window.frozen_fit else int(s.name))
            continue
        prob[test] = fit.predict(x[test])
    return prob, failed


@dataclass(frozen=True)
class SectorResult:
    """One sector's gate result on one sample."""

    sector: str
    sample: str
    weeks: int
    dropped: int  # weeks 1970 on with a closed label but some forecast missing
    spells: int
    base_rate: float
    log_loss: dict[str, float]  # forecast id -> log loss
    auc: dict[str, float]
    p_vs: dict[str, float]  # baseline id -> one-sided DM p of the score (NaN: identical)
    p_vs_no_la: dict[str, float]  # the same for the score without look-ahead-risk members
    failed: dict[str, list[int]] = field(default_factory=dict)  # forecast -> years not fitted

    def passes(self, against: Sequence[str] = BASELINE_IDS, no_la: bool = False) -> bool:
        """True when the score beats every baseline in `against` (p < 0.10; a baseline that
        fell back to the base rate every year, so identical to it, counts as the base rate)."""
        p = self.p_vs_no_la if no_la else self.p_vs
        if not p[BASE] < GATE_P:
            return False
        return all(p[b] < GATE_P or math.isnan(p[b]) for b in against)


def study(
    sector: str,
    labels: pd.Series,
    features: pd.DataFrame,
    rng: np.random.Generator,
    boot_reps: int = bl.BOOT_REPS,
    window: Window = TRAINING,
) -> tuple[pd.DataFrame, list[SectorResult]]:
    """Return one sector's walk-forward probabilities (one column per forecast) and its gate
    results per sample. `labels`: the sector's Correction Risk label on the weekly grid;
    `features`: columns `sector_score`, `sector_score_no_lookahead`, `ma200_rule`,
    `market_beta` on the same grid. Each forecast is fitted on its own available weeks; a week
    is scored only where every forecast has a probability (a missing feature, or a score that
    starts too late for any fit before that year, drops it). Fits and samples are the
    window's."""
    dates = pd.DatetimeIndex(labels.index)
    y = labels.to_numpy(dtype="float64")
    probs: dict[str, np.ndarray] = {}
    failed: dict[str, list[int]] = {}
    for f in FORECASTS:
        key = f.features[TARGET]
        x = bl.model_input(f, features[key] if key else None, len(dates))
        probs[f.id], years = walk_forward(x, y, dates, window)
        if years:
            failed[f.id] = years
    p = pd.DataFrame(probs, index=dates)
    missing = p.isna().any(axis=1).to_numpy()
    out = []
    for sample, (a, b) in window.samples.items():
        in_s = np.asarray((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)))
        closed = in_s & ~np.isnan(y)
        ok = closed & ~missing
        if not ok.any():
            why = "; ".join(f"{NAMES[k]} has no fit in {', '.join(map(str, ys))}"
                            for k, ys in failed.items())  # fmt: skip
            raise DataError(f"{sector}: no scored week in {sample}" + (f" ({why})" if why else ""))
        yy = y[ok]
        prob = {k: p[k].to_numpy()[ok] for k in p.columns}
        cards = {
            k: bl.score_card(
                k, TARGET, sample, yy, prob[k], prob[BASE], None, None, "", rng, boot_reps
            )
            for k in p.columns
        }
        out.append(
            SectorResult(
                sector=sector,
                sample=sample,
                weeks=int(ok.sum()),
                dropped=int((closed & missing).sum()),
                spells=cards[BASE].spells,
                base_rate=float(yy.mean()),
                log_loss={k: c.log_loss for k, c in cards.items()},
                auc={k: c.auc for k, c in cards.items()},
                p_vs={b: bl.dm_p(yy, prob[SCORE], prob[b]) for b in BASELINE_IDS},
                p_vs_no_la={b: bl.dm_p(yy, prob[NO_LA], prob[b]) for b in BASELINE_IDS},
                failed=failed,
            )
        )
    return p, out


# ---- report


def _p(v: float) -> str:
    if math.isnan(v):
        return "same"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _yes(v: bool) -> str:
    return "**yes**" if v else "no"


def build_report(
    results: Sequence[SectorResult],
    names: Mapping[str, str],
    lookahead: Sequence[str],
    generated_at: datetime,
    snapshot: str,
    market_cache: str,
    sector_cache: str,
) -> str:
    """Return `reports/phase3b_gate.md`."""
    versions = ", ".join(
        f"{k} {v}" for k, v in library_versions(("numpy", "pandas", "scipy", "duckdb")).items()
    )
    training = next(iter(bl.SAMPLES))
    main = [r for r in results if r.sample == training]
    n = len(main)
    need = n // 2 + 1
    passed = [r for r in main if r.passes()]
    two = [r for r in main if r.passes((BASE, MA200))]
    no_la = [r for r in main if r.passes(no_la=True)]
    met = len(passed) >= need
    lines = [
        "# Phase-3b gate report (phase 3b step 6)",
        "",
        "Generated by `uv run sd phase3b-gate`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Sector scores from the cache of commit `{sector_cache}`; market Correction Risk "
        f"from `{market_cache}`",
        f"- Libraries: {versions}",
        "- Ken French industry data, internal research only (owner, 2026-12-01). Nothing after "
        "1999 is read.",
        "",
        "## Result",
        "",
        f"- **Gate (§13): {'met' if met else 'not met'}.** Sector Correction Risk beats the "
        f"sector base rate, the sector 200-day rule and market Correction Risk x sector beta "
        f"(log loss, one-sided Diebold-Mariano p < {GATE_P:.2f}) in **{len(passed)} of {n}** "
        f"tested sectors on {training}; the gate needs more than half ({need}).",
        f"- Against the base rate and the 200-day rule only (the §13 roadmap row's wording): "
        f"{len(two)} of {n}.",
        f"- Without the look-ahead-risk members (§5): {len(no_la)} of {n}.",
        "- Sectors that pass: " + (", ".join(names[r.sector] for r in passed) or "none") + ".",
        '- Sectors that fail, for the owner to show as "experimental" or hide (§13): '
        + (", ".join(names[r.sector] for r in main if not r.passes()) or "none")
        + ".",
        "",
        "## How",
        "",
        "Test design fixed before the run (`spec/decisions.md` 2026-12-08, phase 3b step 6). "
        "Label: the sector falls by its threshold T_s within 12 months (step 4), from data cut "
        "at 1999, so the last scored weeks are in late 1998 (sample names keep the phase-1 "
        "spans). Each forecast "
        "is the feature of a sign-constrained logit refitted each January on the weeks since "
        f"1950 whose label window closed (4-week embargo), predicting that year, "
        f"{bl.FIRST_TEST_YEAR} onward scored, as in the phase-1 gate. Forecasts: the published "
        "Sector Correction Risk (percentile, `reports/sector_scores_v1.md`); the base rate; the "
        f"sector's {MA_DAYS}-day rule (total-return index at or below its {MA_DAYS}-trading-day "
        "average); market Correction Risk / 100 x the sector's beta (OLS on weekly total "
        f"returns against the French market, last {BETA_WEEKS} weeks, {BETA_MIN_WEEKS} at "
        "least). Prices are read at the last trading day before each week. Weeks where a "
        "forecast is missing are not scored. DM: HLN correction, Bartlett weights to lag 51 "
        'weeks; "same" = the baseline fell back to the base rate every year, so beating the '
        "base rate counts. **Without look-ahead-risk members** rebuilds the market categories "
        "and the sector score without " + ", ".join(f"`{i}`" for i in lookahead) + ".",
    ]
    for sample in bl.SAMPLES:
        rows = [r for r in results if r.sample == sample]
        lines += [
            "",
            f"## {sample}",
            "",
            "Log loss of each forecast (lower is better), and the score's one-sided DM p "
            "against each baseline.",
            "",
            "| Sector | Weeks (not scored) | Spells | Base rate | Score | Score w/o LA | Base "
            "| 200-day | Market x beta | p vs base | p vs 200-day | p vs market x beta "
            "| AUC score | Pass | Pass w/o LA |",
            "|---|" + "---|" * 14,
        ]
        for r in rows:
            ll = r.log_loss
            lines.append(
                f"| {names[r.sector]} | {r.weeks} ({r.dropped}) | {r.spells} | "
                f"{r.base_rate:.2f} | {ll[SCORE]:.3f} | {ll[NO_LA]:.3f} | {ll[BASE]:.3f} | "
                f"{ll[MA200]:.3f} | {ll[BETA]:.3f} | {_p(r.p_vs[BASE])} | {_p(r.p_vs[MA200])} | "
                f"{_p(r.p_vs[BETA])} | {r.auc[SCORE]:.2f} | {_yes(r.passes())} | "
                f"{_yes(r.passes(no_la=True))} |"
            )
    fails = [(r.sector, k, ys) for r in main for k, ys in r.failed.items()]
    lines += [
        "",
        "## Years with no fit",
        "",
        "A year whose training weeks hold one class only, or separate perfectly (the logit "
        "slope has no finite value), gets no probability from that forecast; its weeks are "
        "not scored for that sector (`spec/decisions.md` 2026-12-08, gate addendum).",
        "",
        *(
            [f"- {names[s]}, {NAMES[k]}: {', '.join(map(str, ys))}" for s, k, ys in fails]
            or ["- none"]
        ),
    ]
    lines += [
        "",
        "## Limits",
        "",
        "- No sector indicator earned a grade above C (`reports/sector_scorecards_v1.md`, "
        "`_v2.md`) and no market indicator in the Correction Risk composite earned one; the "
        "sector score combines them with prior weights, so a pass would not prove any of them.",
        "- Each sector's weeks overlap (12-month labels) and the sectors move together, so the "
        "13 tests are not independent: the count of passes is not a pooled test.",
        "- The French industries are a proxy for the live sector (spec/09b); the live series "
        "are not built.",
        "",
    ]
    return "\n".join(lines)
