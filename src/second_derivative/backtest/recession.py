"""Recession Risk from the yield curve alone: the pre-2000 gate (`reports/recession_v1.md`).

The score is the chance that an NBER recession starts within 12 months, from a logistic
regression on the level of `curve_10y3m`: the `yield_curve` baseline of `backtest.baselines`,
unchanged. Design, gate and what was known beforehand: spec/decisions.md 2026-12-29. `shown` is
the chance the web app shows, for every week to today; it scores nothing."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from second_derivative.backtest import baselines as bl
from second_derivative.backtest.labels import add_months
from second_derivative.errors import DataError
from second_derivative.indicators.compute import weekly_values
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.provenance import library_versions
from second_derivative.scores.trend import trend_table
from second_derivative.validation.mapping import fit_logit

CURVE = "curve_10y3m"
MODEL = "yield_curve"
SEED = 20261229
MAX_P = 0.10  # one-sided Diebold-Mariano against the base rate
SLOPE = (0.5, 2.0)  # calibration slope
WHOLE, *PARTS = bl.SAMPLES
# NBER dates a recession up to 21 months late, so a week teaches the shown chance only then.
WAIT_MONTHS = bl.HORIZON_MONTHS + bl.NBER_DATING_LAG_MONTHS
LAST_FIT = 2000  # nothing is trained on later years (CLAUDE.md §2 rule 3)


@dataclass(frozen=True)
class Check:
    """One condition of the gate, the numbers behind it and whether it is met."""

    name: str
    result: str
    met: bool


def run(con: duckdb.DuckDBPyConnection, specs: Mapping[str, IndicatorSpec]) -> bl.Study:
    """Return the walk-forward study of the curve and the base rate on the repaired label."""
    grid = bl.grid()
    features = pd.DataFrame({CURVE: weekly_values(con, specs[CURVE], grid)})
    chosen = [b for b in bl.BASELINES if b.id in ("base_rate", MODEL)]
    return bl.run_study(features, bl.weekly_labels(con), np.random.default_rng(SEED),
                        baselines=chosen, targets=("recession_risk",))  # fmt: skip


def shown(curve: pd.Series, label: pd.Series, normal: pd.Series) -> pd.DataFrame:
    """Return, per week, the chance (%) that a recession starts within 12 months with its trend,
    `normal_level` (how often one followed, %) and the curve itself. Refitted each January from
    1970 on the weeks settled by then (`WAIT_MONTHS`); the fit of January 2000 stays in force."""
    weeks = pd.DatetimeIndex(curve.index)
    model = next(b for b in bl.BASELINES if b.id == MODEL)
    x = bl.model_input(model, curve, len(weeks))
    y = label.reindex(weeks).to_numpy(dtype="float64")
    settled = pd.DatetimeIndex(add_months(weeks, WAIT_MONTHS))
    usable = ~np.isnan(x) & ~np.isnan(y)
    chance = np.full(len(weeks), np.nan)
    for year in range(bl.FIRST_TEST_YEAR, LAST_FIT + 1):
        train = usable & (settled < pd.Timestamp(year, 1, 1))
        use = (weeks.year >= year if year == LAST_FIT else weeks.year == year) & ~np.isnan(x)
        chance[use] = 100.0 * fit_logit(x[train], y[train]).predict(x[use])
    table = trend_table(pd.Series(chance, index=weeks), ())
    return table.assign(normal_level=normal.reindex(weeks), curve=curve)


def card(study: bl.Study, name: str, sample: str) -> bl.Card:
    """Return one forecast's scorecard on one sample."""
    found = [c for c in study.cards if (c.baseline, c.sample) == (name, sample)]
    if len(found) != 1:
        raise DataError(f"{name}, {sample}: {len(found)} scorecards")
    return found[0]


def gate(study: bl.Study, model: str = MODEL) -> list[Check]:
    """Return the three conditions for `model`, which the horizon ladder shares. A number that
    is undefined (NaN) meets none of them."""
    whole, base = card(study, model, WHOLE), card(study, "base_rate", WHOLE)
    parts = [(s, card(study, model, s), card(study, "base_rate", s)) for s in PARTS]
    return [
        Check(
            f"Better than the base rate, {WHOLE.split()[-1]} (one-sided p < {MAX_P:.2f})",
            f"log loss {whole.log_loss:.3f} against {base.log_loss:.3f}, "
            f"p {p_text(whole.dm_p_vs_base)}",
            whole.log_loss < base.log_loss and whole.dm_p_vs_base < MAX_P,
        ),
        Check(
            "Better in each part",
            "; ".join(
                f"{s.split()[-1]}: {c.log_loss:.3f} against {b.log_loss:.3f}" for s, c, b in parts
            ),
            all(c.log_loss < b.log_loss for _, c, b in parts),
        ),
        Check(
            f"Calibration slope between {SLOPE[0]} and {SLOPE[1]}",
            f"{whole.calib_slope:.2f}",
            SLOPE[0] <= whole.calib_slope <= SLOPE[1],
        ),
    ]


def p_text(v: float) -> str:
    return "n/a" if np.isnan(v) else "<0.001" if v < 0.001 else f"{v:.3f}"


def build_report(study: bl.Study, generated_at: datetime, snapshot: str, code: str) -> str:
    """Return the gate report."""
    checks = gate(study)
    passed = all(c.met for c in checks)
    lines = [
        "# Recession Risk from the yield curve: gate before 2000",
        "",
        "Generated by `uv run sd recession`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{code}`; seed {SEED}",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {', '.join(f'{k} {v}' for k, v in library_versions().items())}",
        "",
        f"**Gate: {'passed' if passed else 'NOT passed'}.** Design and conditions fixed before "
        "this run (spec/decisions.md 2026-12-29). The curve was already known to do well in "
        "these years, so this checks the repaired label and is no independent evidence; the "
        "holdout is.",
        "",
        "| Condition | Result | Met |",
        "|---|---|---|",
        *(f"| {c.name} | {c.result} | {'yes' if c.met else '**no**'} |" for c in checks),
        "",
        "Still needed besides: the curve's own scorecard must reach grade C for Recession Risk "
        "in the regrade.",
        "",
        "## Scorecards",
        "",
        "The chance that an NBER recession starts within 12 months, refitted each January on the "
        "earlier weeks whose 12 months are over. Weeks inside a recession are left out.",
        "",
        "| Forecast | Sample | Weeks | Starts seen | Base rate | AUC (95% CI) | Log loss "
        "| Brier skill | Calibration (intercept, slope) | p vs base rate | Fits using the curve |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in sorted(study.cards, key=lambda c: (c.baseline, list(bl.SAMPLES).index(c.sample))):
        lines.append(
            f"| {'Yield curve' if c.baseline == MODEL else 'Base rate'} | {c.sample} | {c.weeks} "
            f"| {c.spells} | {c.base_rate:.1%} | {c.auc:.2f} ({c.auc_ci[0]:.2f}-{c.auc_ci[1]:.2f}) "
            f"| {c.log_loss:.3f} | {c.bss:+.2f} | {c.calib_intercept:.2f}, {c.calib_slope:.2f} "
            f"| {p_text(c.dm_p_vs_base)} | {c.years_with_slope or '-'} |"
        )
    return "\n".join([
        *lines,
        "",
        "## Limits",
        "",
        "- A handful of recessions: every interval here is wide. A start counts in both parts "
        "when its 12 months span them (1990).",
        "- Each fit uses a week once its 12 months are over, but NBER dates a recession up to 21 "
        "months late. The score as shown must wait for that (spec/decisions.md 2026-12-29).",
        "- The base rate is the expanding average of the earlier weeks, so its AUC says nothing.",
        "- The weeks left out close up, so the 52-week window of the Diebold-Mariano test spans "
        "more than a year around each recession.",
        "",
    ])  # fmt: skip
