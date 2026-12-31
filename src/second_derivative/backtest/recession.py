"""Recession Risk from the yield curve alone: the pre-2000 gate (`reports/recession_v1.md`).

The score is the chance that an NBER recession starts within 12 months, from a logistic
regression on the level of `curve_10y3m`: the `yield_curve` baseline of `backtest.baselines`,
unchanged. Design, gate and what was known beforehand: spec/decisions.md 2026-12-29. `shown` is
the chance the web app shows, for every week to today; it scores nothing."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from second_derivative.backtest import baselines as bl
from second_derivative.backtest.labels import add_months
from second_derivative.backtest.window import Window
from second_derivative.errors import DataError
from second_derivative.indicators.compute import weekly_values
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.provenance import library_versions
from second_derivative.scores.trend import trend_table
from second_derivative.validation.mapping import fit_logit
from second_derivative.validation.metrics import log_loss
from second_derivative.validation.pooled_study import event_count

CURVE = "curve_10y3m"
MODEL = "yield_curve"
SEED = 20261229
MAX_P = 0.10  # one-sided Diebold-Mariano against the base rate
SLOPE = (0.5, 2.0)  # calibration slope
WHOLE, *PARTS = bl.SAMPLES
# NBER dates a recession up to 21 months late, so a week teaches the shown chance only then.
WAIT_MONTHS = bl.HORIZON_MONTHS + bl.NBER_DATING_LAG_MONTHS
LAST_FIT = 2000  # nothing is trained on later years (CLAUDE.md §2 rule 3)
NORMAL, FROZEN = "normal level", "frozen average"  # the holdout's two rivals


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


def learned_from(curve: pd.Series, label: pd.Series, year: int) -> np.ndarray:
    """Return which weeks the fit of January `year` learns from: settled by then
    (`WAIT_MONTHS`), with a curve and a label."""
    settled = pd.DatetimeIndex(add_months(pd.DatetimeIndex(curve.index), WAIT_MONTHS))
    known = curve.notna().to_numpy() & label.reindex(curve.index).notna().to_numpy()
    return np.asarray(known & (settled < pd.Timestamp(year, 1, 1)))


def shown(
    curve: pd.Series, label: pd.Series, normal: pd.Series, last_fit: int = LAST_FIT
) -> pd.DataFrame:
    """Return, per week, the chance (%) that a recession starts within 12 months with its trend,
    `normal_level` (how often one followed, %) and the curve itself. Refitted each January from
    1970 on the weeks settled by then; the fit of January `last_fit` stays in force."""
    weeks = pd.DatetimeIndex(curve.index)
    model = next(b for b in bl.BASELINES if b.id == MODEL)
    x = bl.model_input(model, curve, len(weeks))
    y = label.reindex(weeks).to_numpy(dtype="float64")
    chance = np.full(len(weeks), np.nan)
    for year in range(bl.FIRST_TEST_YEAR, last_fit + 1):
        train = learned_from(curve, label, year)
        use = (weeks.year >= year if year == last_fit else weeks.year == year) & ~np.isnan(x)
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


@dataclass(frozen=True)
class Holdout:
    """The shown chance on one window's scored weeks, against its two rivals."""

    window: Window
    cards: dict[str, bl.Card]  # rival -> the chance's card with that rival as the base
    rival_loss: dict[str, float]
    frozen_rate: float
    learned: int  # weeks the fit in force learned from
    missing: int  # scored weeks without a chance, left out
    # Per part and per decade: weeks, starts, log loss of the chance and of both rivals.
    parts: pd.DataFrame  # the first two thirds of the window's years and the rest
    decades: pd.DataFrame


def holdout(
    curve: pd.Series, label: pd.Series, normal: pd.Series, window: Window,
    rng: np.random.Generator, boot_reps: int = bl.BOOT_REPS,
) -> Holdout:  # fmt: skip
    """Score `shown` on `window` with the fit of its first scored year in force (design:
    spec/decisions.md 2026-12-30)."""
    first = window.first_test_year
    y_all = label.reindex(curve.index)
    train = learned_from(curve, y_all, first)
    frozen = float(y_all.to_numpy(dtype="float64")[train].mean())
    chance = shown(curve, y_all, normal, first)["level"] / 100.0
    weeks = pd.DatetimeIndex(curve.index)
    asked = np.asarray((weeks.year >= first) & y_all.notna())
    ok = asked & chance.notna().to_numpy()
    y, p = y_all[ok].to_numpy(dtype="float64"), chance[ok].to_numpy(dtype="float64")
    rivals = {NORMAL: normal.reindex(weeks)[ok].to_numpy(dtype="float64") / 100.0,
              FROZEN: np.full(int(ok.sum()), frozen)}  # fmt: skip
    if not all(np.isfinite(r).all() for r in rivals.values()):
        raise DataError("a scored week has no normal level")
    sample = next(iter(window.samples))
    cards = {
        k: replace(
            bl.score_card(MODEL, "recession_risk", sample, y, p, r, None, None, "", rng, boot_reps),
            spells=event_count(y_all.to_numpy(dtype="float64"), ok),
        )
        for k, r in rivals.items()
    }

    def losses(names: pd.Series) -> pd.DataFrame:
        """Return weeks, starts and every log loss per name (one name per week of the grid)."""
        rows = []
        for name in names[ok].unique():
            part = ok & (names == name).to_numpy()
            s = part[ok]
            rows.append({
                "years": name, "weeks": int(s.sum()),
                "starts": event_count(y_all.to_numpy(dtype="float64"), part),
                "chance": log_loss(y[s], p[s]), **{k: log_loss(y[s], r[s])
                                                   for k, r in rivals.items()},
            })  # fmt: skip
        return pd.DataFrame(rows)

    last = window.grid_end.year
    cut = first + round(2 * (last - first + 1) / 3)  # the gate's 20 of 30 years
    parts = np.where(weeks.year < cut, f"{first}-{cut - 1}", f"{cut}-{last}")
    decades = [f"{d}s" for d in weeks.year // 10 * 10]
    return Holdout(window, cards, {k: log_loss(y, r) for k, r in rivals.items()}, frozen,
                   int(train.sum()), int(asked.sum() - ok.sum()),
                   losses(pd.Series(parts, index=weeks)),
                   losses(pd.Series(decades, index=weeks)))  # fmt: skip


def holdout_gate(h: Holdout) -> list[Check]:
    """Return the conditions of the holdout: better than each rival, in each part too, and
    calibrated."""
    checks = [
        Check(
            f"Better than the {k} (one-sided p < {MAX_P:.2f})",
            f"log loss {c.log_loss:.3f} against {h.rival_loss[k]:.3f}, p {p_text(c.dm_p_vs_base)}",
            c.log_loss < h.rival_loss[k] and c.dm_p_vs_base < MAX_P,
        )
        for k, c in h.cards.items()
    ]
    slope, t = h.cards[NORMAL].calib_slope, h.parts
    rival = t[[NORMAL, FROZEN]].min(axis=1)  # the better one in each part
    checks.append(Check(
        "Better than both in each part",
        "; ".join(f"{n}: {a:.3f} against {b:.3f}"
                  for n, a, b in zip(t["years"], t["chance"], rival, strict=True)),
        len(t) == 2 and bool((t["chance"] < rival).all()),
    ))  # fmt: skip
    return [*checks, Check(f"Calibration slope between {SLOPE[0]} and {SLOPE[1]}",
                           p_num(slope), SLOPE[0] <= slope <= SLOPE[1])]  # fmt: skip


def p_num(v: float) -> str:
    return "n/a" if np.isnan(v) else f"{v:.2f}"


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
