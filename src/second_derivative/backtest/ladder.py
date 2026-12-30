"""Horizon ladder of Correction Risk: the pre-2000 gate of its 1- and 3-month chances
(`reports/ladder_v1.md`).

Each is a logistic regression on the log-odds of `vol_touch_prob` for that horizon, judged by
the conditions of `backtest.recession`. Design: spec/decisions.md 2026-12-29."""

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import recession as rc
from second_derivative.backtest.labels import CORRECTION, drawdown_label
from second_derivative.backtest.window import TRAINING, splits
from second_derivative.errors import DataError
from second_derivative.indicators.compute import weekly_values
from second_derivative.indicators.schema import Custom, IndicatorSpec
from second_derivative.provenance import library_versions
from second_derivative.store.asof import asof
from second_derivative.validation.mapping import fit_logit
from second_derivative.validation.pooled_study import event_count
from second_derivative.validation.tests import diebold_mariano

MODEL = "volatility"
HORIZONS = {1: 5, 3: 14}  # months ahead -> overlapping weekly rows of the Diebold-Mariano test
DEPTH = 0.10
SEED = 20261231


def horizon_spec(spec: IndicatorSpec, months: int) -> IndicatorSpec:
    """Return `vol_touch_prob` as the chance of a 10% fall within `months`."""
    if not isinstance(spec.transform, Custom):
        raise DataError("vol_touch_prob must be a custom transform")
    params = {**spec.transform.params, "depth": DEPTH, "horizon_years": months / 12.0}
    return spec.model_copy(
        update={
            "id": f"{spec.id}_{months}m",
            "transform": spec.transform.model_copy(update={"params": params}),
        }
    )


def load(
    con: duckdb.DuckDBPyConnection, specs: Mapping[str, IndicatorSpec]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the stated chance and the label of each horizon (columns) on the training grid."""
    grid = bl.grid()
    as_of = TRAINING.label_as_of
    spx, ndx = (asof(con, f"yahoo:{t}:close", as_of)["value"] for t in ("^GSPC", "^IXIC"))
    spec = specs["vol_touch_prob"]
    stated = {h: weekly_values(con, horizon_spec(spec, h), grid) for h in HORIZONS}
    labels = {h: drawdown_label(spx, ndx, CORRECTION, h) for h in HORIZONS}
    return pd.DataFrame(stated), pd.DataFrame(labels).loc[pd.DatetimeIndex(grid)]


def walk_forward(
    x: np.ndarray, y: np.ndarray, dates: pd.DatetimeIndex, months: int
) -> tuple[np.ndarray, str]:
    """Return each scored week's chance from the fit of the January before it, on the weeks
    whose window of `months` was over by then, and how many fits used `x`."""
    rows = np.flatnonzero(~np.isnan(x) & ~np.isnan(y))
    prob = np.full(len(x), np.nan)
    fits = splits(dates[rows], TRAINING, months)
    used = 0
    for s in fits:
        fit = fit_logit(x[rows[s.train]], y[rows[s.train]])
        used += int(fit.slope > 0)
        prob[rows[s.test]] = fit.predict(x[rows[s.test]])
    return prob, f"{used}/{len(fits)}"


def run(
    stated: pd.DataFrame, labels: pd.DataFrame, months: int, reps: int = bl.BOOT_REPS
) -> bl.Study:
    """Return one horizon's walk-forward study: volatility and the base rate."""
    dates = pd.DatetimeIndex(labels.index)
    y = labels[months].to_numpy(dtype="float64")
    q = np.clip(stated[months].to_numpy(dtype="float64"), bl.EPS, 1.0 - bl.EPS)
    x = np.log(q / (1.0 - q))
    model, used = walk_forward(x, y, dates, months)
    base, _ = walk_forward(np.zeros(len(y)), y, dates, months)
    rng = np.random.default_rng(SEED)
    cards = []
    for sample, (first, last) in TRAINING.samples.items():
        inside = (dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))
        ok = np.asarray(inside) & ~np.isnan(y)
        if np.isnan(model[ok]).any() or np.isnan(base[ok]).any():
            raise DataError(f"{months} months, {sample}: a week without a chance")
        for name, p, fits in ((MODEL, model, used), ("base_rate", base, "")):
            card = bl.score_card(name, "correction_risk", sample, y[ok], p[ok], base[ok],
                                 None, None, fits, rng, reps)  # fmt: skip
            dm = float("nan")
            if name == MODEL and not np.allclose(p[ok], base[ok], rtol=0.0, atol=1e-12):
                losses = [bl._losses(y[ok], z[ok]) for z in (p, base)]
                dm = diebold_mariano(losses[0], losses[1], HORIZONS[months]).p_a_better
            cards.append(replace(card, dm_p_vs_base=dm, spells=event_count(y, ok)))
    probs = pd.DataFrame({MODEL: model, "base_rate": base}, index=dates)
    return bl.Study(cards, probs, labels[[months]], stated[[months]])


def build_report(
    studies: Mapping[int, bl.Study], generated_at: datetime, snapshot: str, code: str
) -> str:
    """Return the gate report."""
    lines = [
        "# Horizon ladder of Correction Risk: gate before 2000",
        "",
        "Generated by `uv run sd ladder`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{code}`; seed {SEED}",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Libraries: {', '.join(f'{k} {v}' for k, v in library_versions().items())}",
        "",
        "The chance that the S&P 500 falls 10% or the Nasdaq 15% within the horizon, from market "
        "volatility alone. Design and conditions fixed before any number (spec/decisions.md "
        "2026-12-29). A horizon that misses shows its base rate and \"no proven skill\".",
    ]  # fmt: skip
    for h, study in studies.items():
        checks = rc.gate(study, MODEL)
        name = "1 month" if h == 1 else f"{h} months"
        lines += [
            "",
            f"## Within {name}: {'passed' if all(c.met for c in checks) else 'NOT passed'}",
            "",
            "| Condition | Result | Met |",
            "|---|---|---|",
            *(f"| {c.name} | {c.result} | {'yes' if c.met else '**no**'} |" for c in checks),
            "",
            "| Forecast | Sample | Weeks | Separate events | Base rate | AUC (95% CI) | Log loss "
            "| Brier skill | Calibration (intercept, slope) | p vs base rate | Fits using it |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in sorted(study.cards, key=lambda c: c.baseline):
            lines.append(
                f"| {'Volatility' if c.baseline == MODEL else 'Base rate'} | {c.sample} "
                f"| {c.weeks} | {c.spells} | {c.base_rate:.1%} "
                f"| {c.auc:.2f} ({c.auc_ci[0]:.2f}-{c.auc_ci[1]:.2f}) | {c.log_loss:.3f} "
                f"| {c.bss:+.2f} | {c.calib_intercept:.2f}, {c.calib_slope:.2f} "
                f"| {rc.p_text(c.dm_p_vs_base)} | {c.years_with_slope or '-'} |"
            )
    one, three = (studies[h].probs[MODEL] for h in HORIZONS)
    both = one.notna() & three.notna()
    return "\n".join([
        *lines,
        "",
        "## Limits",
        "",
        "- Separate events are few and cluster in a few declines, so the intervals are wide.",
        f"- The 3-month chance was below the 1-month chance on {(three < one)[both].mean():.1%} "
        "of weeks.",
        "- The AUC and the calibration slope are those of the yearly refitted chances pooled over "
        "30 years. Falls cluster in the 1970s, after two quiet decades, so the refitted average "
        "level alone scores far below 0.5: an AUC under 0.5 here does not mean that high "
        "volatility comes before fewer falls.",
        "- Stated chances below one in a million are cut there, which holds for many quiet weeks "
        "at 1 month.",
        "- Volatility says that large moves of either sign are likelier, not which way prices go.",
        "- The windows of the last weeks of 1999 end in early 2000, as in every training label.",
        "",
    ])  # fmt: skip
