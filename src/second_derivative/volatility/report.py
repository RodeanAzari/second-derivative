"""`reports/volatility_walkforward.md`: the pre-2000 walk-forward, losses and the selection of
the published rung per window (phase 3d step 4; design in spec/decisions.md 2026-12-18).

Gate tests are step 7's (`reports/volatility_gate.md`); this report records what was chosen
and why, and the comparisons that do not choose.
"""

from collections.abc import Mapping
from datetime import datetime

import numpy as np
import pandas as pd

from second_derivative.provenance import git_hash, library_versions
from second_derivative.validation.coverage import coverage
from second_derivative.volatility import evaluate as ev
from second_derivative.volatility import forecast as fc
from second_derivative.volatility.config import VolatilityConfig

MCS_SIZE = 0.10
MCS_REPS = 2000
MCS_SEED = 20261218
RANGE_OUTSIDE_RATE = 0.20
REALISED_START = pd.Timestamp("1940-01-01")


def _models(frame: pd.DataFrame) -> list[str]:
    return [c.split(":")[0] for c in frame.columns if c.endswith(":mean")]


def _fmt(x: float, digits: int = 4) -> str:
    return "-" if not np.isfinite(x) else f"{x:.{digits}f}"


def loss_table(frame: pd.DataFrame, models: list[str], days: int) -> pd.DataFrame:
    """Return mean losses per model on the rows where every model in `models` and the target
    are known: daily rows and non-overlapping windows."""
    cols = [f"{m}:mean" for m in models] + ["target"]
    rows = frame.loc[:, cols].dropna()
    spaced = rows.loc[ev.non_overlapping(pd.DatetimeIndex(rows.index), days)]
    out = {}
    target, target_spaced = rows["target"].to_numpy(), spaced["target"].to_numpy()
    for m in models:
        mean, mean_spaced = rows[f"{m}:mean"].to_numpy(), spaced[f"{m}:mean"].to_numpy()
        out[m] = {
            "qlike_daily": float(ev.qlike(target, mean).mean()),
            "qlike_windows": float(ev.qlike(target_spaced, mean_spaced).mean()),
            "squared_error_daily": float(ev.squared_error(target, mean).mean()),
            "abs_error_points": float(ev.abs_error_vol_points(target, mean).mean()),
        }
    table = pd.DataFrame(out).T
    table.attrs["n_daily"], table.attrs["n_windows"] = len(rows), len(spaced)
    table.attrs["start"], table.attrs["end"] = rows.index.min(), rows.index.max()
    return table


def _loss_lines(table: pd.DataFrame, benchmark: str | None) -> list[str]:
    head = (
        "| Model | QLIKE (daily) | QLIKE (non-overlapping) | Squared error x 1e4 "
        "| Mean abs. error (vol points) |"
    )
    lines = [
        head + (" Skill vs `vol_implied` |" if benchmark else ""),
        "|---|---|---|---|---|" + ("---|" if benchmark else ""),
    ]
    for m, r in table.iterrows():
        cells = [
            f"`{m}`",
            _fmt(r["qlike_daily"]),
            _fmt(r["qlike_windows"]),
            _fmt(1e4 * r["squared_error_daily"], 3),
            _fmt(r["abs_error_points"], 2),
        ]
        if benchmark:
            skill = 1.0 - r["qlike_daily"] / table.loc[benchmark, "qlike_daily"]
            cells.append(f"{100 * skill:+.1f}%")
        lines.append("| " + " | ".join(cells) + " |")
    a = table.attrs
    lines += [
        "",
        f"Rows: {a['n_daily']:,} daily forecasts, {a['start']:%Y-%m-%d} to {a['end']:%Y-%m-%d}; "
        f"{a['n_windows']} non-overlapping windows.",
    ]
    return lines


def _selection_lines(sel: fc.Selection) -> list[str]:
    lines = [
        f"**Published: `{sel.published}`**"
        + (
            " (our forecast adds nothing to option prices at this horizon)"
            if sel.adds_nothing
            else ""
        )
        + f". Highest rung that beat the rung below it: `{sel.candidate or 'none'}`. "
        f"{sel.n_rows:,} common daily rows; Diebold-Mariano (HLN) on daily QLIKE, horizon "
        f"{fc.DM_HORIZON_SESSIONS[sel.calendar_days]} sessions, beats when p < {fc.BEATS_P}.",
        "",
        "| Rung | Against | Mean QLIKE | Mean QLIKE (against) | p (rung better) | Beats |",
        "|---|---|---|---|---|---|",
    ]
    for c in sel.comparisons:
        lines.append(
            f"| `{c.upper}` | `{c.lower}` | {_fmt(c.mean_qlike_upper)} | "
            f"{_fmt(c.mean_qlike_lower)} | {_fmt(c.p_upper_better, 3)} | "
            f"{'yes' if c.beats else 'no'} |"
        )
    return lines


def _tests_lines(frame: pd.DataFrame, models: list[str], days: int) -> list[str]:
    rows = fc.common_rows(frame, models)
    h = fc.DM_HORIZON_SESSIONS[days]
    target = rows["target"].to_numpy()
    losses = pd.DataFrame({m: ev.qlike(target, rows[f"{m}:mean"].to_numpy()) for m in models})
    mcs = ev.model_confidence_set(losses, size=MCS_SIZE, block_size=h, reps=MCS_REPS, seed=MCS_SEED)
    med = frame.loc[rows.index, [f"{m}:median" for m in models]]
    log_target = np.log(target)
    lines = [
        f"Model Confidence Set ({MCS_SIZE:.0%}, range statistic, stationary bootstrap, block {h}, "
        f"{MCS_REPS} reps) and Mincer-Zarnowitz on log variance of the median forecast "
        f"(HAC lag {h - 1}; unbiased: intercept 0, slope 1). Encompassing: log realised on "
        "`vol_implied` and the rung together; the rung adds to option prices when its "
        "coefficient is positive and significant.",
        "",
        "| Model | MCS p | In set | MZ intercept | MZ slope | MZ p (unbiased) "
        "| Encompassing coef. | p (adds to implied) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    log_implied = np.log(med["vol_implied:median"].to_numpy())
    for m in models:
        log_m = np.log(med[f"{m}:median"].to_numpy())
        mz = ev.mincer_zarnowitz(log_target, log_m, h - 1)
        if m == "vol_implied":
            enc = "-", "-"
        else:
            e = ev.encompassing(log_target, log_implied, log_m, h - 1)
            enc = _fmt(e.model_coefficient, 3), _fmt(e.p_model_adds, 3)
        lines.append(
            f"| `{m}` | {_fmt(mcs[m], 3)} | {'yes' if mcs[m] > MCS_SIZE else 'no'} | "
            f"{_fmt(mz.intercept, 3)} | {_fmt(mz.slope, 3)} | {_fmt(mz.p_value, 3)} | "
            f"{enc[0]} | {enc[1]} |"
        )
    return lines


def _range_lines(frame: pd.DataFrame, models: list[str], days: int) -> list[str]:
    lines = [
        "| Model | Windows | Outside the 80% range | Kupiec p | Christoffersen p |",
        "|---|---|---|---|---|",
    ]
    for m in models:
        cols = [f"{m}:low", f"{m}:high", "target"]
        if not set(cols) <= set(frame.columns):
            continue
        rows = frame.loc[:, cols].dropna()
        rows = rows.loc[ev.non_overlapping(pd.DatetimeIndex(rows.index), days)]
        if len(rows) < 2:
            continue
        hits = ((rows["target"] < rows[f"{m}:low"]) | (rows["target"] > rows[f"{m}:high"])).astype(
            int
        )
        cov = coverage(hits.to_numpy(), RANGE_OUTSIDE_RATE)
        lines.append(
            f"| `{m}` | {cov.n} | {cov.hits / cov.n:.1%} | {_fmt(cov.p_pof, 3)} | "
            f"{_fmt(cov.p_ind, 3)} |"
        )
    return lines


def _fit_lines(fit: fc.YearFit, cfg: VolatilityConfig) -> list[str]:
    g = fit.garch
    lines = [
        f"GARCH (percent returns): omega {g.omega:.4f}, alpha {g.alpha:.4f}, gamma {g.gamma:.4f}, "
        f"beta {g.beta:.4f}, nu {g.nu:.2f}, persistence {g.alpha + g.gamma / 2 + g.beta:.4f}; "
        f"{g.n_obs:,} returns.",
        "",
        "| Rung | Window (days) | Intercept | Coefficients | Residual var. (log) | Rows |",
        "|---|---|---|---|---|---|",
    ]
    for rung in cfg.rungs:
        for days in cfg.windows_calendar_days:
            f = fit.rungs.get((rung.id, days))
            if f is None:
                continue
            coefs = ", ".join(f"{k} {v:+.3f}" for k, v in f.coefficients.items())
            lines.append(
                f"| `{rung.id}` | {days} | {f.intercept:+.3f} | {coefs} | "
                f"{f.residual_variance:.3f} | {f.n_obs:,} |"
            )
    return lines


def build_report(
    wf: fc.WalkForward,
    selections: Mapping[int, fc.Selection],
    cfg: VolatilityConfig,
    proxy_rows: int,
    generated_at: datetime,
    snapshot: str,
    score_cache: str,
) -> str:
    """Return `reports/volatility_walkforward.md`."""
    versions = ", ".join(
        f"{k} {x}" for k, x in library_versions(("numpy", "pandas", "scipy", "arch")).items()
    )
    lines = [
        "# Volatility walk-forward and selection (phase 3d step 4)",
        "",
        "Generated by `uv run sd vol-walkforward`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Correction Risk and regime from the market score cache of `{score_cache}`",
        f"- Libraries: {versions}",
        "- Training data only: nothing after 1999-12-31 is read; a window ending after it is "
        "unknown.",
        "- Design, fixed before this run: `spec/decisions.md` 2026-12-18 (step 3 forms, step 4 "
        "test design).",
        f"- Implied input: VIX from 1990; VXO before (flagged proxy): {proxy_rows:,} rows.",
        "",
        "## Published rung per window",
        "",
        "| Window | Published | Highest rung beating the one below |",
        "|---|---|---|",
    ]
    for days, sel in selections.items():
        lines.append(f"| {days} days | `{sel.published}` | `{sel.candidate or 'none'}` |")
    for days in cfg.windows_calendar_days:
        frame = wf.forecasts[days]
        models = [m for m in (*fc.LADDER, *fc.BRANCHES) if m in _models(frame)]
        rows_1990 = frame.loc[frame.index >= fc.SELECTION_START]
        realised = frame.loc[frame.index >= REALISED_START]
        lines += [
            "",
            f"## {days}-day window",
            "",
            "### Selection (1990-1999)",
            "",
            *_selection_lines(selections[days]),
            "",
            "### Losses, 1990-1999, every rung",
            "",
            *_loss_lines(loss_table(rows_1990, models, days), "vol_implied"),
            "",
            "### Losses, 1940-1999, realised-only rungs",
            "",
            *_loss_lines(loss_table(realised, list(fc.REALISED_ONLY), days), None),
            "",
            "### Model Confidence Set, bias and encompassing (1990-1999)",
            "",
            *_tests_lines(frame, models, days),
            "",
            "### 80% range on non-overlapping windows (reported; tested at the gate, step 7)",
            "",
            *_range_lines(frame, models, days),
        ]
    lines += [
        "",
        f"## Frozen fit (made {wf.fits[fc.FROZEN_REFIT_YEAR].refit}; used for live readings)",
        "",
        *_fit_lines(wf.fits[fc.FROZEN_REFIT_YEAR], cfg),
        "",
        "## Limits",
        "",
        "- Ten years of implied history (1990-1999) decide the selection; the non-overlapping "
        "window counts are under each loss table. The grade is provisional until the holdout "
        "is opened in phase 4.",
        "- The choice of rung uses all of 1990-1999, so a forecast shown for a date before 2000 "
        "is out of sample for its fit but not for the choice of model.",
        "- FRED stamps each VIX close the next day: the implied input at a date is usually the "
        "previous day's close.",
        "- FOMC meetings are counted from 1994 only; before then the event count holds CPI and "
        "jobs-report days only.",
        "",
    ]
    return "\n".join(lines)
