"""The M7 report (`reports/m7_v1.md`): real inputs from the store, the study's results, and the
check against the targets that decide whether the hurdles are frozen as they stand (§10c.5,
§10c.7): test size at or below nominal, realised false discovery rate <= 10%, a random
indicator reaching grade C at most 5% of the time, bootstrap coverage, the noise line.
"""

import itertools
from dataclasses import dataclass
from datetime import date, datetime

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from second_derivative.analog.events import swing_declines
from second_derivative.backtest.labels import CORRECTION, drawdown_label
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.compute import history_as_of
from second_derivative.indicators.normalize import expanding_percentile
from second_derivative.indicators.registry import load_indicators
from second_derivative.provenance import git_hash, library_versions
from second_derivative.store.asof import asof
from second_derivative.validation.score import hurdle_p
from second_derivative.validation.simulation_study import BasketResult, Settings, size

TRAINING_END = date(1999, 12, 31)
SAMPLES = {"discovery": ("1970-01-01", "1989-12-31"), "replication": ("1990-01-01", "1999-12-31")}


@dataclass(frozen=True)
class RealInputs:
    """What the study takes from the real data: persistence and event counts."""

    persistence: dict[str, float]  # indicator id -> weekly lag-1 autocorrelation, 1970-1999
    missing: dict[str, str]  # indicator id -> why it has no pre-2000 history
    events: dict[str, int]  # sample -> 10% zigzag legs with the peak in the sample
    base_rate: dict[str, float]  # sample -> Correction Risk 12m label share


def real_inputs(con: duckdb.DuckDBPyConnection) -> RealInputs:
    """Return each pre-registered indicator's weekly persistence (lag-1 autocorrelation of its
    expanding percentile on the weekly grid, 1970-1999, data known on 1999-12-31) and the
    real event counts and base rates of the discovery and replication samples."""
    grid = pd.DatetimeIndex(weekly_grid(date(1928, 1, 1), TRAINING_END))
    persistence: dict[str, float] = {}
    missing: dict[str, str] = {}
    for spec_id, spec in load_indicators().items():
        try:
            h = history_as_of(con, spec, TRAINING_END)
        except DataError as exc:
            missing[spec_id] = str(exc)
            continue
        w = expanding_percentile(h).reindex(grid, method="ffill").dropna()
        w = w[w.index >= pd.Timestamp("1970-01-01")]
        if len(w) < 104:
            missing[spec_id] = "under two years of weekly history before 2000"
            continue
        persistence[spec_id] = float(w.autocorr(1))
    spx = asof(con, "yahoo:^GSPC:close", TRAINING_END)["value"]
    later = date(2001, 1, 31)  # labels of 1999 need 2000 prices: label data, not features
    spx_l = asof(con, "yahoo:^GSPC:close", later)["value"]
    ndx_l = asof(con, "yahoo:^IXIC:close", later)["value"]
    label = drawdown_label(spx_l, ndx_l, CORRECTION, 12).reindex(grid, method="ffill")
    swings = swing_declines(spx)
    events, base = {}, {}
    for name, (a, b) in SAMPLES.items():
        events[name] = sum(1 for d in swings if pd.Timestamp(a) <= d.peak <= pd.Timestamp(b))
        base[name] = float(label[a:b].dropna().mean())
    return RealInputs(persistence, missing, events, base)


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def _binom_se(p: float, n: int) -> float:
    return float(np.sqrt(max(p * (1 - p), 1e-12) / max(n, 1)))


@dataclass(frozen=True)
class Verdict:
    """The targets and whether the study met them."""

    size_ok: bool
    fdr_ok: bool
    grade_c_ok: bool

    @property
    def freeze_unchanged(self) -> bool:
        """True when every target is met, so the hurdles are frozen as §10b.10 states them."""
        return self.size_ok and self.fdr_ok and self.grade_c_ok


def noise_lines(runs: pd.DataFrame) -> dict[str, float]:
    """Return the 95th percentile of the null raw Accuracy Score, overall and by persistence
    third (the production noise line uses each indicator's own persistence)."""
    nulls = runs[runs.kind != "signal"]
    out = {"all": float(np.percentile(nulls.raw_score, 95))}
    cuts = np.quantile(nulls.phi, [1 / 3, 2 / 3])
    for label, mask in (
        (f"phi < {cuts[0]:.3f}", nulls.phi < cuts[0]),
        (f"{cuts[0]:.3f} <= phi < {cuts[1]:.3f}", (nulls.phi >= cuts[0]) & (nulls.phi < cuts[1])),
        (f"phi >= {cuts[1]:.3f}", nulls.phi >= cuts[1]),
    ):
        if mask.any():
            out[label] = float(np.percentile(nulls[mask].raw_score, 95))
    return out


def verdict(runs: pd.DataFrame, baskets: list[BasketResult]) -> Verdict:
    """Return whether the targets were met. Size: for every null type, the M3 rejection count
    at 5% and at the tier-A hurdle is consistent with the nominal rate (a one-sided binomial
    test of "size <= nominal" does not reject at 1%)."""
    ok = True
    for kind in ("ar1", "regime"):
        p = runs[runs.kind == kind].p_m3.to_numpy()
        for level in (0.05, hurdle_p("A")):
            k = int(np.sum(p <= level))
            if stats.binomtest(k, len(p), level, alternative="greater").pvalue < 0.01:
                ok = False
    fdr_ok = all(b.fdr <= 0.10 for b in baskets if b.signal_share > 0)
    grade_c_ok = all(b.null_grade_c <= 0.05 for b in baskets)
    return Verdict(ok, fdr_ok, grade_c_ok)


def build_report(
    real: RealInputs,
    runs: pd.DataFrame,
    dropped: int,
    baskets: list[BasketResult],
    tiers: dict[str, int],
    settings: Settings,
    seed: int,
    generated_at: datetime,
) -> str:
    """Return the Markdown report."""
    v = verdict(runs, baskets)
    lines: list[str] = [
        "# M7 pipeline simulation study, v1 (spec/10 §10c.5; phase 1 step 8)",
        "",
        "Generated by `uv run sd m7`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M}; code `{git_hash()}`; seed {seed}",
        "- Libraries: "
        + ", ".join(
            f"{k} {v}" for k, v in library_versions(("numpy", "pandas", "scipy", "arch")).items()
        ),
        f"- Runs: {len(runs)} completed, {dropped} dropped (a sample with one class only)",
        f"- Settings: discovery {settings.n_disc} weeks, replication {settings.n_rep} weeks, "
        f"{settings.surrogates} IAAFT surrogates per test (tail fit below 10 exceedances), "
        f"{settings.boot_reps} bootstrap draws per scheme, rotation shifts >= "
        f"{settings.rotation_min_shift} weeks",
        "",
        "## Verdict",
        "",
        f"- Test size at or below nominal (M3, 5% and tier-A hurdle, every null type): "
        f"**{'met' if v.size_ok else 'NOT met'}**",
        f"- Realised false discovery rate <= 10% (every signal share): "
        f"**{'met' if v.fdr_ok else 'NOT met'}**",
        f"- A random indicator reaches grade C <= 5% of the time: "
        f"**{'met' if v.grade_c_ok else 'NOT met'}**",
        "- Hurdles: "
        + (
            "**frozen as §10b.10 states them** (`config/hurdles.yaml`)."
            if v.freeze_unchanged
            else "**not frozen: a target was missed; the owner decides how to tighten them.**"
        ),
        "",
        "## Real inputs",
        "",
        "Event counts are 10% zigzag legs of the S&P 500 with the peak in the sample; base rates "
        "are the Correction Risk 12-month label share on the weekly grid.",
        "",
        "| Sample | Events | Base rate |",
        "|---|---|---|",
    ]
    for name in SAMPLES:
        lines.append(f"| {name} | {real.events[name]} | {_pct(real.base_rate[name])} |")
    lines += [
        "",
        f"Persistence (weekly lag-1 autocorrelation of the percentile, 1970-1999) of the "
        f"{len(real.persistence)} pre-registered indicators with pre-2000 history; each run "
        "draws one of these values:",
        "",
        "| Indicator | Persistence |",
        "|---|---|",
    ]
    for k, val in sorted(real.persistence.items(), key=lambda kv: kv[1]):
        lines.append(f"| `{k}` | {val:.4f} |")
    lines += ["", "No pre-2000 history (not in the persistence list):", ""]
    for k, why in sorted(real.missing.items()):
        lines.append(f"- `{k}`: {why}")
    nulls = runs[runs.kind != "signal"]
    lines += [
        "",
        "## Synthetic worlds",
        "",
        f"- Events per discovery sample: median {nulls.n_events_disc.median():.0f} "
        f"(10-90%: {nulls.n_events_disc.quantile(0.1):.0f}-{nulls.n_events_disc.quantile(0.9):.0f}); "  # noqa: E501
        f"replication: median {nulls.n_events_rep.median():.0f}",
        f"- Base rate in discovery: median {_pct(nulls.base_rate_disc.median())}",
        "",
        "## Test size (useless indicators)",
        "",
        "Share of null runs rejected at each level. Hurdles: tier A p <= 0.0062, B 0.00135, "
        'C 0.00023. The size target fails if a one-sided binomial test of "size <= nominal" '
        "rejects at 1% (M3, at 5% and at the tier-A hurdle).",
        "",
        "| Null | Test | n | 10% | 5% | 1% | tier A | tier B | tier C |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    levels = [0.10, 0.05, 0.01, hurdle_p("A"), hurdle_p("B"), hurdle_p("C")]
    for kind in ("ar1", "regime"):
        sub = runs[runs.kind == kind]
        for test in ("p_m3", "p_m2"):
            cells = [f"{_pct(size(sub[test], lv))}" for lv in levels]
            name = "M3 surrogates" if test == "p_m3" else "M2 rotation"
            lines.append(f"| {kind} | {name} | {len(sub)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Nominal ± 2 SE at these counts: "
        + ", ".join(
            f"{_pct(lv)} ± {_pct(2 * _binom_se(lv, len(runs[runs.kind == 'ar1'])))}"
            for lv in levels[:4]
        ),
        "",
        "## Power (useful indicators, M3 on the discovery sample)",
        "",
        "| True AUC | n | p < 5% | tier A | tier B | tier C | replicates (p < 5%) |",
        "|---|---|---|---|---|---|---|",
    ]
    sig = runs[runs.kind == "signal"]
    bins = [0.5, 0.6, 0.65, 0.7, 0.75, 1.0]
    for lo, hi in itertools.pairwise(bins):
        s = sig[(sig.true_auc >= lo) & (sig.true_auc < hi)]
        if len(s) == 0:
            continue
        cells = [_pct(size(s.p_m3, lv)) for lv in (0.05, *levels[3:])]
        lines.append(
            f"| {lo:.2f}-{hi:.2f} | {len(s)} | "
            + " | ".join(cells)
            + f" | {_pct(size(s.p_m3_rep, 0.05))} |"
        )
    lines += [
        "",
        "## Bootstrap coverage (95% AUC interval contains the true AUC)",
        "",
        "| Runs | n | Block | Episode | Wider of the two | Lower bound held (wider) |",
        "|---|---|---|---|---|---|",
    ]
    for label, sub in (("useless", nulls), ("useful", sig)):
        if len(sub) == 0:
            continue
        t = sub.true_auc
        block = (sub.auc_lo_block <= t) & (t <= sub.auc_hi_block)
        ep = (sub.auc_lo_ep <= t) & (t <= sub.auc_hi_ep)
        wide_is_block = (sub.auc_hi_block - sub.auc_lo_block) >= (sub.auc_hi_ep - sub.auc_lo_ep)
        w_lo = np.where(wide_is_block, sub.auc_lo_block, sub.auc_lo_ep)
        w_hi = np.where(wide_is_block, sub.auc_hi_block, sub.auc_hi_ep)
        wider = (w_lo <= t) & (t <= w_hi)
        lines.append(
            f"| {label} | {len(sub)} | {_pct(block.mean())} | {_pct(ep.mean())} | "
            f"{_pct(wider.mean())} | {_pct(np.mean(w_lo <= t))} |"
        )
    nl = noise_lines(runs)
    lines += [
        "",
        "## Accuracy Score (training, before gates) and the noise line",
        "",
        "Noise line = 95th percentile of useless indicators' raw score.",
        "",
        "| Persistence | Noise line |",
        "|---|---|",
    ]
    lines += [f"| {k} | {val:.1f} |" for k, val in nl.items()]
    lines += [
        "",
        "| Runs | n | median | reaches 25 | 50 | 70 |",
        "|---|---|---|---|---|---|",
    ]
    groups = [("useless", nulls)] + [
        (f"true AUC {lo:.2f}-{hi:.2f}", sig[(sig.true_auc >= lo) & (sig.true_auc < hi)])
        for lo, hi in itertools.pairwise(bins)
    ]
    for label, sub in groups:
        if len(sub) == 0:
            continue
        r = sub.raw_score
        lines.append(
            f"| {label} | {len(sub)} | {r.median():.1f} | {_pct(np.mean(r >= 25))} | "
            f"{_pct(np.mean(r >= 50))} | {_pct(np.mean(r >= 70))} |"
        )
    lines += [
        "",
        "## Baskets of the real size",
        "",
        "Tier sizes: "
        + ", ".join(f"{t} {n}" for t, n in tiers.items())
        + ". Benjamini-Hochberg within each tier, then the tier hurdle (M3 p). Signals are drawn "
        "from the useful runs (all true-AUC levels). A useless indicator reaches grade C when it "
        "passes the hurdle and its raw score is at least 25 and at the noise line.",
        "",
        "| Useful share | Realised FDR | Baskets with a false discovery | Power | Useless at grade C |",  # noqa: E501
        "|---|---|---|---|---|",
    ]
    for b in baskets:
        lines.append(
            f"| {_pct(b.signal_share)} | {_pct(b.fdr)} | {_pct(b.any_false)} | "
            f"{_pct(b.power) if b.power == b.power else '—'} | {_pct(b.null_grade_c)} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- One target (Correction Risk, 12 months) and one market; Bear Risk's few events and "
        "the pooled discovery markets are not simulated yet.",
        "- Gate 4 (rests on one episode) is not simulated: it needs a surrogate test per dropped "
        "episode. It can only lower scores, so the grade-C rate here is an upper bound.",
        "- Indicators in a basket are drawn independently; real ones share labels (positive "
        "dependence, under which Benjamini-Hochberg still controls the FDR).",
        "- The probability mapping is the sign-constrained logistic fit without Firth's "
        "correction (adequate at these base rates).",
        "- Synthetic markets test the machinery only, never a real indicator (§10c.5).",
    ]
    return "\n".join(lines) + "\n"
