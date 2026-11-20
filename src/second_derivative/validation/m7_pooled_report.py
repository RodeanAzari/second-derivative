"""Real inputs and `reports/m7_pooled_v1.md` for the pooled-discovery M7 study."""

import itertools
from dataclasses import dataclass
from datetime import date, datetime

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from second_derivative.backtest.labels import (
    CORRECTION,
    drawdown_label,
    market_label,
    market_threshold,
)
from second_derivative.provenance import git_hash, library_versions
from second_derivative.store.asof import asof
from second_derivative.validation import pooled_study as ps
from second_derivative.validation import simulation_study as sim
from second_derivative.validation.markets import MarketsConfig
from second_derivative.validation.score import hurdle_p

START, END = "1970-01-01", "1999-12-31"
LABEL_AS_OF = date(2003, 1, 31)  # labels of 1999 need 2000 data (labels may look ahead)
# Calibrated so the synthetic pool matches the real one (2026-11-20, 30 worlds per setting):
# - Non-US volatility = 0.75 x VOL x the market's real volatility ratio to the US. With the five
#   markets that have 1970-1999 data, 0.75 gave a median of 93 positive spells (real 86) and an
#   average market base rate of 19% (real 22%); 0.7 gave 85 and 15%, 0.8 gave 101 and 20%.
# - Weekly shock correlation 0.65: the average pairwise label correlation over all samples on
#   their shared months is then 0.39-0.42 (real 0.39; 0.5 gives 0.26, 0.6 gives 0.34). Pairs
#   with the US, Belgium and Spain cover 1985-1999 (1987, 1990, 1998), so the all-pairs figure
#   is higher than the five long markets' (0.29); the higher one is the stricter choice.
# With both, the full pool has a median of about 98 spells (real 86): power is, if anything,
# slightly flattered.
RET_CORR = 0.65
VOL_SCALE = 0.75


@dataclass(frozen=True)
class MarketInputs:
    """One discovery sample's real pre-2000 facts."""

    code: str
    first: str  # first month in the sample
    months: int
    vol: float  # annualised volatility of monthly log changes of the monthly-average index
    threshold: float  # T_m (the US: 10% on daily closes)
    spells: int
    base_rate: float


@dataclass(frozen=True)
class PooledInputs:
    """What the pooled study takes from the real data."""

    markets: list[MarketInputs]  # the US first
    label_corr: float  # average pairwise label correlation on shared months
    vol_us_monthly: float


def _monthly_mean(closes: pd.Series) -> pd.Series:
    return closes.resample("MS").mean().dropna()


def _vol(levels: pd.Series) -> float:
    r = np.log(levels[START:END]).diff().dropna()
    return float(r.std() * np.sqrt(12))


def pooled_inputs(con: duckdb.DuckDBPyConnection, cfg: MarketsConfig) -> PooledInputs:
    """Return each discovery sample's span, volatility, T_m, events and base rate (1970-1999;
    the US 1970-1989 on month-end weeks of its daily-close label) and the label correlation."""
    spx = asof(con, "yahoo:^GSPC:close", LABEL_AS_OF)["value"]
    ndx = asof(con, "yahoo:^IXIC:close", LABEL_AS_OF)["value"]
    vol_us = _vol(_monthly_mean(spx))
    us_daily = drawdown_label(spx, ndx, CORRECTION, 12)
    us = us_daily.resample("MS").last()  # the label on the month's last trading day
    labels = {"US": us["1970-01-01":"1989-12-31"]}
    rows = [
        MarketInputs("US", "1970-01", len(labels["US"]), vol_us, CORRECTION.spx,
                     ps._spells(labels["US"].to_numpy()), float(labels["US"].mean()))
    ]  # fmt: skip
    for code in cfg.discovery:
        levels = asof(con, f"fred:{cfg.markets[code].share.id}", LABEL_AS_OF)["value"]
        vol = _vol(levels)
        t = market_threshold(vol, vol_us)
        lab = market_label(levels, t)[START:END].dropna()
        labels[code] = lab
        rows.append(
            MarketInputs(code, f"{lab.index[0]:%Y-%m}", len(lab), vol, t,
                         ps._spells(lab.to_numpy()), float(lab.mean()))
        )  # fmt: skip
    frame = pd.DataFrame(labels)
    grid = pd.date_range(START, END, freq="MS")
    frame = frame.reindex(grid)
    masks = frame.notna().to_numpy()
    return PooledInputs(rows, ps.label_corr(frame.to_numpy(), masks), vol_us)


def market_specs(inputs: PooledInputs) -> tuple[ps.MarketSpec, ...]:
    """Return the synthetic pool's samples: real spans and thresholds, scaled volatilities."""
    grid = pd.date_range(START, END, freq="MS")
    out = [ps.MarketSpec("US", sim.VOL, CORRECTION.spx, 0, ps.US_DISCOVERY_MONTHS, False)]
    for m in inputs.markets[1:]:
        first = int(grid.searchsorted(pd.Timestamp(f"{m.first}-01")))
        vol = VOL_SCALE * sim.VOL * m.vol / inputs.vol_us_monthly
        out.append(ps.MarketSpec(m.code, vol, m.threshold, first, ps.MONTHS, True))
    return tuple(out)


@dataclass(frozen=True)
class PooledVerdict:
    """The pooled study's targets."""

    size_ok: bool
    fdr_ok: bool


def verdict(runs: pd.DataFrame, baskets: list[sim.BasketResult]) -> PooledVerdict:
    """Size: for each null type, the pooled-test rejections at 5% and at the tier-A hurdle are
    consistent with the nominal rate (one-sided binomial test at 1%, as in the US-only study).
    FDR: at most 10% at every positive signal share."""
    ok = True
    for kind in ("ar1", "regime"):
        p = runs[runs.kind == kind].p_pooled.to_numpy()
        for level in (0.05, hurdle_p("A")):
            k = int(np.sum(p <= level))
            if stats.binomtest(k, len(p), level, alternative="greater").pvalue < 0.01:
                ok = False
    return PooledVerdict(ok, all(b.fdr <= 0.10 for b in baskets if b.signal_share > 0))


def baskets_frame(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the runs in the shape `compose_baskets` reads (pooled p as the discovery p).
    Grade C is not assessed here: the Accuracy Score and noise line come from the US study."""
    return pd.DataFrame(
        {"kind": runs.kind, "p_m3": runs.p_pooled, "raw_score": np.zeros(len(runs))}
    )


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def _levels() -> list[tuple[str, float]]:
    return [("10%", 0.10), ("5%", 0.05), ("1%", 0.01), ("tier A", hurdle_p("A")),
            ("tier B", hurdle_p("B")), ("tier C", hurdle_p("C"))]  # fmt: skip


def build_report(
    inputs: PooledInputs,
    runs: pd.DataFrame,
    dropped: int,
    baskets: list[sim.BasketResult],
    tiers: dict[str, int],
    settings: ps.PooledSettings,
    seed: int,
    generated_at: datetime,
) -> str:
    """Return `reports/m7_pooled_v1.md` as Markdown."""
    versions = ", ".join(
        f"{k} {v}" for k, v in library_versions(("numpy", "pandas", "scipy")).items()
    )
    v = verdict(runs, baskets)
    nulls = runs[runs.kind != "signal"]
    sigs = runs[runs.kind == "signal"]
    total_spells = sum(m.spells for m in inputs.markets)
    n_samples = len(inputs.markets)
    n_eff = total_spells / (1 + (n_samples - 1) * inputs.label_corr)
    lines = [
        "# M7 pooled discovery study, v1 (spec/10 §10c.5; phase 1 step 8, part 4)",
        "",
        "Generated by `uv run sd m7-pooled`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`; seed {seed}",
        f"- Libraries: {versions}",
        f"- Runs: {len(runs)} completed, {dropped} dropped (a sample with one class only)",
        f"- Settings: {ps.MONTHS} months on one calendar after a {ps.BURN_MONTHS}-month "
        f"burn-in, {settings.surrogates} multivariate IAAFT surrogates per test (tail fit), "
        f"{settings.boot_reps} calendar-block bootstrap draws (mean block by Politis-White "
        f"over every sample's indicator, at least {settings.min_block_months:.0f} months), "
        f"shock correlation {settings.ret_corr}, "
        f"indicator correlation drawn from {list(ps.IND_CORRS)}",
        "",
        "The US-only study (`reports/m7_v1.md`) froze the hurdles and found almost no power "
        "on US 1970-1989 alone. The spec tests the hurdles on the pooled discovery samples "
        "instead (§10c 'Hurdles in Monte Carlo terms'): this study checks that pooled test's "
        "size, power and false discovery rate. The hurdles are not changed by it.",
        "",
        "## Verdict",
        "",
        f"- Pooled test size at or below nominal (5% and tier-A hurdle, every null type): "
        f"**{'met' if v.size_ok else 'NOT met'}**",
        f"- Realised false discovery rate <= 10% (every signal share): "
        f"**{'met' if v.fdr_ok else 'NOT met'}**",
        "",
        "## Real inputs (discovery samples, pre-2000)",
        "",
        "International labels use the OECD monthly-average index and T_m = 10% x the "
        "market's volatility / the US's (both from monthly averages, 1970-1999), rounded to "
        "the nearest 5%, at least 10% (§10c.3). The US sample is 1970-1989 on its usual "
        "daily-close label, read at month ends.",
        "",
        "| Sample | From | Months | Volatility | T_m | Spells | Base rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in inputs.markets:
        lines.append(
            f"| {m.code} | {m.first} | {m.months} | {_pct(m.vol)} | {_pct(m.threshold)} | "
            f"{m.spells} | {_pct(m.base_rate)} |"
        )
    lines += [
        "",
        f"Average pairwise label correlation: {inputs.label_corr:.2f}. Spells in all: "
        f"{total_spells}; effective n_eff = n / (1 + (m - 1) rho) = {n_eff:.0f} "
        f"(m = {n_samples}), against {inputs.markets[0].spells} for the US sample alone.",
        "",
        "## Synthetic pools",
        "",
        f"- Spells per pool: median {runs.events.median():.0f} (10-90%: "
        f"{runs.events.quantile(0.1):.0f}-{runs.events.quantile(0.9):.0f}); real "
        f"{total_spells}",
        f"- Label correlation: median {runs.label_corr.median():.2f}; real {inputs.label_corr:.2f}",
        "",
        "## Test size (useless indicators)",
        "",
        "Share of null runs rejected. The US-only column uses the same surrogates on the US "
        "sample's months only (240 month ends, so it differs slightly from the weekly "
        "US-only study).",
        "",
        "| Null | Test | n | " + " | ".join(name for name, _ in _levels()) + " |",
        "|---|---|---|" + "---|" * len(_levels()),
    ]
    for kind in ("ar1", "regime"):
        sub = runs[runs.kind == kind]
        for label, col in (("pooled", "p_pooled"), ("US only", "p_us")):
            cells = " | ".join(_pct(sim.size(sub[col], lv)) for _, lv in _levels())
            lines.append(f"| {kind} | {label} | {len(sub)} | {cells} |")
    lines += [
        "",
        "By indicator correlation across markets (pooled test, all nulls):",
        "",
        "| Indicator correlation | n | 5% | tier A |",
        "|---|---|---|---|",
    ]
    for rho in ps.IND_CORRS:
        sub = nulls[np.isclose(nulls.ind_corr, rho)]
        lines.append(
            f"| {rho} | {len(sub)} | {_pct(sim.size(sub.p_pooled, 0.05))} | "
            f"{_pct(sim.size(sub.p_pooled, hurdle_p('A')))} |"
        )
    bins = [0.5, 0.55, 0.6, 0.65, 0.7, 1.0]
    lines += [
        "",
        "## Power (useful indicators)",
        "",
        "| True pooled AUC | n | pooled p < 5% | tier A | tier B | tier C | US only p < 5% | "
        "tier A |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for lo, hi in itertools.pairwise(bins):
        sub = sigs[(sigs.true_auc >= lo) & (sigs.true_auc < hi)]
        if len(sub) == 0:
            continue
        lines.append(
            f"| {lo:.2f}-{hi:.2f} | {len(sub)} | {_pct(sim.size(sub.p_pooled, 0.05))} | "
            f"{_pct(sim.size(sub.p_pooled, hurdle_p('A')))} | "
            f"{_pct(sim.size(sub.p_pooled, hurdle_p('B')))} | "
            f"{_pct(sim.size(sub.p_pooled, hurdle_p('C')))} | "
            f"{_pct(sim.size(sub.p_us, 0.05))} | {_pct(sim.size(sub.p_us, hurdle_p('A')))} |"
        )
    cover_null = float(np.mean((nulls.ci_lo <= 0.5) & (nulls.ci_hi >= 0.5)))
    cover_sig = float(np.mean((sigs.ci_lo <= sigs.true_auc) & (sigs.true_auc <= sigs.ci_hi)))
    lower_sig = float(np.mean(sigs.ci_lo <= sigs.true_auc))
    lines += [
        "",
        "## Calendar-block bootstrap coverage (95% interval of the pooled AUC)",
        "",
        "| Runs | n | Contains the true AUC | Lower bound held |",
        "|---|---|---|---|",
        f"| useless | {len(nulls)} | {_pct(cover_null)} | "
        f"{_pct(float(np.mean(nulls.ci_lo <= 0.5)))} |",
        f"| useful | {len(sigs)} | {_pct(cover_sig)} | {_pct(lower_sig)} |",
        "",
        "## Baskets of the real size (pooled p)",
        "",
        "Tier sizes: " + ", ".join(f"{t} {n}" for t, n in tiers.items()) + ". "
        "Benjamini-Hochberg within each tier, then the tier hurdle on the pooled p.",
        "",
        "| Useful share | Realised FDR | Baskets with a false discovery | Power |",
        "|---|---|---|---|",
    ]
    for b in baskets:
        power = "—" if np.isnan(b.power) else _pct(b.power)
        lines.append(f"| {_pct(b.signal_share)} | {_pct(b.fdr)} | {_pct(b.any_false)} | {power} |")
    lines += [
        "",
        "## Limits",
        "",
        "- Every market's indicator is a version of the same indicator with the same "
        "persistence; real indicators abroad are built from local data where they can be "
        "(§10c.3) and US-only indicators get no pool at all.",
        "- Synthetic samples share one calendar; real ones start at different dates (Belgium "
        "and Spain in 1985). Surrogates are made on the common calendar and each sample's "
        "months are taken from them, as here.",
        "- One target (Correction Risk, 12 months). Bear Risk abroad needs its own T_m rule.",
        "- The Accuracy Score, its noise line and grade C come from the US study; this study "
        "covers the discovery test only.",
        "- Synthetic markets test the machinery only, never a real indicator (§10c.5).",
        "",
    ]
    return "\n".join(lines)
