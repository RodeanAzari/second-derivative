"""Real inputs, verdict and report of the power study (`reports/m7_v3.md`; `power_study`)."""

import itertools
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from second_derivative.backtest import scorecards as scs
from second_derivative.backtest.labels import CORRECTION, market_label
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.compute import history_as_of
from second_derivative.indicators.normalize import expanding_percentile
from second_derivative.indicators.registry import load_indicators
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.provenance import library_versions
from second_derivative.store.asof import asof
from second_derivative.validation import pooled_study as ps
from second_derivative.validation import power_study as pw
from second_derivative.validation import simulation_study as sim
from second_derivative.validation.markets import MarketsConfig
from second_derivative.validation.score import hurdle_p

TRAINING_END = date(1999, 12, 31)
SHARES = (0.0, 0.05, 0.10, 0.20)
TARGET = 0.10  # false finds over all finds
GRADE_C_TARGET = 0.05
SIZE_LEVEL = 0.01  # of all the size tests together
# How the made-up pool was matched to the real one, on labels alone (spec/decisions.md
# 2026-11-20 and 2026-12-28): non-US volatility = VOL_SCALE x VOL x the market's real ratio to
# the US; RET_CORR = the common share of the weekly shocks.
RET_CORR = 0.65
VOL_SCALE = 0.75
MIN_WEEKS = 260  # an indicator known for less before 2000 is not drawn


def real_inputs(con: duckdb.DuckDBPyConnection, common: scs.Common) -> pw.Real:
    """Return each market indicator's weekly persistence (lag-1 autocorrelation of its expanding
    percentile, 1950-1999, data known on 1999-12-31) with its first tested week, rounded down to
    a whole year of weeks (lengths that are fast to transform), and the real recession labels.
    Indicators known for under `MIN_WEEKS` before 2000 and the negative controls are left out."""
    grid = pd.DatetimeIndex(weekly_grid(date(1928, 1, 1), TRAINING_END))
    spans = []
    for name, spec in sorted(load_indicators().items()):
        if spec.tier == "N":
            continue
        try:
            h = history_as_of(con, spec, TRAINING_END)
        except DataError:
            continue
        ready = h.index[0] + pd.DateOffset(months=spec.min_history_months)
        w = expanding_percentile(h).reindex(grid, method="ffill")
        w = w[(w.index >= max(ready, pw.DATES[0]))].dropna()
        if len(w) < MIN_WEEKS:
            continue
        first = int(pw.DATES.searchsorted(w.index[0]))
        spans.append((name, float(w.autocorr(1)), first - first % 52))
    y = common.labels
    if len(y) < pw.WEEKS or y.index[-1] != pw.DATES[-1]:
        raise DataError(f"the labels must run to {pw.DATES[-1].date()} for {pw.WEEKS} weeks")
    # By position: in a holiday week the real grid's day is a Thursday, which `DATES` lacks.
    recession, detection = (
        y[c].to_numpy(dtype="float64")[-pw.WEEKS :] for c in ("recession_risk", scs.DETECTION)
    )
    return pw.Real(tuple(spans), recession, detection)


@dataclass(frozen=True)
class RealPool:
    """The real pool's labels before 2000: months x samples, NaN outside each one's span."""

    labels: pd.DataFrame
    vol_ratio: Mapping[str, float]  # each market's volatility over the US's
    threshold: Mapping[str, float]

    @property
    def spells(self) -> int:
        return sum(ps._spells(self.labels[c].dropna().to_numpy()) for c in self.labels)

    @property
    def label_corr(self) -> float:
        return ps.label_corr(self.labels.to_numpy(), self.labels.notna().to_numpy())

    def samples(self) -> tuple[ps.MarketSpec, ...]:
        """Return the made-up pool's samples: real spans and thresholds, scaled volatilities."""
        out = []
        for code in map(str, self.labels.columns):
            at = np.flatnonzero(self.labels[code].notna())
            us = code == "US"
            vol = sim.VOL if us else VOL_SCALE * sim.VOL * self.vol_ratio[code]
            out.append(ps.MarketSpec(code, vol, self.threshold[code], int(at[0]), int(at[-1]) + 1,
                                     not us))  # fmt: skip
        return tuple(out)


def real_pool(con: duckdb.DuckDBPyConnection, common: scs.Common, cfg: MarketsConfig) -> RealPool:
    """Return the pooled test's real labels, 1950-1999, on the frozen thresholds T_m."""
    frozen = yaml.safe_load(scs.MARKET_LABELS.read_text(encoding="utf-8"))
    thresholds = scs._market_thresholds()
    us = common.us_crs_monthly.copy()
    us.index = pd.DatetimeIndex(us.index).to_period("M").to_timestamp()
    labels = {"US": us}
    for code in cfg.discovery:
        levels = asof(con, f"fred:{cfg.markets[code].share.id}", scs.LABEL_AS_OF)["value"]
        levels.index = pd.DatetimeIndex(levels.index)
        labels[code] = market_label(levels, thresholds[code])
    months = pd.date_range("1950-01-01", periods=ps.MONTHS, freq="MS")
    frame = pd.DataFrame({k: v.reindex(months) for k, v in labels.items()})
    ratio = {k: float(v["vol"]) / float(frozen["vol_us"]) for k, v in frozen["discovery"].items()}
    return RealPool(frame, ratio, {"US": CORRECTION.spx, **thresholds})


SOURCE_OF: dict[str, pw.Source] = {
    "correction_risk": "correction", "bear_risk": "bear", "recession_risk": "recession",
    "bottoming": "correction", "rebound": "correction",
}  # fmt: skip


def real_tests(
    market: pd.DataFrame, sectors: Sequence[pd.DataFrame], specs: Mapping[str, IndicatorSpec],
    pooled: frozenset[str],
) -> list[pw.RealTest]:  # fmt: skip
    """Return every test that ran, from the scorecard tables (`market`, and one per sector
    batch). `specs`: the market indicators; `pooled`: those tested on the international pool."""
    out = []

    def ran(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[(frame["control"] == "") & (frame["status"] == "tested")]

    for r in ran(market).itertuples():
        name, score, timing = str(r.indicator), str(r.score), specs[str(r.indicator)].timing
        source = SOURCE_OF[score]
        if timing == "coincident":
            source = "detection"
        elif name in pooled and score == "correction_risk":
            source = "pool"
        out.append(pw.RealTest("market", str(r.tier), score, timing, source))
    for k, frame in enumerate(sectors, start=1):
        for r in ran(frame).itertuples():
            source = "pool" if str(r.indicator).startswith("sg__") else "correction"
            out.append(pw.RealTest(f"sector {k}", str(r.tier), str(r.score), "leading", source))
    return out


# --- Verdict ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class SizeTest:
    """Rejections of useless indicators at one level, and the chance of as many or more if the
    test rejected at exactly that level."""

    kind: str
    source: str
    level: float
    n: int
    rejected: int

    @property
    def p(self) -> float:
        return float(
            stats.binomtest(self.rejected, self.n, self.level, alternative="greater").pvalue
        )


def size_tests(runs: pd.DataFrame, pool: pd.DataFrame) -> list[SizeTest]:
    """Return the 20 size tests: two null types, four labels and the pool, two levels."""
    out = []
    for kind in ("ar1", "regime"):
        for source in (*pw.US_SOURCES, "pool"):
            frame = pool if source == "pool" else runs
            p = frame[frame.kind == kind][source].dropna().to_numpy()
            out += [
                SizeTest(kind, source, level, len(p), int(np.sum(p <= level)))
                for level in (0.05, hurdle_p("A"))
            ]
    return out


@dataclass(frozen=True)
class Line:
    """One share of useful indicators under one family rule, on one set of tests."""

    share: float
    rule: str
    tests: str
    false_share: float
    se: float
    false_finds: float
    any_false: float
    power: float
    grade_c: float


@dataclass(frozen=True)
class Verdict:
    false_ok: bool
    size_ok: bool
    grade_c_ok: bool


def verdict(lines: Sequence[Line], sizes: Sequence[SizeTest]) -> Verdict:
    """Return whether the three targets of the design were met (spec/decisions.md 2026-12-28)."""
    judged = [x for x in lines if x.rule == pw.JUDGED]
    return Verdict(
        all(x.false_share <= TARGET for x in judged if x.share > 0),
        all(t.p >= SIZE_LEVEL / len(sizes) for t in sizes),
        all(x.grade_c <= GRADE_C_TARGET for x in judged),
    )


def noise_line(runs: pd.DataFrame) -> float:
    """Return the 95th percentile of the useless indicators' raw Accuracy Score."""
    return float(np.nanpercentile(runs[runs.kind != "signal"].raw, 95))


def basket_lines(
    tests: Sequence[pw.RealTest], runs: pd.DataFrame, pool: pd.DataFrame, reps: int, seed: int,
    resamples: int = 100,
) -> list[Line]:  # fmt: skip
    """Return the baskets' results for every share, family rule and set of tests. Standard
    errors: the same with the runs drawn again with replacement, on a fourth of the baskets."""
    sets = {
        "market": np.array([t.area == "market" for t in tests]),
        "market and sectors": np.ones(len(tests), dtype=bool),
    }
    rules = list(pw.FAMILY_RULES)
    noise = noise_line(runs)
    draws = pw.draws_of(runs, pool)
    boot_rng = np.random.default_rng([seed, 1])
    boots = [
        pw.draws_of(pw.resample(runs, boot_rng), pw.resample(pool, boot_rng))
        for _ in range(resamples)
    ]
    out = []
    for i, share in enumerate(SHARES):
        rng = np.random.default_rng([seed, 2, i])
        got = pw.draw_baskets(tests, draws, share, reps, rng, rules)
        again = [pw.draw_baskets(tests, b, share, reps // 4, rng, rules) for b in boots]
        for rule, (name, mask) in itertools.product(rules, sets.items()):
            b = got[rule]
            se = float(np.std([a[rule].false_share(mask) for a in again], ddof=1))
            out.append(Line(share, rule, name, b.false_share(mask), se, b.false_finds(mask),
                            b.any_false(mask), b.power(mask), b.null_grade_c(noise)))  # fmt: skip
    return out


# --- Report -----------------------------------------------------------------------------------


def _pct(v: float) -> str:
    return "-" if np.isnan(v) else f"{100 * v:.1f}%"


def _met(ok: bool) -> str:
    return "**met**" if ok else "**NOT met**"


LEVELS = (("5%", 0.05), ("tier A", hurdle_p("A")), ("tier B", hurdle_p("B")),
          ("tier C", hurdle_p("C")))  # fmt: skip
BINS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 1.0)


def _power_rows(frame: pd.DataFrame, column: str) -> list[str]:
    rows = []
    useful = frame[(frame.kind == "signal") & frame[column].notna()]
    for lo, hi in itertools.pairwise(BINS):
        p = useful[(useful.true_auc >= lo) & (useful.true_auc < hi)][column]
        if len(p):
            cells = " | ".join(_pct(float((p <= level).mean())) for _, level in LEVELS)
            rows.append(f"| {lo:.2f}-{hi:.2f} | {column} | {len(p)} | {cells} |")
    return rows


def build_report(
    real: pw.Real, pool_: RealPool, tests: Sequence[pw.RealTest], runs: pd.DataFrame,
    pool: pd.DataFrame, planned: tuple[int, int], lines: Sequence[Line], s: pw.Settings,
    reps: int, seed: int, generated_at: datetime, common: scs.Common,
    code: str,
) -> str:  # fmt: skip
    """Return `reports/m7_v3.md` as Markdown. `code`: the commit the runs were made at."""
    sizes = size_tests(runs, pool)
    v = verdict(lines, sizes)
    nulls = runs[runs.kind != "signal"]
    versions = library_versions(("numpy", "pandas", "scipy", "arch"))
    phi = np.array([x[1] for x in real.spans])
    first = np.array([x[2] for x in real.spans])
    families = Counter((t.area, t.tier, t.score, t.timing) for t in tests)
    market = sum(t.area == "market" for t in tests)

    def events(label: str) -> tuple[int, float]:
        y = common.labels[label].to_numpy(dtype="float64")
        known = np.ones(len(y), dtype=bool)
        return ps.event_count(y, known), float(np.nanmean(y))

    (n_c, base_c), (n_b, _) = events("correction_risk"), events("bear_risk")
    whole = nulls[nulls.first_week == 0]
    out = [
        "# Power study (M7) on the repaired test, v3 (spec/10 §10c.5)",
        "",
        "Generated by `uv run sd m7`. Do not edit by hand. Design: `spec/decisions.md` "
        "2026-12-28. The first study, `reports/m7_v1.md`, froze the hurdles; the second, "
        "`reports/m7_v2.md`, missed its false-find target with a family per tier and score.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{code}`; seed {seed}",
        "- Libraries: " + ", ".join(f"{k} {x}" for k, x in versions.items()),
        f"- Runs: {len(runs)} of {planned[0]} on one market, {len(pool)} of {planned[1]} on the "
        "pool (the others had no label with 3 events)",
        f"- Surrogates per run: {s.first}, or {s.full} when a p was at or below {s.extend_at}",
        "",
        "## Verdict",
        "",
        f"- False finds at most {_pct(TARGET)} of all finds, at 5, 10 and 20% useful: "
        f"{_met(v.false_ok)}",
        f"- Test size not above nominal (20 tests at {_pct(SIZE_LEVEL)} together): "
        f"{_met(v.size_ok)}",
        f"- A useless indicator reaches grade C at most {_pct(GRADE_C_TARGET)} of the time: "
        f"{_met(v.grade_c_ok)}",
        "",
        "The study changes no hurdle and no family. If a target is missed, the owner decides.",
        "",
        "## False finds over the whole basket",
        "",
        f"{market} market tests and {len(tests) - market} sector tests; {reps} baskets per row. "
        "*False finds* = the share of finds that are useless indicators, averaged over baskets. "
        "*Useful found* = the share of useful indicators that pass. Judged: the first rule, "
        f"{pw.JUDGED}. The others are shown for comparison (repair 4's rule makes "
        f"{len(families)} families of {min(families.values())} to {max(families.values())}).",
        "",
        "| Family rule | Tests | Useful | False finds (s.e.) | False finds per run "
        "| Any false find | Useful found |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in lines:
        out.append(
            f"| {x.rule} | {x.tests} | {_pct(x.share)} | {_pct(x.false_share)} ({_pct(x.se)}) | "
            f"{x.false_finds:.2f} | {_pct(x.any_false)} | {_pct(x.power)} |"
        )
    out += [
        "",
        "With 0% useful every find is false, so the first figure is the chance of any find.",
        "",
        "## Test size (useless indicators)",
        "",
        "p = the chance of as many rejections or more if the test were exact.",
        "",
        "| Null | Label | n | Level | Rejected | p |",
        "|---|---|---|---|---|---|",
    ]
    for t in sizes:
        out.append(f"| {t.kind} | {t.source} | {t.n} | {_pct(t.level)} | "
                   f"{t.rejected} ({100 * t.rejected / t.n:.2f}%) | {t.p:.3f} |")  # fmt: skip
    out += [
        "",
        "## Power (useful indicators)",
        "",
        "Strength is each run's true AUC for Correction Risk (pooled: over the pool) on a long "
        "sample of its own.",
        "",
        "| True AUC | Label | n | " + " | ".join(f"p <= {n}" for n, _ in LEVELS) + " |",
        "|---|---|---|" + "---|" * len(LEVELS),
        *_power_rows(runs, "correction"), *_power_rows(runs, "bear"), *_power_rows(pool, "pool"),
        "",
        "## Accuracy Score before gates",
        "",
        f"Noise line (95th percentile of useless indicators): {noise_line(runs):.1f}. Useless "
        f"indicators at 25 or more: {_pct(float((nulls.raw.dropna() >= 25).mean()))}; after the "
        f"hurdle and the noise line: at most {_pct(max(x.grade_c for x in lines))}.",
        "",
        "Training AUC interval (95%, the wider bootstrap) holds the true AUC: useless "
        + _pct(_held(nulls)) + ", useful " + _pct(_held(runs[runs.kind == "signal"])) + ".",
        "",
        "## How close the made-up worlds are to the real one",
        "",
        "| | Real | Made up (median) |",
        "|---|---|---|",
        f"| Correction Risk spells, 1950-1999 | {n_c} | {whole.events.median():.0f} |",
        f"| Correction Risk base rate | {_pct(base_c)} | {_pct(float(whole.base_rate.median()))} |",
        f"| Bear Risk spells | {n_b} | {whole.events_bear.median():.0f} |",
        f"| Spells in the pool | {pool_.spells} | {pool.events.median():.0f} |",
        f"| Label correlation in the pool | {pool_.label_corr:.2f} | "
        f"{pool.label_corr.median():.2f} |",
        "",
        f"Persistence and first week come from {len(real.spans)} real indicators: weekly "
        f"persistence {phi.min():.3f} to {phi.max():.3f} (median {np.median(phi):.3f}); "
        f"{int((first == 0).sum())} are known from 1950, half from "
        f"{pw.DATES[int(np.median(first))].year} or later.",
        "",
        "## Limits",
        "",
        "- Bottoming and Rebound are not simulated: their tests draw a Correction Risk p. Generic "
        "sector indicators draw a p of the international pool, not of the 13 sectors.",
        "- Price-based tests must also beat simulated markets; here they face the surrogate "
        "test alone, so their false finds are overstated.",
        "- Tests in a basket are drawn independently. Real ones share labels and prices, which "
        "bunches false finds in fewer runs.",
        "- Tier C tests use 10,000 surrogates here and 50,000 in the real run.",
        "- The pool's indicators are known in every month of each market's span, which flatters "
        "pooled power.",
        "- Real monthly and quarterly indicators are steps on the weekly grid; the made-up ones "
        "are smooth, so the test's size on steps is unchecked.",
        "- The Accuracy Score here uses fewer bootstrap draws, one noise line for all useless "
        "indicators, and no leave-one-out gate, so its target is on the strict side.",
        "- The made-up US market has the real base rate but more, shorter spells (table above), so "
        "power is somewhat flattered there.",
        "- Useful indicators have the strengths assumed here. The weaker they really are, the "
        "larger the share of false finds.",
        "- Synthetic markets test the machinery only, never a real indicator (§10c.5).",
    ]  # fmt: skip
    return "\n".join(out) + "\n"


def _held(runs: pd.DataFrame) -> float:
    r = runs[runs.ci_lo.notna()]
    return float(((r.ci_lo <= r.true_auc) & (r.true_auc <= r.ci_hi)).mean())


REPORT = Path("reports/m7_v3.md")
RUNS = Path("reports/m7_v3_runs.csv")
POOL_RUNS = Path("reports/m7_v3_pool_runs.csv")
