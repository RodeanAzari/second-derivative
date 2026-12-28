"""The power study (M7) of the repaired test (spec/10 §10c.5; design in spec/decisions.md,
2026-12-28): how often useless indicators pass, how often useful ones do, and what share of the
finds is false over a basket of the real size with its real families.

Each run is one made-up indicator (`simulation_study`: AR(1) or regime nulls, or a signal that
drives its market) measured by the production functions of `validation.scorecard`: the surrogate
test on 1950-1999 for four labels, the skill parts on the last 30 years, stability over decades.
The pooled runs do the same for the pooled discovery test (`pooled_study`). `draw_baskets` then
gives every real test a p from the study nearest to it and applies Benjamini-Hochberg within the
families and the tier hurdles. Synthetic markets test the testing machinery only (§10c.5).
"""

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from second_derivative.errors import DataError
from second_derivative.indicators.normalize import expanding_percentile
from second_derivative.validation import pooled_study as ps
from second_derivative.validation import scorecard as sc
from second_derivative.validation import simulation_study as sim
from second_derivative.validation.metrics import auc
from second_derivative.validation.score import FDR_Q, hurdle_p
from second_derivative.validation.surrogates import iaaft, tail_p

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Source = Literal["correction", "bear", "recession", "detection", "pool"]
US_SOURCES: tuple[Source, ...] = ("correction", "bear", "recession", "detection")

WEEKS = 2600  # 1950-1999; the real grid's 2,609 is a prime number, twice as slow to transform
HISTORY = 260  # weeks of history before an indicator's first tested week (60 months, §6)
DATES = pd.date_range(end="1999-12-31", periods=WEEKS, freq="W-FRI")
TRAIN = np.asarray(DATES.year >= 1970)
BEAR_DROP = float(np.log(0.80))
ITERATIONS = 50  # of IAAFT, as in `scorecard.Settings`


@dataclass(frozen=True)
class Settings:
    """Sizes of the study. A run draws `first` surrogates and goes on to `full` (the frozen count
    of tiers A, B and M) when a p is at or below `extend_at`: at a hurdle of 0.0062 a run whose p
    is below it is then practically never missed, and p at the hurdle is counted, not fitted."""

    first: int = 500
    full: int = 10_000
    extend_at: float = 0.03
    boot_reps: int = 200
    true_weeks: int = 20_000


@dataclass(frozen=True)
class Real:
    """What the study takes from the real indicators and dates."""

    spans: tuple[tuple[str, float, int], ...]  # (indicator, weekly persistence, first week)
    recession: Floats  # the Recession Risk label on the real grid's last `WEEKS` weeks
    detection: Floats  # the detection label on the same weeks


@dataclass(frozen=True)
class Job:
    """One run: the kind of indicator, its persistence, first week, strength and seed."""

    kind: sim.Kind
    phi: float
    first_week: int
    strength: float
    seed: int


def plan(
    spans: Sequence[tuple[str, float, int]], ar1: int, regime: int, strengths: Sequence[float],
    per_strength: int, seed: int,
) -> list[Job]:  # fmt: skip
    """Return the runs; each takes persistence and first week together from one real indicator,
    and its own seed, so results do not depend on the number of workers."""
    root = np.random.SeedSequence(seed)
    pick = np.random.default_rng(root.spawn(1)[0])
    kinds: list[tuple[sim.Kind, float]] = []
    kinds += [("ar1", 0.0)] * ar1
    kinds += [("regime", 0.0)] * regime
    for s in strengths:
        kinds += [("signal", s)] * per_strength
    seeds = root.generate_state(len(kinds), dtype=np.uint32)
    chosen = pick.integers(len(spans), size=len(kinds))
    return [
        Job(kind, spans[c][1], spans[c][2], s, int(sd))
        for (kind, s), c, sd in zip(kinds, chosen, seeds, strict=True)
    ]


def precise_p(
    draw: Callable[[int], Floats],
    statistics: Sequence[Callable[[Floats], float]],
    observed: Sequence[float],
    s: Settings,
    batch: int,
) -> list[float]:
    """Return each statistic's surrogate p (`tail_p`, as in production) from one set of
    surrogates: `s.first` of them, or `s.full` if any p of the first ones is at or below
    `s.extend_at`. `draw(k)` gives k new surrogates."""
    null: list[list[float]] = [[] for _ in statistics]

    def extend(to: int) -> None:
        while len(null[0]) < to:
            for sur in draw(min(batch, to - len(null[0]))):
                for values, f in zip(null, statistics, strict=True):
                    values.append(f(sur))

    extend(s.first)
    counted = [
        (1 + sum(v >= o for v in values)) / (1 + s.first)
        for values, o in zip(null, observed, strict=True)
    ]
    if min(counted) <= s.extend_at:
        extend(s.full)
    return [tail_p(o, np.array(v)) for o, v in zip(observed, null, strict=True)]


# --- One market --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """What the pipeline measured of one indicator. p: NaN where a label has under 3 events.
    `raw`: the Accuracy Score before gates on Correction Risk; `ci`: its training AUC interval."""

    kind: str
    phi: float
    first_week: int
    strength: float
    seed: int
    true_auc: float
    events: int  # Correction Risk events tested
    events_bear: int
    base_rate: float
    correction: float
    bear: float
    recession: float
    detection: float
    raw: float
    ci_lo: float
    ci_hi: float


def simulate(job: Job, real: Real, s: Settings) -> Run:
    """Return one run: build a world, test its indicator as a real one is tested."""
    rng = np.random.default_rng(job.seed)
    n = sim.BURN_IN + WEEKS
    make = sim.regime_null if job.kind == "regime" else sim.ar1
    raw = make(n + sim.H, job.phi, rng)
    useful = job.kind == "signal"
    logp = sim.market(raw if useful else np.zeros(n + sim.H), job.strength, rng)
    begin = sim.BURN_IN + job.first_week
    x = np.full(WEEKS, np.nan)
    history = pd.Series(raw[begin - HISTORY : n])
    x[job.first_week :] = expanding_percentile(history).to_numpy()[HISTORY:]
    tested = slice(sim.BURN_IN, n)
    labels: dict[str, Floats] = {
        "correction": sim.drop_labels(logp, n)[tested],
        "bear": sim.drop_labels(logp, n, BEAR_DROP)[tested],
        "recession": real.recession,
        "detection": real.detection,
    }
    known = ~np.isnan(x)
    p = dict.fromkeys(labels, float("nan"))
    names, observed, statistics = [], [], []
    xs = x[job.first_week :]
    for name, y in labels.items():
        has = known & ~np.isnan(y)
        if min(ps.event_count(y, has), ps.event_count(y, has & TRAIN)) < sc.MIN_EVENTS:
            continue
        run_x, ys = sc._run(x, y, known)
        if len(run_x) != len(xs):
            raise DataError("the surrogates of every label must cover the same weeks")
        ok = ~np.isnan(ys)
        yy = ys[ok]
        names.append(name)
        observed.append(auc(yy, xs[ok]))
        statistics.append(lambda sur, yy=yy, ok=ok: auc(yy, sur[ok]))
    if not names:
        raise DataError("no label has enough events")
    found = precise_p(
        lambda k: iaaft(xs, k, rng, max_iter=ITERATIONS), statistics, observed, s, 200
    )
    p.update(zip(names, found, strict=True))
    raw_score, lo, hi = float("nan"), float("nan"), float("nan")
    y = labels["correction"]
    if "correction" in names:
        flag = np.where(known, (x >= sim.FLAG_PCT).astype("float64"), np.nan)
        calm = sim.near_high(logp, n)[tested]
        u = sc.UsSample(DATES, x, y, calm, flag, 12)
        r = known & TRAIN
        sk = sc.skill(x[r], y[r], calm[r], flag[r], DATES[r], 12, s.boot_reps, rng)
        aucs = list(sc.decade_aucs(u, np.ones(WEEKS, dtype=bool)).values())
        raw_score = sc.raw_score(sk, sc._stability(aucs), 0.0)
        lo, hi = sk.auc_ci
    return Run(
        job.kind, job.phi, job.first_week, job.strength, job.seed,
        sim.true_auc(job.strength, job.phi, s.true_weeks, rng) if useful else 0.5,
        ps.event_count(y, known), ps.event_count(labels["bear"], known), float(y[known].mean()),
        p["correction"], p["bear"], p["recession"], p["detection"], raw_score, lo, hi,
    )  # fmt: skip


# --- The pool ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolRun:
    """One indicator tested on one synthetic pool of markets."""

    kind: str
    phi: float
    strength: float
    seed: int
    ind_corr: float
    true_auc: float
    events: int
    label_corr: float
    pool: float  # p


def simulate_pool(job: Job, world: ps.PooledSettings, s: Settings) -> PoolRun:
    """Return one pooled run: the pooled AUC against multivariate surrogates, each market's
    indicator known only in its own months and filled as in production."""
    rng = np.random.default_rng(job.seed)
    rho = float(rng.choice(ps.IND_CORRS))
    w = ps.build_world(job.kind, job.phi, job.strength, rho, world, ps.MONTHS, rng)
    filled = np.column_stack(
        [
            sc._mirror_fill(np.where(w.masks[:, j], w.feature[:, j], np.nan))
            for j in range(w.feature.shape[1])
        ]
    )
    observed = ps.pooled_auc(w.feature, w.labels, w.masks)
    p = precise_p(
        lambda k: iaaft(filled, k, rng, max_iter=ITERATIONS),
        [lambda sur: ps.pooled_auc(sur, w.labels, w.masks)], [observed], s, 100,
    )[0]  # fmt: skip
    useful = job.kind == "signal"
    return PoolRun(
        job.kind, job.phi, job.strength, job.seed, rho,
        ps.true_pooled_auc(job.phi, job.strength, rho, world, rng) if useful else 0.5,
        sum(ps._spells(w.labels[w.masks[:, j], j]) for j in range(w.labels.shape[1])),
        ps.label_corr(w.labels, w.masks), p,
    )  # fmt: skip


def _do(args: tuple[Job, Real | ps.PooledSettings, Settings]) -> dict[str, object] | None:
    job, where, s = args
    try:
        if isinstance(where, Real):
            return asdict(simulate(job, where, s))
        return asdict(simulate_pool(job, where, s))
    except DataError:
        return None


def run_jobs(
    jobs: Sequence[Job], where: Real | ps.PooledSettings, s: Settings, workers: int
) -> pd.DataFrame:
    """Return one row per completed run (a run with no testable label is dropped; the report
    counts them)."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_do, [(j, where, s) for j in jobs]))
    return pd.DataFrame([r for r in rows if r is not None])


# --- Baskets ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RealTest:
    """One test of the real run: where it belongs and which study its p is drawn from."""

    area: str  # "market", or a sector batch
    tier: str
    score: str
    timing: str
    source: Source


FAMILY_RULES: dict[str, Callable[[RealTest], tuple[str, ...]]] = {
    "tier and score (in force)": lambda t: (t.area, t.tier, t.score, t.timing),
    "tier (before repair 4)": lambda t: (t.area, t.tier),
    "tier, market and sectors together": lambda t: (t.tier,),
}
IN_FORCE = next(iter(FAMILY_RULES))


def bh_rows(p: Floats) -> Floats:
    """Return Benjamini-Hochberg q-values within each row of p (as
    `validation.tests.benjamini_hochberg`, one row at a time)."""
    m = p.shape[1]
    order = np.argsort(p, axis=1)
    ranked = np.take_along_axis(p, order, axis=1) * m / np.arange(1, m + 1)
    q = np.minimum(np.minimum.accumulate(ranked[:, ::-1], axis=1)[:, ::-1], 1.0)
    out = np.empty_like(p)
    np.put_along_axis(out, order, q, axis=1)
    return out


@dataclass(frozen=True)
class Baskets:
    """`passed` and `useful`: (baskets, tests). `raw`: the Accuracy Score behind each p drawn
    from the Correction Risk runs, else NaN."""

    passed: Bools
    useful: Bools
    raw: Floats

    def false_share(self, tests: Bools) -> float:
        """Return false finds / finds averaged over baskets (0 without a find)."""
        false = (self.passed & ~self.useful)[:, tests].sum(axis=1)
        return float(np.mean(false / np.maximum(self.passed[:, tests].sum(axis=1), 1)))

    def false_finds(self, tests: Bools) -> float:
        """Return the average number of false finds per basket."""
        return float((self.passed & ~self.useful)[:, tests].sum(axis=1).mean())

    def any_false(self, tests: Bools) -> float:
        """Return the share of baskets with at least one false find."""
        return float((self.passed & ~self.useful)[:, tests].any(axis=1).mean())

    def power(self, tests: Bools) -> float:
        """Return the share of useful indicators found."""
        useful = self.useful[:, tests]
        return float(self.passed[:, tests][useful].mean()) if useful.any() else float("nan")

    def null_grade_c(self, noise_line: float) -> float:
        """Return the share of useless indicators with a score that reach grade C."""
        null = ~self.useful & ~np.isnan(self.raw)
        return float((self.passed & (self.raw >= max(25.0, noise_line)))[null].mean())


Draws = Mapping[tuple[str, bool], tuple[Floats, Floats]]


def draws_of(
    runs: pd.DataFrame, pool: pd.DataFrame
) -> dict[tuple[str, bool], tuple[Floats, Floats]]:
    """Return (p, raw score) of the runs behind each (source, useful). A useful indicator on a
    recession label takes its Correction Risk p: the signals drive the market, not recessions."""
    out: dict[tuple[str, bool], tuple[Floats, Floats]] = {}
    for useful in (False, True):
        part = runs[(runs.kind == "signal") == useful]
        for source in US_SOURCES:
            column = "correction" if useful and source in ("recession", "detection") else source
            known = part[part[column].notna()]
            raw = known["raw"] if column == "correction" else known["raw"] * np.nan
            out[source, useful] = known[column].to_numpy(), raw.to_numpy(dtype="float64")
        own = pool[(pool.kind == "signal") == useful]["pool"].to_numpy()
        out["pool", useful] = own, np.full(len(own), np.nan)
    return out


def draw_baskets(
    tests: Sequence[RealTest], draws: Draws, share: float, reps: int, rng: np.random.Generator,
    rules: Sequence[str] = (IN_FORCE,),
) -> dict[str, Baskets]:  # fmt: skip
    """Return, per family rule, which tests pass (q < 0.10 in their family and p at or below the
    tier's hurdle) in `reps` baskets with `share` of the tests, drawn at random, useful."""
    n = len(tests)
    k = round(share * n)
    useful = np.argsort(rng.random((reps, n)), axis=1) < k
    p, raw = np.empty((reps, n)), np.empty((reps, n))
    for j, t in enumerate(tests):
        for kind in (False, True):
            rows = np.flatnonzero(useful[:, j] == kind)
            if len(rows) == 0:
                continue
            values, scores = draws[t.source, kind]
            at = rng.integers(len(values), size=len(rows))
            p[rows, j], raw[rows, j] = values[at], scores[at]
    under = p <= np.array([hurdle_p(t.tier) for t in tests])  # type: ignore[arg-type]  # tier letters
    out = {}
    for rule in rules:
        keys = [FAMILY_RULES[rule](t) for t in tests]
        q = np.empty_like(p)
        for key in set(keys):
            cols = np.array([i for i, other in enumerate(keys) if other == key])
            q[:, cols] = bh_rows(p[:, cols])
        out[rule] = Baskets(under & (q < FDR_Q), useful, raw)
    return out


def resample(runs: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Return the runs drawn with replacement within nulls and useful ones apart."""
    parts = [
        part.iloc[rng.integers(len(part), size=len(part))]
        for part in (runs[runs.kind != "signal"], runs[runs.kind == "signal"])
    ]
    return pd.concat(parts, ignore_index=True)
