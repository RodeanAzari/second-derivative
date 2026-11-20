"""The pipeline simulation study, M7 (spec/10 §10c.5, §10c.6; phase 1 step 8).

Synthetic weekly markets (GARCH(1,1) with Student-t shocks) and synthetic indicators with the
persistence of the real ones are run through the same machinery used on real indicators: the
IAAFT surrogate test (M3), the circular-shift screen (M2), CPCV out-of-fold probabilities, the
block and episode bootstraps (M1) and the Accuracy Score. Each run is one indicator in one
synthetic world: discovery = the first `n_disc` weeks (like US 1970-1989), replication = the
next `n_rep` (like US 1990-1999). Baskets of the real size are then composed from the runs to
measure the realised false discovery rate after Benjamini-Hochberg and the tier hurdles.

Indicators: "ar1" nulls (Gaussian, unrelated to the market), "regime" nulls (a hidden two-state
Markov chain shifts the level: non-linear, which IAAFT does not reproduce exactly) and "signal"
indicators that raise next week's volatility and lower its drift when high, so they predict
drawdowns with a known strength. The feature tested is the expanding percentile, as for real
indicators (§6). Synthetic markets test only the testing machinery (§10c.5).
"""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from second_derivative.analog.events import swing_declines
from second_derivative.errors import DataError
from second_derivative.indicators.normalize import expanding_percentile
from second_derivative.validation import bootstrap as bs
from second_derivative.validation.cv import cpcv
from second_derivative.validation.mapping import out_of_fold
from second_derivative.validation.metrics import auc, warning_quality
from second_derivative.validation.montecarlo import rotation_test
from second_derivative.validation.score import Parts, passes_hurdle
from second_derivative.validation.surrogates import iaaft, tail_p
from second_derivative.validation.tests import benjamini_hochberg

Floats = NDArray[np.float64]
Kind = Literal["ar1", "regime", "signal"]

H = 52  # 12-month label horizon in weeks
DROP = np.log(0.90)  # Correction Risk: a 10% drop from the as-of close
NEAR_HIGH = np.log(0.95)  # early-warning weeks: within 5% of the 52-week high (§10c.2)
FLAG_PCT = 80.0  # default warning threshold: expanding percentile >= 80 (§10c.2)
BURN_IN = 520  # ten years of history before the discovery sample, for the percentile
DRIFT = 0.0014  # weekly log drift, about 7.5% a year
# Long-run annual volatility. Calibrated to the real labels, not to realised volatility: at 0.18
# a 30-year sample has a median of 23 10% swings and a 31% Correction Risk base rate, against 23
# and 33% for the S&P 500 in 1970-1999 (at 0.16: 19 and 25%). Fat tails and drift make the
# label rarer than a 16% Gaussian volatility suggests.
VOL = 0.18


@dataclass(frozen=True)
class Settings:
    """One study's settings (recorded in the report)."""

    n_disc: int = 1044  # US 1970-1989 in weeks
    n_rep: int = 522  # US 1990-1999
    surrogates: int = 999
    boot_reps: int = 200
    rotation_min_shift: int = 104
    true_auc_weeks: int = 20_000


@dataclass(frozen=True)
class Run:
    """One indicator in one synthetic world: what the pipeline measured."""

    kind: str
    phi: float
    strength: float
    seed: int
    true_auc: float  # signal: AUC on an independent long sample; nulls: 0.5
    n_events_disc: int
    n_events_rep: int
    base_rate_disc: float
    auc_disc: float
    p_m3: float
    p_m2: float
    auc_rep: float
    p_m3_rep: float
    auc10: float
    bss10: float
    j10: float
    stability: float
    auc_lo_block: float
    auc_hi_block: float
    auc_lo_ep: float
    auc_hi_ep: float
    raw_score: float


# --- Synthetic world ------------------------------------------------------------------------


def ar1(n: int, phi: float, rng: np.random.Generator) -> Floats:
    """Return a stationary Gaussian AR(1) series with unit variance."""
    e = rng.normal(size=n) * np.sqrt(1.0 - phi**2)
    x = np.empty(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def regime_null(n: int, phi: float, rng: np.random.Generator) -> Floats:
    """Return a regime-switching series: a hidden two-state chain sets the level (0 or 2),
    plus AR(1) noise. The chain stays put with chance (1 + phi) / 2 each week, so its own
    lag-1 autocorrelation (2 stay - 1) is phi, like the noise's: the sum has persistence phi.
    The level jumps make it non-Gaussian and non-linear."""
    stay = rng.random(n) < (1.0 + phi) / 2.0
    state = np.empty(n, dtype=bool)
    state[0] = rng.random() < 0.5
    for t in range(1, n):
        state[t] = state[t - 1] if stay[t] else not state[t - 1]
    return 2.0 * state + ar1(n, phi, rng)


def market(x: Floats, strength: float, rng: np.random.Generator) -> Floats:
    """Return weekly log closes (len(x) + 1) from a GARCH(1,1) with Student-t(5) shocks; the
    indicator value known at the end of week t - 1 scales week t's volatility by
    exp(0.35 s x) and lowers its drift by 0.0025 s x (s = strength; 0 = unrelated).
    The GARCH variance updates on the base shock, before the indicator scales it: feeding the
    scaled shock back makes the recursion explosive when the indicator stays high."""
    n = len(x)
    var = VOL**2 / 52
    a, b = 0.10, 0.85
    omega = var * (1 - a - b)
    z = rng.standard_t(5, n) / np.sqrt(5 / 3)
    h = var
    e = np.empty(n)
    lagged = np.r_[0.0, x[:-1]]
    for t in range(n):
        if t > 0:
            h = omega + a * e[t - 1] ** 2 + b * h
        e[t] = np.sqrt(h) * z[t]
    r = DRIFT - 0.0025 * strength * lagged + np.exp(0.35 * strength * lagged) * e
    return np.asarray(np.r_[0.0, np.cumsum(r)], dtype="float64")


def drop_labels(logp: Floats, n: int) -> Floats:
    """Return y[t] = 1 if a close in weeks t+1 .. t+52 is 10%+ below the close of week t, for
    t = 0 .. n-1 (logp needs n + 52 closes)."""
    if len(logp) < n + H:
        raise DataError("too few closes for the label horizon")
    ahead = sliding_window_view(logp[1 : n + H], H).min(axis=1)
    return np.asarray(ahead - logp[:n] <= DROP + 1e-12, dtype="float64")


def near_high(logp: Floats, n: int) -> NDArray[np.bool_]:
    """Return True on weeks whose close is within 5% of the highest close of the last 52
    weeks (including this one)."""
    padded = np.r_[np.full(H, -np.inf), logp[:n]]
    high = sliding_window_view(padded, H + 1).max(axis=1)
    return np.asarray(logp[:n] - high >= NEAR_HIGH, dtype=bool)


def count_events(logp: Floats, start: int, end: int) -> int:
    """Return the number of 10% zigzag down legs (the event library's swings) whose peak is in
    weeks start .. end-1."""
    dates = pd.date_range("1960-01-01", periods=len(logp), freq="W")
    closes = pd.Series(np.exp(logp), index=dates)
    lo, hi = dates[start], dates[end - 1]
    return sum(1 for d in swing_declines(closes) if lo <= d.peak <= hi)


# --- One run --------------------------------------------------------------------------------


def _m3_p(x: Floats, y: Floats, reps: int, rng: np.random.Generator) -> tuple[float, float]:
    observed = auc(y, x)
    sur = iaaft(x, reps, rng, max_iter=50)
    null = np.array([auc(y, s) for s in sur])
    return observed, tail_p(observed, null)


def _pessimistic_parts(
    x: Floats,
    y: Floats,
    prob: Floats,
    base: Floats,
    flag: Floats,
    calm: NDArray[np.bool_],
    settings: Settings,
    rng: np.random.Generator,
) -> tuple[float, float, float, tuple[float, float], tuple[float, float]]:
    """Return AUC10, BSS10, J10 (lower of block and episode 10th percentiles) and the block and
    episode 95% AUC intervals."""

    def stat(idx: NDArray[np.int64]) -> NDArray[np.float64]:
        yy = y[idx]
        a = auc(yy, x[idx])
        ref = np.mean((base[idx] - yy) ** 2)
        bss = 1.0 - np.mean((prob[idx] - yy) ** 2) / ref
        c = calm[idx]
        j = warning_quality(yy[c], flag[idx][c]).j
        return np.array([a, bss, j])

    mean_block = bs.block_length(x, H)
    n = len(y)
    draws: dict[str, NDArray[np.float64]] = {}
    eps, calm_spells = bs.segments(y == 1)
    for name in ("block", "episode"):
        vals = np.full((settings.boot_reps, 3), np.nan)
        for b in range(settings.boot_reps):
            idx = (
                bs.stationary_indices(n, mean_block, rng)
                if name == "block"
                else bs.episode_indices(eps, calm_spells, rng)
            )
            try:
                vals[b] = stat(idx)
            except DataError:
                continue
        draws[name] = vals
    p10 = [
        min(bs.pessimistic(draws["block"][:, k]), bs.pessimistic(draws["episode"][:, k]))
        for k in range(3)
    ]
    return (
        p10[0],
        p10[1],
        p10[2],
        bs.interval(draws["block"][:, 0]),
        bs.interval(draws["episode"][:, 0]),
    )


def true_auc(strength: float, phi: float, weeks: int, rng: np.random.Generator) -> float:
    """Return the AUC of a signal indicator on one long independent sample: its true skill."""
    x = ar1(weeks + BURN_IN + H, phi, rng)
    logp = market(x, strength, rng)
    y = drop_labels(logp, weeks + BURN_IN)
    return auc(y[BURN_IN:], x[BURN_IN : BURN_IN + weeks])


def simulate_run(kind: Kind, phi: float, strength: float, seed: int, settings: Settings) -> Run:
    """Return one run: build a world, test its indicator as a real one would be tested."""
    rng = np.random.default_rng(seed)
    n = BURN_IN + settings.n_disc + settings.n_rep
    raw = regime_null(n + H, phi, rng) if kind == "regime" else ar1(n + H, phi, rng)
    # Nulls get a market that ignores them; signals drive theirs.
    signal = kind == "signal"
    logp = market(raw if signal else np.zeros(n + H), strength if signal else 0.0, rng)
    y_all = drop_labels(logp, n)
    feature = expanding_percentile(pd.Series(raw[:n])).to_numpy()
    calm_all = near_high(logp, n)
    d = slice(BURN_IN, BURN_IN + settings.n_disc)
    r = slice(BURN_IN + settings.n_disc, n)
    x, y, calm = feature[d], y_all[d], calm_all[d]
    if len(np.unique(y)) < 2 or len(np.unique(y_all[r])) < 2:
        raise DataError("a sample has one class only")
    auc_disc, p_m3 = _m3_p(x, y, settings.surrogates, rng)
    p_m2 = rotation_test(x, y, settings.rotation_min_shift).p
    auc_rep, p_m3_rep = _m3_p(feature[r], y_all[r], settings.surrogates, rng)
    dates = pd.date_range("1970-01-02", periods=settings.n_disc, freq="W-FRI")
    oof = out_of_fold(x, y, cpcv(dates, 12))
    rows = oof.rows
    flag = (x >= FLAG_PCT).astype("float64")
    auc10, bss10, j10, ci_b, ci_e = _pessimistic_parts(
        x[rows], y[rows], oof.prob, oof.base, flag[rows], calm[rows], settings, rng
    )
    halves = [slice(0, settings.n_disc // 2), slice(settings.n_disc // 2, settings.n_disc)]
    subs = [(x[h], y[h]) for h in halves] + [(feature[r], y_all[r])]
    sub_aucs = [auc(yy, xx) for xx, yy in subs if len(np.unique(yy)) == 2]
    stability = float(np.mean(np.array(sub_aucs) > 0.5))
    parts = Parts(
        d=float(np.clip((auc10 - 0.5) / 0.2, 0, 1)),
        k=float(np.clip(bss10 / 0.1, 0, 1)),
        w=float(np.clip(j10 / 0.4, 0, 1)),
        s=max(0.0, 2 * stability - 1),
        r=float(p_m3_rep < 0.05),
    )
    ta = true_auc(strength, phi, settings.true_auc_weeks, rng) if kind == "signal" else 0.5
    return Run(
        kind=kind, phi=phi, strength=strength, seed=seed, true_auc=ta,
        n_events_disc=count_events(logp, BURN_IN, BURN_IN + settings.n_disc),
        n_events_rep=count_events(logp, BURN_IN + settings.n_disc, n),
        base_rate_disc=float(y.mean()), auc_disc=auc_disc, p_m3=p_m3, p_m2=p_m2,
        auc_rep=auc_rep, p_m3_rep=p_m3_rep, auc10=auc10, bss10=bss10, j10=j10,
        stability=stability, auc_lo_block=ci_b[0], auc_hi_block=ci_b[1],
        auc_lo_ep=ci_e[0], auc_hi_ep=ci_e[1], raw_score=parts.total(),
    )  # fmt: skip


@dataclass(frozen=True)
class Job:
    """One run to do."""

    kind: Kind
    phi: float
    strength: float
    seed: int


def _do(job_and_settings: tuple[Job, Settings]) -> dict[str, object] | None:
    job, settings = job_and_settings
    try:
        return asdict(simulate_run(job.kind, job.phi, job.strength, job.seed, settings))
    except DataError:
        return None


def plan_jobs(
    phis: Sequence[float],
    n_null: int,
    n_regime: int,
    strengths: Sequence[float],
    n_signal: int,
    seed: int,
) -> list[Job]:
    """Return the runs: each draws its persistence from the real indicators' list and its
    own seed from one SeedSequence, so results do not depend on the number of workers."""
    root = np.random.SeedSequence(seed)
    pick = np.random.default_rng(root.spawn(1)[0])
    null: Kind = "ar1"
    regime: Kind = "regime"
    signal: Kind = "signal"
    specs = [(null, 0.0)] * n_null + [(regime, 0.0)] * n_regime
    for s in strengths:
        specs += [(signal, s)] * n_signal
    seeds = root.generate_state(len(specs), dtype=np.uint32)
    return [
        Job(kind, float(pick.choice(phis)), s, int(sd))
        for (kind, s), sd in zip(specs, seeds, strict=True)
    ]


def run_study(jobs: list[Job], settings: Settings, workers: int) -> pd.DataFrame:
    """Return one row per completed run (runs whose samples had one class only are dropped
    and counted in the report)."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_do, [(j, settings) for j in jobs], chunksize=1))
    return pd.DataFrame([r for r in rows if r is not None])


# --- Baskets and false discovery ------------------------------------------------------------


@dataclass(frozen=True)
class BasketResult:
    """Realised false discovery rate and power over composed baskets."""

    signal_share: float
    fdr: float  # mean over baskets of false discoveries / discoveries (0 when none)
    any_false: float  # share of baskets with at least one false discovery
    power: float  # share of signals discovered
    null_grade_c: float  # share of null indicators reaching grade C or better


def compose_baskets(
    runs: pd.DataFrame,
    tiers: dict[str, int],
    signal_share: float,
    noise_line: float,
    reps: int,
    rng: np.random.Generator,
) -> BasketResult:
    """Return the realised FDR when baskets of the given tier sizes are drawn from the runs
    (nulls from ar1 and regime runs, signals from signal runs, `signal_share` of each tier),
    Benjamini-Hochberg runs within each tier and the tier hurdle applies. A null reaches grade
    C when it passes the hurdle and its raw score is at least 25 and at the noise line.
    Indicators in one basket are drawn independently; in reality they share labels, so
    their p-values are positively dependent, under which BH still controls the FDR."""
    nulls = runs[runs.kind != "signal"]
    sigs = runs[runs.kind == "signal"]
    fdrs, anys, found, n_sig, null_c, n_null = [], [], 0, 0, 0, 0
    for _ in range(reps):
        false = disc = 0
        for tier, size in tiers.items():
            k = round(size * signal_share) if len(sigs) else 0
            pick_n = nulls.sample(size - k, replace=True, random_state=rng)
            pick_s = sigs.sample(k, replace=True, random_state=rng) if k else sigs.iloc[:0]
            p = np.r_[pick_n.p_m3.to_numpy(), pick_s.p_m3.to_numpy()]
            q = benjamini_hochberg(p)
            ok = np.array([passes_hurdle(tier, pi, qi) for pi, qi in zip(p, q, strict=True)])  # type: ignore[arg-type]  # tier keys are Tier literals
            is_null = np.r_[np.ones(size - k, bool), np.zeros(k, bool)]
            false += int(np.sum(ok & is_null))
            disc += int(np.sum(ok))
            found += int(np.sum(ok & ~is_null))
            n_sig += k
            raw = pick_n.raw_score.to_numpy()
            null_c += int(np.sum(ok[: size - k] & (raw >= max(25.0, noise_line))))
            n_null += size - k
        fdrs.append(false / disc if disc else 0.0)
        anys.append(false > 0)
    return BasketResult(
        signal_share,
        float(np.mean(fdrs)),
        float(np.mean(anys)),
        found / n_sig if n_sig else float("nan"),
        null_c / n_null,
    )


def size(p: pd.Series, level: float) -> float:
    """Return the share of p-values at or below `level` (test size when the p are nulls')."""
    return float(np.mean(p.to_numpy() <= level))
