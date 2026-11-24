"""The Accuracy Score (0-100), its gates and the grade (spec/10 §10c.7), the tier hurdles
(§10b.10(b), §10c.5).

Everything here is arithmetic on numbers computed elsewhere: the skill parts arrive as the 10th
percentiles of their M1 bootstrap distributions (`bootstrap.pessimistic`), significance as
Monte Carlo p-values. The constants are frozen with `frozen-v1` (§10c.7).
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from second_derivative.errors import DataError

Floats = NDArray[np.float64]
Tier = Literal["A", "B", "C", "P", "M", "N"]
Grade = Literal["A", "B", "C", "U"]
Timing = Literal["leading", "coincident"]

WEIGHTS = {"d": 0.40, "k": 0.20, "w": 0.15, "s": 0.15, "r": 0.10}
FULL_AUC_GAIN = 0.20  # AUC 0.70 earns full discrimination marks
FULL_BSS = 0.10
FULL_J = 0.40
DETECTION_WEEKS = 26.0
# N (controls, never weighted) takes tier A's hurdle, the loosest, so a negative control that
# fails it fails the easiest test there is (spec/decisions.md 2026-11-24).
HURDLE_T: dict[Tier, float] = {"A": 2.5, "B": 3.0, "C": 3.5, "P": 3.5, "M": 3.0, "N": 2.5}
FDR_Q = 0.10


def _clip(v: float) -> float:
    return float(min(max(v, 0.0), 1.0))


def hurdle_p(tier: Tier) -> float:
    """Return the largest Monte Carlo p-value that clears a tier's |t| hurdle, through the
    one-sided normal equivalent p = 1 - Phi(t): 0.0062 (A, N), 0.00135 (B, M), 0.00023
    (C, P)."""
    return float(stats.norm.sf(HURDLE_T[tier]))


def passes_hurdle(tier: Tier, p: float, q: float) -> bool:
    """Return True if a discovery test clears its tier's hurdle: q < 0.10 within the tier and
    the Monte Carlo p at or below the tier's |t| equivalent (§10b.10(b)). Extra requirements
    (replication, placebo, beating the components) are checked where weights are set."""
    return q < FDR_Q and p <= hurdle_p(tier)


def stability_share(aucs: ArrayLike) -> float:
    """Return the share of sub-samples (decades, markets; each with at least one event) where
    AUC > 0.5. The caller drops sub-samples without an event."""
    a = np.asarray(aucs, dtype="float64")
    if a.ndim != 1 or len(a) == 0 or np.isnan(a).any():
        raise DataError("stability needs at least one sub-sample AUC and no NaN")
    return float(np.mean(a > 0.5))


@dataclass(frozen=True)
class Parts:
    """The five parts of the Accuracy Score, each 0-1."""

    d: float
    k: float
    w: float
    s: float
    r: float

    def total(self) -> float:
        """Return 100 x the weighted sum of the parts."""
        w = WEIGHTS
        return 100.0 * (
            w["d"] * self.d + w["k"] * self.k + w["w"] * self.w + w["s"] * self.s + w["r"] * self.r
        )


@dataclass(frozen=True)
class ScoreInputs:
    """What one indicator x score fed brings to the score (one sample: training or holdout).

    auc10, bss10, j10: 10th percentiles of the bootstrap distributions. For coincident
    indicators j10 is ignored and detection quality is used instead. confirm_p is the holdout
    Monte Carlo p for the out-of-sample grade, or the best replication p for the training grade
    (§10c.7: "training grade: replication p < 0.05")."""

    auc10: float
    bss10: float
    j10: float
    stability: float  # share from `stability_share`
    replication: float  # share of independent samples with p < 0.05, same sign
    n_events: int
    hurdle_passed: bool
    noise_line: float  # 95th percentile of the null Accuracy Score (M3)
    rests_on_one_episode: bool  # LOEO: dropping one episode pushes p >= 0.10
    confirm_p: float
    timing: Timing = "leading"
    median_delay_weeks: float = float("nan")  # coincident only
    false_detection_rate: float = float("nan")  # coincident only


@dataclass(frozen=True)
class ScoreResult:
    """The Accuracy Score after gates (None = not enough events), its parts, the score before
    any cap, the grade and the gate labels that applied, in order."""

    score: float | None
    raw: float | None
    parts: Parts | None
    grade: Grade
    gates: tuple[str, ...]


def parts(inp: ScoreInputs) -> Parts:
    """Return the five parts (§10c.7 table, gate 5 for coincident indicators)."""
    if inp.timing == "coincident":
        if np.isnan(inp.median_delay_weeks) or np.isnan(inp.false_detection_rate):
            raise DataError("coincident indicators need detection delay and false-detection rate")
        w = _clip(1.0 - inp.median_delay_weeks / DETECTION_WEEKS) * (
            1.0 - _clip(inp.false_detection_rate)
        )
    else:
        w = _clip(inp.j10 / FULL_J)
    return Parts(
        d=_clip((inp.auc10 - 0.5) / FULL_AUC_GAIN),
        k=_clip(inp.bss10 / FULL_BSS),
        w=w,
        s=max(0.0, 2.0 * inp.stability - 1.0),
        r=_clip(inp.replication),
    )


def accuracy_score(inp: ScoreInputs) -> ScoreResult:
    """Return the Accuracy Score, gates and grade (§10c.7).

    Gates in order: (1) fewer than 3 events: no score; (2) tier hurdle failed: capped at 20;
    (3) raw score below the noise line: grade U (the noise line is built from raw null scores,
    so the raw score is compared); (4) rests on one episode: capped at 49. Grade: A >= 70 with
    8+ events, confirm_p < 0.01 and no single-episode dependence; B >= 50 with 5+ events and
    confirm_p < 0.05; C >= 25; each needs the hurdle passed and no failed gate, else U."""
    if inp.n_events < 3:
        return ScoreResult(None, None, None, "U", ("not enough events",))
    pt = parts(inp)
    raw = pt.total()
    score = raw
    gates: list[str] = []
    if not inp.hurdle_passed:
        score = min(score, 20.0)
        gates.append("no evidence of skill")
    if raw < inp.noise_line:
        gates.append("indistinguishable from noise")
    if inp.rests_on_one_episode:
        score = min(score, 49.0)
        gates.append("rests on one episode")
    grade: Grade = "U"
    if inp.hurdle_passed and raw >= inp.noise_line:
        if (
            score >= 70
            and inp.n_events >= 8
            and inp.confirm_p < 0.01
            and not inp.rests_on_one_episode
        ):
            grade = "A"
        elif score >= 50 and inp.n_events >= 5 and inp.confirm_p < 0.05:
            grade = "B"
        elif score >= 25:
            grade = "C"
    return ScoreResult(score, raw, pt, grade, tuple(gates))
