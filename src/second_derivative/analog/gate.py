"""Phase-3 gate: leave-one-episode-out test of the analog forecast (CLAUDE.md §13 phase 3
step 5). Everything runs on pre-2000 S&P 500 data and the cached weekly scores.

Design (spec/decisions.md 2026-12-01, gate):
- Test weeks: every grid week whose 12-month outcome is settled by `TRAINING_END` and on which
  the analog engine can run (enough score history for the covariance, at least one candidate).
- Target: the further decline, from the week's close to the lowest S&P 500 close within the
  next 52 grid weeks (a fraction, 0 when no close is lower).
- Folds: the primary S&P 500 episodes (5%+ from a running high). A week belongs to the first
  episode that recovers on or after it, so each fold runs from one recovery to the next and
  holds a run-up and its decline; weeks after the last recovery form a final fold.
- Purge: a week's forecast never uses an episode whose window (104 weeks before its peak to 52
  after its trough) overlaps its fold's span (the fold's first week to 52 weeks after its last).
- Choice of blend and minimum similarity (`forecast.BLEND_WEIGHTS` x `MIN_SIMILARITIES`) for a
  left-out fold: the lowest mean pinball loss over the other folds' weeks, leaving out weeks
  whose 12-month outcome reaches into the fold and, for every training week, also the episodes
  that overlap the left-out fold. Ties go to the first grid point.
- Benchmark: the base-rate analog forecast. The same candidate episodes, every week of their
  windows equally weighted (one per calendar week, the earliest-listed episode's), outcomes
  read at speed ratio 1 and cut at the window's end as the matches are. When fewer than
  `MIN_MATCHES` matches qualify, the analog forecast is that base rate ("no close match").
"""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from second_derivative.analog.events import Decline
from second_derivative.analog.forecast import (
    BLEND_WEIGHTS,
    MIN_MATCHES,
    MIN_SIMILARITIES,
    QUANTILES,
    candidate_matches,
    match_outcomes,
    select_positions,
    weighted_quantiles,
)
from second_derivative.analog.library import Episode, Kind
from second_derivative.analog.snapshot import known_episodes, window_weeks
from second_derivative.errors import DataError
from second_derivative.validation.bootstrap import bootstrap, interval

HORIZON_WEEKS = 52
TRAINING_END = pd.Timestamp("1999-12-31")
GRID_POINTS: tuple[tuple[float, float], ...] = tuple(
    (b, m) for b in BLEND_WEIGHTS for m in MIN_SIMILARITIES
)
# Pinball loss uses these of `forecast.QUANTILES` (10th, 50th, 90th percentiles).
LOSS_QUANTILES = (0.10, 0.50, 0.90)
COVERAGE_BAND = (0.70, 0.90)
NOMINAL_COVERAGE = 0.80
DM_LEVEL = 0.10
BOOTSTRAP_REPS = 2000
SEED = 20261201
_LOSS_COLS = [QUANTILES.index(q) for q in LOSS_QUANTILES]
_Q10, _Q25, _Q75, _Q90 = (QUANTILES.index(q) for q in (0.10, 0.25, 0.75, 0.90))
_WEEK_NS = 7 * 24 * 3600 * 10**9


# ---- test weeks, outcomes and folds


def gate_weeks(grid: pd.DatetimeIndex, end: pd.Timestamp = TRAINING_END) -> pd.DatetimeIndex:
    """Return the grid weeks whose `HORIZON_WEEKS`-week outcome window ends on or before `end`."""
    pos = np.arange(len(grid) - HORIZON_WEEKS)
    ok = grid[pos + HORIZON_WEEKS] <= end
    return grid[pos[ok]]


def further_declines(
    closes: pd.Series, grid: pd.DatetimeIndex, weeks: pd.DatetimeIndex
) -> np.ndarray:
    """Return, for each week, the fall (a fraction) from its close to the lowest close in the
    next `HORIZON_WEEKS` grid weeks (0 if none is lower)."""
    values = closes.to_numpy(dtype="float64")
    days = closes.index
    out = np.empty(len(weeks))
    for i, wk in enumerate(weeks):
        p = int(grid.searchsorted(wk))
        if p >= len(grid) or grid[p] != wk or p + HORIZON_WEEKS >= len(grid):
            raise DataError(f"{wk:%Y-%m-%d}: no settled {HORIZON_WEEKS}-week outcome")
        a = int(days.searchsorted(wk, side="right"))
        b = int(days.searchsorted(grid[p + HORIZON_WEEKS], side="right"))
        if a == 0:
            raise DataError(f"no close on or before {wk:%Y-%m-%d}")
        base = values[a - 1]
        low = values[a:b].min() if b > a else base
        out[i] = max(0.0, 1.0 - low / base)
    return out


def assign_folds(weeks: pd.DatetimeIndex, declines: Sequence[Decline]) -> np.ndarray:
    """Return each week's fold: the id `spx-<peak>` of the first primary decline that recovers
    on or after it, or `after-<last recovery>` for weeks after the last recovery."""
    pairs = sorted(
        ((d.recovery, d) for d in declines if d.recovery is not None), key=lambda p: p[0]
    )
    done = [d for _, d in pairs]
    recs = pd.DatetimeIndex([r for r, _ in pairs])
    pos = recs.searchsorted(weeks, side="left")
    tail = f"after-{recs[-1]:%Y-%m-%d}" if len(recs) else "after-none"
    labels = [f"spx-{done[p].peak:%Y-%m-%d}" if p < len(done) else tail for p in pos]
    return np.array(labels, dtype=object)


# ---- candidate rows (the slow part, run once per test week)


def week_rows(
    panel: pd.DataFrame,
    closes: pd.Series,
    usrec: pd.Series,
    grid: pd.DatetimeIndex,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Return the candidate matches as of `as_of` with each one's outcome at its clock week
    (`further_decline`, `censored`), its episode record and its window's first and last week.
    Raises `DataError` when the engine cannot run on that date."""
    known = closes.loc[:as_of]
    eps = known_episodes("spx", known, usrec, as_of, grid)
    cands = candidate_matches(panel, as_of, eps, grid)
    by_id = {e.id: e for e in eps}
    extra = []
    for eid, week, ratio in zip(
        cands["episode"], cands["week"], cands["speed_ratio"].astype("float64"), strict=True
    ):
        e = by_id[str(eid)]
        o = match_outcomes(e, pd.Timestamp(week), float(ratio), known, grid)
        win = window_weeks(e, grid).index
        d = e.decline
        extra.append(
            {
                "kind": e.kind, "peak": d.peak, "trough": d.trough, "recovery": d.recovery,
                "peak_close": d.peak_close, "trough_close": d.trough_close,
                "recession": e.recession, "further_decline": o["further_decline"],
                "censored": o["censored"], "window_start": win[0], "window_end": win[-1],
            }
        )  # fmt: skip
    out = pd.concat([cands, pd.DataFrame(extra, index=cands.index)], axis=1)
    out.insert(0, "as_of", as_of)
    return out


def _rows_chunk(
    args: tuple[pd.DataFrame, pd.Series, pd.Series, pd.DatetimeIndex, list[pd.Timestamp]],
) -> tuple[list[pd.DataFrame], list[tuple[pd.Timestamp, str]]]:
    panel, closes, usrec, grid, weeks = args
    frames, skipped = [], []
    for wk in weeks:
        try:
            rows = week_rows(panel, closes, usrec, grid, wk)
        except DataError as exc:
            skipped.append((wk, str(exc)))
            continue
        if rows.empty:
            skipped.append((wk, "no candidate episode"))
            continue
        frames.append(rows)
    return frames, skipped


def gather_rows(
    panel: pd.DataFrame,
    closes: pd.Series,
    usrec: pd.Series,
    grid: pd.DatetimeIndex,
    weeks: pd.DatetimeIndex,
    workers: int,
    end: pd.Timestamp = TRAINING_END,
) -> tuple[pd.DataFrame, list[tuple[pd.Timestamp, str]]]:
    """Return the `week_rows` of every week (one frame, ordered by week) and the weeks skipped
    with the reason, computed in `workers` processes. `closes` must end by `end` (the training
    end, or a holdout window's label date)."""
    if len(closes) and closes.index[-1] > end:
        raise DataError(f"closes must end by {end:%Y-%m-%d}")
    chunks = [list(weeks[i :: max(workers * 4, 1)]) for i in range(max(workers * 4, 1))]
    tasks = [(panel, closes, usrec, grid, c) for c in chunks if c]
    frames: list[pd.DataFrame] = []
    skipped: list[tuple[pd.Timestamp, str]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f, s in pool.map(_rows_chunk, tasks):
            frames += f
            skipped += s
    if not frames:
        raise DataError("the analog engine ran on no test week")
    rows = pd.concat(frames, ignore_index=True)
    rows = rows.sort_values(
        ["as_of", "snapshot_similarity"], ascending=[True, False], kind="stable"
    )
    return rows.reset_index(drop=True), sorted(skipped)


def episode_of(row: pd.Series) -> Episode:
    """Return the episode a `week_rows` row describes."""
    rec = row["recovery"]
    d = Decline(
        pd.Timestamp(row["peak"]),
        pd.Timestamp(row["trough"]),
        None if pd.isna(rec) else pd.Timestamp(rec),
        float(row["peak_close"]),
        float(row["trough_close"]),
    )
    kind: Kind = "leg" if row["kind"] == "leg" else "episode"
    return Episode("spx", kind, d, bool(row["recession"]))


# ---- the leave-one-episode-out evaluation


@dataclass(frozen=True)
class _Week:
    """One test week's candidate rows and base-rate pool, as arrays."""

    snap: np.ndarray
    trend: np.ndarray
    clock: np.ndarray  # clock week codes (ns)
    fd: np.ndarray
    ws: np.ndarray  # window first week codes (ns)
    we: np.ndarray  # window last week codes (ns)
    pool: tuple[str, ...]  # base-rate episodes in library order
    pool_ws: np.ndarray
    pool_we: np.ndarray


def pinball(y: float, q: np.ndarray, levels: Sequence[float] = LOSS_QUANTILES) -> float:
    """Return the mean pinball loss of quantile forecasts `q` (one per level) for outcome `y`."""
    lv = np.asarray(levels, dtype="float64")
    diff = y - np.asarray(q, dtype="float64")
    return float(np.mean(np.maximum(lv * diff, (lv - 1.0) * diff)))


def clustered_dm(d: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
    """Return the mean of the loss differences `d`, its t statistic with a variance from whole
    clusters (sum over clusters of the squared within-cluster sum of deviations, over n^2) and
    the one-sided p-value that the mean is below 0 (Student t, clusters - 1 degrees of
    freedom)."""
    labels = pd.unique(clusters)
    if len(labels) < 2:
        raise DataError("need at least two clusters")
    mean = float(d.mean())
    sums = np.array([(d[clusters == c] - mean).sum() for c in labels])
    var = float((sums**2).sum()) / len(d) ** 2
    if var <= 0:
        raise DataError("the loss difference does not vary")
    stat = mean / np.sqrt(var)
    return mean, float(stat), float(stats.t.cdf(stat, len(labels) - 1))


@dataclass(frozen=True)
class GateResult:
    """`weeks`: one row per test week (as_of, fold, outcome, analog and base quantiles,
    losses, chosen grid point, whether the analog fell back to the base rate). `choices`: the
    grid point chosen for each fold. The rest are the gate statistics."""

    weeks: pd.DataFrame
    choices: pd.DataFrame
    coverage80: float
    coverage80_interval: tuple[float, float]
    coverage50: float
    base_coverage80: float
    loss_analog: float
    loss_base: float
    dm_mean: float
    dm_stat: float
    dm_p: float
    coverage_pass: bool
    skill_pass: bool

    @property
    def passed(self) -> bool:
        """Return True if both the coverage and the skill parts pass."""
        return self.coverage_pass and self.skill_pass


def training_mask(codes: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Return True on the weeks (ns codes) that may train for the left-out weeks `test`: not
    in it, and not a week whose `HORIZON_WEEKS`-week outcome window reaches its first week
    while the week itself is on or before its last."""
    first, last = int(codes[test].min()), int(codes[test].max())
    embargo = (codes + HORIZON_WEEKS * _WEEK_NS >= first) & (codes <= last)
    out: np.ndarray = ~test & ~embargo
    return out


def _overlaps(ws: np.ndarray, we: np.ndarray, spans: Sequence[tuple[int, int]]) -> np.ndarray:
    hit = np.zeros(len(ws), dtype=bool)
    for a, b in spans:
        hit |= (ws <= b) & (we >= a)
    return hit


def evaluate(
    rows: pd.DataFrame,
    outcomes: pd.Series,
    folds: pd.Series,
    base_outcomes: dict[str, tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> GateResult:
    """Run the leave-one-episode-out test.

    `rows`: `week_rows` of every test week; `outcomes` and `folds`: each test week's further
    decline and fold, indexed by week; `base_outcomes`: per episode id, its window week codes
    and the further decline read there at speed ratio 1 (`base_rate_outcomes`)."""
    weeks = pd.DatetimeIndex(outcomes.index)
    codes = weeks.as_unit("ns").asi8
    fold_arr = folds.reindex(weeks).to_numpy(dtype=object)
    spans: dict[str, tuple[int, int]] = {}
    for f in pd.unique(fold_arr):
        c = codes[fold_arr == f]
        spans[str(f)] = (int(c.min()), int(c.max()) + HORIZON_WEEKS * _WEEK_NS)
    data = _week_data(rows, weeks)
    y = outcomes.to_numpy(dtype="float64")
    n, g = len(weeks), len(GRID_POINTS)

    # Each week's forecasts under its own fold's purge, for every grid point.
    base_q = np.full((n, len(QUANTILES)), np.nan)
    q_all = np.full((n, g, len(QUANTILES)), np.nan)
    fallback = np.zeros((n, g), dtype=bool)
    for t in range(n):
        own = [spans[str(fold_arr[t])]]
        bq0, q0, fb0 = _forecasts(data[t], own, base_outcomes)
        base_q[t], q_all[t], fallback[t] = bq0, q0, fb0
    ok = np.isfinite(base_q).all(axis=1)
    loss = np.full((n, g), np.nan)
    base_loss = np.full(n, np.nan)
    for t in np.flatnonzero(ok).tolist():
        loss[t] = [pinball(y[t], q_all[t, j, _LOSS_COLS]) for j in range(g)]
        base_loss[t] = pinball(y[t], base_q[t, _LOSS_COLS])

    # Grid choice for each left-out fold, from the other folds' weeks only.
    chosen = np.zeros(n, dtype="int64")
    choice_rows = []
    for f, (lo, hi) in spans.items():
        test = fold_arr == f
        train = np.flatnonzero(training_mask(codes, test) & ok)
        total = np.zeros(g)
        count = np.zeros(g)
        for t in train.tolist():
            d = data[t]
            own = [spans[str(fold_arr[t])]]
            # The rows' episodes are the pool's, so the pool tells whether the fold matters here.
            touched = (
                _overlaps(d.pool_ws, d.pool_we, [(lo, hi)]) & ~_overlaps(d.pool_ws, d.pool_we, own)
            ).any()
            if not touched:
                total += loss[t]
                count += 1
                continue
            bq, q, _ = _forecasts(d, [*own, (lo, hi)], base_outcomes)
            if not np.isfinite(bq).all():
                continue
            total += [pinball(y[t], q[j, _LOSS_COLS]) for j in range(g)]
            count += 1
        if float(np.max(count)) == 0.0:
            raise DataError(f"fold {f}: no training week")
        best = int(np.argmin(total / count))
        chosen[test] = best
        blend, min_sim = GRID_POINTS[best]
        choice_rows.append(
            {"fold": f, "weeks": int(test.sum()), "train_weeks": int(count[best]),
             "blend": blend, "min_similarity": min_sim, "train_loss": total[best] / count[best]}
        )  # fmt: skip

    idx = np.arange(n)
    aq = q_all[idx, chosen]
    out = pd.DataFrame(
        {
            "fold": fold_arr, "outcome": y,
            "loss_analog": loss[idx, chosen], "loss_base": base_loss,
            "fallback": fallback[idx, chosen],
            "blend": [GRID_POINTS[j][0] for j in chosen],
            "min_similarity": [GRID_POINTS[j][1] for j in chosen],
        },
        index=weeks,
    )  # fmt: skip
    for k, qv in enumerate(QUANTILES):
        out[f"analog_q{round(qv * 100)}"] = aq[:, k]
        out[f"base_q{round(qv * 100)}"] = base_q[:, k]
    out = out[ok]
    return _summarise(out, pd.DataFrame(choice_rows), rng)


def forward_evaluate(
    rows: pd.DataFrame,
    outcomes: pd.Series,
    folds: pd.Series,
    base_outcomes: dict[str, tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    blend: float,
    min_similarity: float,
) -> GateResult:
    """Run the gate's tests forward at one fixed grid point (the holdout, spec/decisions.md
    2026-12-20 part 5): each week's candidates are only the episodes known that week, so
    nothing is purged and nothing is chosen. Arguments as in `evaluate`; `folds` only cluster
    the tests."""
    if (blend, min_similarity) not in GRID_POINTS:
        raise DataError(f"({blend}, {min_similarity}) is not a grid point")
    j = GRID_POINTS.index((blend, min_similarity))
    weeks = pd.DatetimeIndex(outcomes.index)
    data = _week_data(rows, weeks)
    y = outcomes.to_numpy(dtype="float64")
    n = len(weeks)
    base_q = np.full((n, len(QUANTILES)), np.nan)
    aq = np.full((n, len(QUANTILES)), np.nan)
    fallback = np.zeros(n, dtype=bool)
    for t in range(n):
        bq, q, fb = _forecasts(data[t], [], base_outcomes)
        base_q[t], aq[t], fallback[t] = bq, q[j], fb[j]
    ok = np.isfinite(base_q).all(axis=1)
    loss = np.full(n, np.nan)
    base_loss = np.full(n, np.nan)
    for t in np.flatnonzero(ok).tolist():
        loss[t] = pinball(y[t], aq[t, _LOSS_COLS])
        base_loss[t] = pinball(y[t], base_q[t, _LOSS_COLS])
    out = pd.DataFrame(
        {
            "fold": folds.reindex(weeks).to_numpy(dtype=object), "outcome": y,
            "loss_analog": loss, "loss_base": base_loss, "fallback": fallback,
            "blend": blend, "min_similarity": min_similarity,
        },
        index=weeks,
    )  # fmt: skip
    for k, qv in enumerate(QUANTILES):
        out[f"analog_q{round(qv * 100)}"] = aq[:, k]
        out[f"base_q{round(qv * 100)}"] = base_q[:, k]
    out = out[ok]
    choices = pd.DataFrame(
        [{"fold": "all", "weeks": len(out), "train_weeks": 0, "blend": blend,
          "min_similarity": min_similarity, "train_loss": np.nan}]
    )  # fmt: skip
    return _summarise(out, choices, rng)


def _summarise(out: pd.DataFrame, choices: pd.DataFrame, rng: np.random.Generator) -> GateResult:
    y = out["outcome"].to_numpy()
    tol = 1e-12
    hit80 = (y >= out["analog_q10"].to_numpy() - tol) & (y <= out["analog_q90"].to_numpy() + tol)
    hit50 = (y >= out["analog_q25"].to_numpy() - tol) & (y <= out["analog_q75"].to_numpy() + tol)
    base80 = (y >= out["base_q10"].to_numpy() - tol) & (y <= out["base_q90"].to_numpy() + tol)
    folds = out["fold"].to_numpy(dtype=object)
    groups = [np.flatnonzero(folds == f) for f in pd.unique(folds)]

    def draw(g: np.random.Generator) -> np.ndarray:
        pick = g.integers(0, len(groups), size=len(groups))
        return np.concatenate([groups[i] for i in pick])

    boots = bootstrap(lambda ix: float(hit80[ix].mean()), draw, BOOTSTRAP_REPS, rng)
    ci = interval(boots, 0.95)
    la, lb = out["loss_analog"].to_numpy(), out["loss_base"].to_numpy()
    dm_mean, dm_stat, dm_p = clustered_dm(la - lb, folds)
    cov = float(hit80.mean())
    cov_pass = COVERAGE_BAND[0] <= cov <= COVERAGE_BAND[1] and ci[0] <= NOMINAL_COVERAGE <= ci[1]
    skill_pass = float(la.mean()) < float(lb.mean()) and dm_p < DM_LEVEL
    return GateResult(
        weeks=out, choices=choices, coverage80=cov, coverage80_interval=ci,
        coverage50=float(hit50.mean()), base_coverage80=float(base80.mean()),
        loss_analog=float(la.mean()), loss_base=float(lb.mean()),
        dm_mean=dm_mean, dm_stat=dm_stat, dm_p=dm_p,
        coverage_pass=bool(cov_pass), skill_pass=bool(skill_pass),
    )  # fmt: skip


def _week_data(rows: pd.DataFrame, weeks: pd.DatetimeIndex) -> list[_Week]:
    out = []
    groups = dict(tuple(rows.groupby("as_of", sort=False)))
    for wk in weeks:
        if wk not in groups:
            raise DataError(f"{wk:%Y-%m-%d}: no candidate rows")
        r = groups[wk]
        lib = r.sort_values(["peak", "kind", "trough"], kind="stable")  # "episode" < "leg"
        lib = lib.drop_duplicates("episode")
        out.append(
            _Week(
                snap=r["snapshot_similarity"].to_numpy(dtype="float64"),
                trend=r["trend_similarity"].to_numpy(dtype="float64"),
                clock=pd.DatetimeIndex(r["week"]).as_unit("ns").asi8,
                fd=r["further_decline"].to_numpy(dtype="float64"),
                ws=pd.DatetimeIndex(r["window_start"]).as_unit("ns").asi8,
                we=pd.DatetimeIndex(r["window_end"]).as_unit("ns").asi8,
                pool=tuple(str(x) for x in lib["episode"]),
                pool_ws=pd.DatetimeIndex(lib["window_start"]).as_unit("ns").asi8,
                pool_we=pd.DatetimeIndex(lib["window_end"]).as_unit("ns").asi8,
            )
        )
    return out


def _forecasts(
    d: _Week,
    purge: Sequence[tuple[int, int]],
    base_outcomes: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the base-rate quantiles (NaN if its pool is empty after the purge) and, per grid
    point, the analog quantiles and whether they fell back to the base rate."""
    keep_pool = ~_overlaps(d.pool_ws, d.pool_we, purge)
    base = base_quantiles([d.pool[i] for i in np.flatnonzero(keep_pool)], base_outcomes)
    eligible = ~_overlaps(d.ws, d.we, purge)
    q = np.empty((len(GRID_POINTS), len(QUANTILES)))
    fb = np.zeros(len(GRID_POINTS), dtype=bool)
    for j, (blend, min_sim) in enumerate(GRID_POINTS):
        sim = blend * d.snap + (1.0 - blend) * d.trend
        pos = select_positions(sim, d.clock, min_sim, eligible)
        if len(pos) < MIN_MATCHES or sim[pos].sum() <= 0:
            q[j], fb[j] = base, True
        else:
            q[j] = weighted_quantiles(d.fd[pos], sim[pos])
    return base, q, fb


def base_quantiles(
    pool: Sequence[str], base_outcomes: dict[str, tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """Return the base-rate analog quantiles: every window week of the `pool` episodes (in
    library order) equally weighted, a calendar week counted once (the first episode's). NaN
    when the pool is empty."""
    if not pool:
        return np.full(len(QUANTILES), np.nan)
    weeks = np.concatenate([base_outcomes[e][0] for e in pool])
    fd = np.concatenate([base_outcomes[e][1] for e in pool])
    _, first = np.unique(weeks, return_index=True)
    first = np.sort(first)
    return weighted_quantiles(fd[first], np.ones(len(first)))


def base_rate_outcomes(
    rows: pd.DataFrame, closes: pd.Series, grid: pd.DatetimeIndex
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return, for every episode in `rows`, its window week codes (ns) and the further decline
    read at each at speed ratio 1 (`forecast.match_outcomes`, cut at the window's end)."""
    if (rows.groupby("episode")["trough"].nunique() > 1).any():
        raise DataError("an episode id has two different records")
    first = rows.drop_duplicates("episode")
    return {
        str(row["episode"]): episode_base_outcomes(episode_of(row), closes, grid)
        for _, row in first.iterrows()
    }


def episode_base_outcomes(
    e: Episode, closes: pd.Series, grid: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Return the episode's window week codes (ns) and the further decline read at each at
    speed ratio 1 (`forecast.match_outcomes`, cut at the window's end)."""
    win = window_weeks(e, grid).index
    fd = np.array([match_outcomes(e, w, 1.0, closes, grid)["further_decline"] for w in win])
    return pd.DatetimeIndex(win).as_unit("ns").asi8, fd
