"""The phase-3c-i gate (CLAUDE.md §13, phase 3c-i step 5): data in, coverage tests and report
out.

Test design fixed before the run (`spec/decisions.md` 2026-12-08, build, phase 3c-i step 5,
with the pooling of horizons for the conditioned variant chosen by the owner before any number
existed). At the last trading day of each month before 2000, the step-2 engine (`engine.py`,
settings unchanged, 10,000 paths, seed 20261208) forecasts each shown model portfolio's worst
drawdown over 1, 3, 6 and 12 months from the asset returns known that day; the outcome is the
worst drawdown that followed, from the returns known on 1999-12-31. Per horizon the origins
do not overlap: every month for 1 month, March/June/September/December for 3 months, June and
December for 6, December for 12. The hit series "outcome above the forecast's 90th percentile"
gets Kupiec's and Christoffersen's tests; the gate is met when none of the 32 (4 portfolios x
4 horizons x 2 tests) rejects at 5% after Holm's adjustment. The S&P 500 price index (the
market drawdown outlook) is reported beside them, not deciding.

Reported, not deciding: pinball loss (10th, 50th, 90th percentiles) against a
volatility-scaling forecast (a driftless random walk of the log value with the portfolio's
trailing 252-day volatility). Decided separately: a conditioned variant from 1970, whose
bootstrap block starts are weighted toward historical days followed by an S&P 500 fall of 10%+
within 12 months, so their weighted share equals Correction Risk's walk-forward probability
(and, for portfolios holding bonds, toward days with a similar stock-bond correlation).
"""

import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import partial

import numpy as np
import pandas as pd

from second_derivative.backtest.labels import add_months, forward_min_return
from second_derivative.errors import DataError
from second_derivative.portfolio import engine as en
from second_derivative.portfolio import model as pm
from second_derivative.portfolio.config import ModelPortfolio
from second_derivative.provenance import git_hash, library_versions
from second_derivative.validation.coverage import coverage, wilson_interval
from second_derivative.validation.tests import diebold_mariano, holm

HORIZON_MONTHS: dict[str, tuple[int, ...]] = {
    "1m": tuple(range(1, 13)),
    "3m": (3, 6, 9, 12),
    "6m": (6, 12),
    "1y": (12,),
}
LEVELS = (0.10, 0.50, 0.90, 0.95)
LOSS_LEVELS = (0.10, 0.50, 0.90)
HIT_LEVEL, HIT_RATE = 0.90, 0.10
GATE_ALPHA = 0.05
COND_P = 0.10
COND_START = pd.Timestamp("1970-01-01")
COND_FALL = 0.10  # an S&P 500 fall of 10% or more within 12 months
COND_MONTHS = 12
CORR_DAYS = 252
CORR_BANDWIDTH = 0.2
VOL_DAYS = 252
DM_LAGS = 3
ENGINE, COND, VOL = "engine", "conditioned", "vol_scaling"
MARKET_INDEX = ModelPortfolio(
    id="sp500_index", name="S&P 500 (price, the market drawdown outlook)",
    weights={"sp500_price": 1.0}, leverage=1.0, shown=True,
)  # fmt: skip


def origin_dates(index: pd.DatetimeIndex, last_day: pd.Timestamp) -> pd.DatetimeIndex:
    """Return the last trading day of each month in `index` up to `last_day`; the month of
    `last_day` counts only if `last_day` is in `index` and ends its month there."""
    idx = pd.DatetimeIndex(index)
    ends = idx[pm.month_ends(idx)]
    return ends[(ends < idx[-1]) & (ends <= last_day)]


def scheduled(origin: pd.Timestamp, horizon: str) -> bool:
    """True when `origin` is one of `horizon`'s non-overlapping origins (by its month)."""
    return origin.month in HORIZON_MONTHS[horizon]


def pinball(y: float, q: Sequence[float], levels: Sequence[float] = LOSS_LEVELS) -> float:
    """Return the mean pinball loss of the quantile forecasts `q` (one per level) for `y`."""
    lv = np.asarray(levels, dtype="float64")
    diff = y - np.asarray(q, dtype="float64")
    return float(np.mean(np.maximum(lv * diff, (lv - 1.0) * diff)))


def engine_drawdowns(
    history: np.ndarray,
    portfolio: ModelPortfolio,
    loan_rate_pct: float,
    origin: pd.Timestamp,
    horizon: int,
    settings: en.EngineSettings,
    seed: int,
    start_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return the simulated worst drawdown so far, shape (paths, `horizon`), by the same steps
    as `engine.outlook` (which simulates 252 days; the first `horizon` days are the same draws).
    `history` holds the portfolio's assets in `portfolio.weights` order."""
    rng = np.random.default_rng(seed)
    paths, _ = en.simulate(history, horizon, settings, rng, start_weights)
    growth = (1.0 + loan_rate_pct / 100.0) ** (1.0 / 252.0) - 1.0
    port = en.simulate_account(
        paths,
        np.array([portfolio.weights[n] for n in portfolio.weights]),
        portfolio.leverage,
        growth,
        en.future_month_ends(origin.date(), horizon),
    )[0]
    return en.drawdowns(port)[0]


def walk_drawdowns(
    n_paths: int, horizons: Sequence[int], rng: np.random.Generator
) -> dict[int, np.ndarray]:
    """Return, per horizon in days, the worst fall of a standard random walk (unit daily
    steps, starting at 0, counted as a high) below its running high, one per path: the
    volatility-scaling forecast of the drawdown is then 1 - exp(-sigma x this)."""
    h_max = max(horizons)
    w = np.cumsum(rng.standard_normal((n_paths, h_max)), axis=1)
    fall = np.maximum.accumulate(np.maximum(np.maximum.accumulate(w, axis=1), 0.0) - w, axis=1)
    return {h: fall[:, h - 1].copy() for h in horizons}


def trailing_vol(returns: pd.Series, days: int = VOL_DAYS) -> float:
    """Return the root mean square of the last `days` daily log returns (driftless); NaN if
    fewer are known."""
    r = returns.dropna().to_numpy(dtype="float64")
    if len(r) < days:
        return math.nan
    return float(np.sqrt(np.mean(np.log1p(r[-days:]) ** 2)))


def day_labels(closes: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (1.0 where the S&P 500 closed 10%+ below a day's close within 12 months after
    it, else 0.0, NaN where the window runs past the data; each window's end date), both
    indexed by day."""
    fwd = forward_min_return(closes, COND_MONTHS)
    lab = (fwd <= -COND_FALL).astype("float64").where(fwd.notna())
    days = pd.DatetimeIndex(closes.index)
    return lab, pd.Series(add_months(days, COND_MONTHS), index=days)


def correlation_kernel(
    stock: np.ndarray, bond: np.ndarray, days: int = CORR_DAYS, bandwidth: float = CORR_BANDWIDTH
) -> np.ndarray:
    """Return exp(-((c_d - c_t) / bandwidth)^2 / 2) per day, c = the `days`-day correlation of
    the two return series ending that day and c_t its last value; 0 where c_d is not known."""
    c = (
        pd.Series(stock)
        .rolling(days, min_periods=days)
        .corr(pd.Series(bond))
        .to_numpy(dtype="float64")
    )
    if np.isnan(c[-1]):
        raise DataError("the stock-bond correlation is not known on the last day")
    k = np.exp(-(((c - c[-1]) / bandwidth) ** 2) / 2.0)
    return np.where(np.isnan(k), 0.0, k)


def condition_weights(
    labels: np.ndarray, prob: float, kernel: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Return (block-start weights summing to 1, theta): w_d proportional to kernel_d x
    exp(theta x L_d) on days with a known label (others 0), theta solved in closed form so the
    weighted share of days with L_d = 1 equals `prob`."""
    if not 0.0 < prob < 1.0:
        raise DataError("the probability must be in (0, 1)")
    base = np.ones(len(labels)) if kernel is None else np.asarray(kernel, dtype="float64")
    if base.shape != labels.shape:
        raise DataError("labels and kernel differ in length")
    known = ~np.isnan(labels) & (base > 0)
    k1 = float(base[known & (labels == 1.0)].sum())
    k0 = float(base[known & (labels == 0.0)].sum())
    if k1 <= 0.0 or k0 <= 0.0:
        raise DataError("both outcomes need weight in the history")
    theta = math.log(prob * k0 / ((1.0 - prob) * k1))
    w = np.where(known, base * np.where(labels == 1.0, math.exp(theta), 1.0), 0.0)
    return w / w.sum(), theta


@dataclass(frozen=True)
class OriginInput:
    """What one origin's forecasts read: data as known at its close."""

    origin: pd.Timestamp
    assets: pd.DataFrame  # `returns.asset_returns(con, origin)`
    bill_pct: float  # bill rate known at the origin (NaN if none yet)
    prob: float  # Correction Risk's walk-forward probability (NaN before 1970)


@dataclass(frozen=True)
class Context:
    """What every origin shares: outcomes and labels from data as known on 1999-12-31."""

    realised: Mapping[str, pd.Series]  # portfolio id -> daily returns on equity
    labels: pd.Series  # `day_labels`
    label_ends: pd.Series
    walk: Mapping[int, np.ndarray]  # `walk_drawdowns`
    spread_pct_points: float
    conditioned: tuple[str, ...]  # portfolio ids the conditioned variant runs on
    bonds: tuple[str, ...]  # portfolio ids that hold bonds (the correlation kernel)
    settings: en.EngineSettings
    seed: int


def _row(
    series: str, variant: str, o: pd.Timestamp, h: str, y: float, q: np.ndarray
) -> dict[str, object]:
    qs = np.quantile(q, LEVELS)
    row: dict[str, object] = {"series": series, "variant": variant, "origin": o, "horizon": h,
                              "realised": y}  # fmt: skip
    row |= {f"q{round(lv * 100)}": float(v) for lv, v in zip(LEVELS, qs, strict=True)}
    row["pinball"] = pinball(y, qs[: len(LOSS_LEVELS)])
    return row


def forecast_origin(
    inp: OriginInput, portfolios: Sequence[ModelPortfolio], ctx: Context
) -> tuple[list[dict[str, object]], list[str]]:
    """Return the forecast rows of one origin (every portfolio and scheduled horizon whose
    outcome is known and whose forecasts can all be made) and notes on what was skipped."""
    rows: list[dict[str, object]] = []
    notes: list[str] = []
    o = inp.origin
    for p in portfolios:
        real = ctx.realised[p.id]
        pos = int(real.index.searchsorted(o, side="right"))  # first day after the origin
        if pos == 0 or real.index[pos - 1] != o:
            continue  # the outcome series does not cover the origin's close
        due = {h: en.HORIZONS[h] for h in HORIZON_MONTHS if scheduled(o, h)}
        due = {h: d for h, d in due.items() if pos + d <= len(real)}
        if not due:
            continue
        names = list(p.weights)
        hist = pm.complete_stretch(inp.assets[names], p.id)
        if len(hist) - ctx.settings.warmup_days < ctx.settings.min_history_days:
            continue
        if p.leverage > 1.0 and math.isnan(inp.bill_pct):
            continue
        rate = inp.bill_pct + ctx.spread_pct_points if p.leverage > 1.0 else 0.0
        try:
            own = pm.portfolio_returns(inp.assets, p, ctx.spread_pct_points)
        except DataError as exc:
            notes.append(f"{p.id} {o:%Y-%m-%d}: no volatility benchmark ({exc})")
            continue
        sigma = trailing_vol(own)
        if math.isnan(sigma):
            continue
        h_max = max(due.values())
        x = hist.to_numpy(dtype="float64")
        dd = engine_drawdowns(x, p, rate, o, h_max, ctx.settings, ctx.seed)
        cond = None
        if p.id in ctx.conditioned and not math.isnan(inp.prob) and o >= COND_START:
            days = pd.DatetimeIndex(hist.index[ctx.settings.warmup_days :])
            lab = ctx.labels.reindex(days).to_numpy(dtype="float64")
            ended = (ctx.label_ends.reindex(days) <= o).to_numpy()
            lab = np.where(ended, lab, np.nan)
            kernel = None
            if p.id in ctx.bonds:
                full = correlation_kernel(hist["sp500"].to_numpy(), hist["treasury_10y"].to_numpy())
                kernel = full[ctx.settings.warmup_days :]
            w, _ = condition_weights(lab, inp.prob, kernel)
            cond = engine_drawdowns(x, p, rate, o, h_max, ctx.settings, ctx.seed, w)
        r = real.to_numpy(dtype="float64")
        for h, d in due.items():
            y = float(en.drawdowns(r[None, pos : pos + d])[0][0, -1])
            rows.append(_row(p.id, ENGINE, o, h, y, dd[:, d - 1]))
            rows.append(_row(p.id, VOL, o, h, y, 1.0 - np.exp(-sigma * ctx.walk[d])))
            if cond is not None:
                rows.append(_row(p.id, COND, o, h, y, cond[:, d - 1]))
    return rows, notes


def run(
    inputs: Sequence[OriginInput],
    portfolios: Sequence[ModelPortfolio],
    ctx: Context,
    workers: int = 1,
) -> tuple[pd.DataFrame, list[str]]:
    """Return every forecast row (one per series, variant, origin and horizon) and the notes."""
    fn = partial(forecast_origin, portfolios=portfolios, ctx=ctx)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(fn, inputs, chunksize=4))
    else:
        results = [fn(i) for i in inputs]
    rows = [r for res in results for r in res[0]]
    notes = [n for res in results for n in res[1]]
    if not rows:
        raise DataError("no origin could be scored")
    frame = pd.DataFrame(rows).sort_values(["series", "variant", "horizon", "origin"])
    return frame.reset_index(drop=True), notes


# ---- statistics


@dataclass(frozen=True)
class Cell:
    """Coverage of one series, variant and horizon."""

    series: str
    variant: str
    horizon: str
    first: pd.Timestamp
    last: pd.Timestamp
    n: int
    hits90: int
    rate90_ci: tuple[float, float]
    p_pof: float
    p_ind: float
    p_cc: float
    hits95: int
    p_pof95: float
    pinball: float


def cells(frame: pd.DataFrame, variant: str) -> list[Cell]:
    """Return the coverage of every series and horizon of `variant`, in date order."""
    out = []
    sub = frame[frame["variant"] == variant]
    for (s, h), g in sub.groupby(["series", "horizon"], sort=False):
        g = g.sort_values("origin")
        y = g["realised"].to_numpy()
        hit90 = (y > g["q90"].to_numpy()).astype("int64")
        hit95 = (y > g["q95"].to_numpy()).astype("int64")
        c90, c95 = coverage(hit90, HIT_RATE), coverage(hit95, 0.05)
        out.append(Cell(str(s), variant, str(h), g["origin"].iloc[0], g["origin"].iloc[-1],
                        len(g), c90.hits, wilson_interval(c90.hits, c90.n), c90.p_pof,
                        c90.p_ind, c90.p_cc, c95.hits, c95.p_pof,
                        float(g["pinball"].mean())))  # fmt: skip
    return out


def holm_table(cs: Sequence[Cell], deciding: Sequence[str]) -> pd.DataFrame:
    """Return the deciding tests (Kupiec and Christoffersen of each deciding series and
    horizon) with Holm-adjusted p-values across all of them."""
    rows = []
    for c in cs:
        if c.series in deciding:
            rows.append({"series": c.series, "horizon": c.horizon, "test": "Kupiec", "p": c.p_pof})
            rows.append({"series": c.series, "horizon": c.horizon, "test": "Christoffersen",
                         "p": c.p_ind})  # fmt: skip
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p"].to_numpy())
    t["rejects"] = t["p_holm"] <= GATE_ALPHA
    return t


def pooled_dm(frame: pd.DataFrame, series: str, a: str, b: str) -> tuple[float, float, int]:
    """Return (mean pinball of `a`, of `b`, over the (origin, horizon) cells both have),
    the one-sided Diebold-Mariano p that `a` has the lower loss (each origin's summed loss
    over its horizons; Newey-West with `DM_LAGS` lags; NaN when the losses are identical), and
    the origins used."""
    sub = frame[frame["series"] == series]
    pa = sub[sub["variant"] == a].set_index(["origin", "horizon"])["pinball"]
    pb = sub[sub["variant"] == b].set_index(["origin", "horizon"])["pinball"]
    both = pa.index.intersection(pb.index)
    pa, pb = pa.loc[both], pb.loc[both]
    sa = pa.groupby(level="origin").sum().sort_index()
    sb = pb.groupby(level="origin").sum().sort_index()
    diff = float(pa.mean()) - float(pb.mean())
    if np.allclose(sa.to_numpy(), sb.to_numpy(), rtol=0.0, atol=1e-15):
        return diff, math.nan, len(sa)  # the same forecasts: nothing to test
    dm = diebold_mariano(sa.to_numpy(), sb.to_numpy(), DM_LAGS + 1)
    return diff, dm.p_a_better, len(sa)


@dataclass(frozen=True)
class Verdict:
    """The gate's decisions."""

    engine_met: bool
    engine_tests: pd.DataFrame
    cond_coverage_met: bool
    cond_tests: pd.DataFrame
    cond_beats: dict[str, tuple[float, float, int]]  # id -> (mean diff, p, origins)
    cond_wins: int
    cond_replaces: bool


def verdict(frame: pd.DataFrame, deciding: Sequence[str]) -> Verdict:
    """Return the gate's decisions on the forecast rows."""
    eng = holm_table(cells(frame, ENGINE), deciding)
    have_cond = frame["variant"].eq(COND).any()
    cond_t = holm_table(cells(frame, COND), deciding) if have_cond else eng.iloc[0:0]
    beats: dict[str, tuple[float, float, int]] = {}
    if have_cond:
        beats = {s: pooled_dm(frame, s, COND, ENGINE) for s in deciding}
    wins = sum(1 for d, p, _ in beats.values() if d < 0 and p < COND_P)
    cond_cov = bool(have_cond and not cond_t["rejects"].any())
    return Verdict(
        engine_met=not eng["rejects"].any(),
        engine_tests=eng,
        cond_coverage_met=cond_cov,
        cond_tests=cond_t,
        cond_beats=beats,
        cond_wins=wins,
        cond_replaces=cond_cov and wins >= 3,
    )


def exceedance_note(cs: Sequence[Cell], series: str) -> str | None:
    """Return one line with how often `series`'s 90th-percentile worst drawdown was exceeded
    before 2000, per horizon (share of the gate's origins, 0-100%), or None if the gate has no
    cell for it. Owner, 2026-12-09: shown beside the forecasts, since the all-stock series were
    exceeded more often than 10% (tails may be understated)."""
    order = list(HORIZON_MONTHS)
    own = sorted((c for c in cs if c.series == series), key=lambda c: order.index(c.horizon))
    if not own:
        return None
    rates = ", ".join(f"{c.horizon} {c.hits90 / c.n:.0%} of {c.n}" for c in own)
    flag = (
        " (above 10%: bad cases may be understated)"
        if any(c.hits90 / c.n > HIT_RATE for c in own)
        else ""
    )
    return f"1-in-10 figure exceeded before 2000: {rates}{flag}"


# ---- report


def _p(v: float) -> str:
    if math.isnan(v):
        return "-"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _pct(v: float) -> str:
    return f"{v:.1%}"


def rejected(tests: pd.DataFrame) -> str:
    """Return the rejected tests of a `holm_table`, one per clause, or "none"."""
    t = tests[tests["rejects"]]
    rows = zip(t["series"], t["horizon"], t["test"], t["p_holm"].to_numpy("float64"), strict=True)
    return "; ".join(f"{s} {h} {name} (Holm p {_p(float(p))})" for s, h, name, p in rows) or "none"


def cell_table(cs: Sequence[Cell], names: Mapping[str, str]) -> list[str]:
    """Return the Markdown coverage table of `cs`, series in the order of `names`."""
    lines = [
        "| Series | Horizon | Origins | First - last | Hits > 90th | Rate (95% interval) "
        "| Kupiec p | Christoffersen p | Cond. coverage p | Hits > 95th | Kupiec p (95th) "
        "| Mean pinball |",
        "|---|" + "---|" * 11,
    ]
    order = {h: i for i, h in enumerate(HORIZON_MONTHS)}
    for c in sorted(cs, key=lambda c: (list(names).index(c.series), order[c.horizon])):
        lo, hi = c.rate90_ci
        lines.append(
            f"| {c.series} | {c.horizon} | {c.n} | {c.first:%Y-%m} - {c.last:%Y-%m} | {c.hits90} "
            f"| {c.hits90 / c.n:.1%} ({lo:.1%} - {hi:.1%}) | {_p(c.p_pof)} | {_p(c.p_ind)} "
            f"| {_p(c.p_cc)} | {c.hits95} ({c.hits95 / c.n:.1%}) | {_p(c.p_pof95)} "
            f"| {c.pinball * 100:.2f} |"
        )
    return lines


def build_report(
    frame: pd.DataFrame,
    names: Mapping[str, str],
    deciding: Sequence[str],
    notes: Sequence[str],
    generated_at: datetime,
    snapshot: str,
    market_cache: str,
) -> str:
    """Return `reports/phase3c_gate.md`."""
    v = verdict(frame, deciding)
    versions = ", ".join(
        f"{k} {x}" for k, x in library_versions(("numpy", "pandas", "scipy", "duckdb")).items()
    )
    eng_cells = cells(frame, ENGINE)
    vol_cells = {(c.series, c.horizon): c for c in cells(frame, VOL)}
    fail_text = rejected(v.engine_tests)
    lines = [
        "# Phase-3c-i gate report (phase 3c-i step 5)",
        "",
        "Generated by `uv run sd phase3c-gate`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; code `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Correction Risk (conditioned variant) from the market score cache of `{market_cache}`",
        f"- Libraries: {versions}",
        "- Training data only: nothing after 1999-12-31 is read.",
        "",
        "## Result",
        "",
        f"- **Gate (§13): {'met' if v.engine_met else 'not met'}.** The unconditioned engine's "
        "90th-percentile worst-drawdown forecast is exceeded at a rate consistent with 10% "
        "and independently over time, in "
        f"{int((~v.engine_tests['rejects']).sum())} of {len(v.engine_tests)} tests "
        f"(Kupiec and Christoffersen, {len(deciding)} portfolios x {len(HORIZON_MONTHS)} "
        f"horizons, Holm-adjusted, {GATE_ALPHA:.0%}). Rejected: {fail_text}.",
        "- **Conditioned variant: "
        + ("replaces the unconditioned engine" if v.cond_replaces else "not adopted; logged")
        + f".** Coverage rule {'met' if v.cond_coverage_met else 'not met'} "
        f"({int(v.cond_tests['rejects'].sum()) if len(v.cond_tests) else '-'} of "
        f"{len(v.cond_tests)} tests rejected); lower pinball loss than the unconditioned engine "
        f"with one-sided DM p < {COND_P:.2f} in {v.cond_wins} of {len(deciding)} portfolios "
        "(3 needed).",
        "- The one-year tests have few origins (one a year) and little power: a pass there is "
        "weak evidence.",
        "",
        "## How",
        "",
        "Test design fixed before the run (`spec/decisions.md` 2026-12-08, phase 3c-i step 5). "
        "Origins: the last trading day of each month, from the first month at which the "
        "portfolio has its 3 years of standardised history (and, at 1.5x, a known bill rate "
        "for the loan) and 252 days of its own returns for the benchmark, to the last whose "
        "horizon ends by 1999-12-31 with every return known then. Per horizon only "
        "non-overlapping origins: every month (1m), March/June/September/December (3m), "
        "June/December (6m), December (1y). Forecast: the step-2 engine on the returns known "
        "at the origin, 10,000 paths, seed 20261208, nothing changed for the gate. Outcome: "
        "the worst fall below the origin close or any later high over the next 21, 63, 126 or "
        "252 trading days, with the portfolio's own monthly rebalancing and loan, from the "
        "returns known on 1999-12-31. A hit is an outcome above the forecast's 90th percentile "
        "(95th reported). Kupiec: proportion of failures against 10%; Christoffersen: "
        "first-order independence of the hits; conditional coverage (both) reported. "
        "Pinball loss: mean over the 10th, 50th and 90th percentiles, in drawdown points "
        "(x100). Volatility-scaling benchmark: the worst-drawdown quantiles of a driftless "
        "random walk of the log value with the portfolio's trailing 252-day volatility (root "
        "mean square of daily log returns), from 10,000 seeded paths.",
        "",
        "Conditioned variant (from 1970): block starts drawn with weights proportional to "
        "exp(theta x L_d), L_d = 1 when the S&P 500 closed 10%+ below day d's close within the "
        "next 12 months (only days whose 12 months had ended by the origin; the others get no "
        "weight), theta solved so the weighted share of L_d = 1 equals Correction Risk's "
        "walk-forward probability (the phase-1 gate's mapping, from the last weekly score on "
        "or before the origin); for portfolios holding bonds the weights are also multiplied "
        f"by exp(-((c_d - c_t) / {CORR_BANDWIDTH})^2 / 2), c = the {CORR_DAYS}-day "
        "stock-bond correlation (days with no correlation yet get no weight). Continuations "
        "of a block are unchanged. Pinball comparison per portfolio over every (origin, "
        "horizon) cell both forecasts have; Diebold-Mariano on each origin's summed loss "
        f"difference, Newey-West with {DM_LAGS} lags (HLN factor), pooling chosen by the owner "
        "before the run.",
        "",
        "## Unconditioned engine: coverage by portfolio and horizon",
        "",
        *cell_table(eng_cells, names),
        "",
        "## Deciding tests, Holm-adjusted",
        "",
        "| Series | Horizon | Test | p | Holm p | Rejects at 5% |",
        "|---|---|---|---|---|---|",
    ]
    t = v.engine_tests
    for s, h, name, p, ph, rej in zip(t["series"], t["horizon"], t["test"],
                                      t["p"].to_numpy("float64"), t["p_holm"].to_numpy("float64"),
                                      t["rejects"], strict=True):  # fmt: skip
        lines.append(f"| {s} | {h} | {name} | {_p(float(p))} | {_p(float(ph))} "
                     f"| {'**yes**' if rej else 'no'} |")  # fmt: skip
    lines += [
        "",
        "## Against the volatility-scaling benchmark (reported)",
        "",
        "Mean pinball loss x100 (lower is better), and the benchmark's own 90th-percentile "
        "hit rate.",
        "",
        "| Series | Horizon | Engine | Vol scaling | Vol-scaling hits > 90th |",
        "|---|---|---|---|---|",
    ]
    for c in eng_cells:
        b = vol_cells[(c.series, c.horizon)]
        lines.append(f"| {c.series} | {c.horizon} | {c.pinball * 100:.2f} "
                     f"| {b.pinball * 100:.2f} | {b.hits90 / b.n:.1%} |")  # fmt: skip
    lines += ["", "Pooled over horizons per series (DM as for the conditioned variant):", "",
              "| Series | Engine minus vol scaling, x100 | p (engine lower) | Origins |",
              "|---|---|---|---|"]  # fmt: skip
    for s in names:
        d, p, n = pooled_dm(frame, s, ENGINE, VOL)
        lines.append(f"| {s} | {d * 100:+.3f} | {_p(p)} | {n} |")
    if len(v.cond_tests):
        lines += [
            "",
            "## Conditioned variant (from 1970)",
            "",
            *cell_table(cells(frame, COND), names),
            "",
            "Deciding coverage tests, Holm-adjusted across its own "
            f"{len(v.cond_tests)}: rejected " + rejected(v.cond_tests) + ".",
            "",
            "| Portfolio | Conditioned minus unconditioned, x100 | p (conditioned lower) "
            "| Origins | Wins |",
            "|---|---|---|---|---|",
        ]
        for s, (d, p, n) in v.cond_beats.items():
            win = d < 0 and p < COND_P
            lines.append(f"| {s} | {d * 100:+.3f} | {_p(p)} | {n} | {'**yes**' if win else 'no'} |")
    lines += ["", "## Series", ""]
    lines += [f"- `{k}`: {n}" + ("" if k in deciding else " (reported, not deciding)")
              for k, n in names.items()]  # fmt: skip
    if notes:
        lines += ["", "## Skipped", ""] + [f"- {n}" for n in notes]
    lines += [
        "",
        "## Caveats",
        "",
        "- Proxies (`spec/decisions.md` 2026-12-08): the Nasdaq Composite is price only; the "
        "10-year bond is a par bond on the Fed's fitted curve; the loan rate is the bill plus "
        "1.5 points, an assumption.",
        "- Outcomes overlap the history later origins learn from; that is the walk-forward "
        "design, not look-ahead: each forecast uses only returns known at its origin.",
        "- Information only. Not investment advice.",
        "",
    ]
    return "\n".join(lines)
