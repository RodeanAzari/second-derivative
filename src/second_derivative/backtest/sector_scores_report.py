"""Sector scores on the training weeks (spec/09b; phase 3b step 5): data in, report out.

Builds each tested sector's six scores (`sectors.scores`) on the sector grid (weekly, 1926-07 to
1999) from the cached market composites (`uv run sd readouts`) and the sector features
(`backtest.sector_features`, as the sector scorecards read them), and the consistency check of
spec/09b: the market-cap-weighted average of the sectors' Correction Risk against the market's
(a warning, not a constraint). Writes `reports/sector_scores_v1.md`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from second_derivative.backtest.scorecards_report import SCORE_NAMES
from second_derivative.errors import DataError
from second_derivative.indicators.schema import IndicatorSpec, SectorScore
from second_derivative.provenance import git_hash, library_versions
from second_derivative.scores.config import CategoryTable
from second_derivative.sectors import scores as ss
from second_derivative.sectors.registry import SectorConfig

SCORES: tuple[SectorScore, ...] = (
    "sector_correction_risk", "sector_relative_risk", "sector_bottoming", "sector_rebound",
    "sector_relative_opportunity", "sector_long_run_opportunity",
)  # fmt: skip
GAP_POINTS = 25.0  # consistency check: a week whose gap exceeds this is listed for review
Feature = tuple[pd.Series, pd.Series, str] | str


def inputs(
    sector: SectorConfig,
    score: SectorScore,
    cfg: ss.SectorScoresConfig,
    specs: Mapping[str, IndicatorSpec],
    market: pd.DataFrame,
    table: CategoryTable,
    feats: Mapping[tuple[str, str], Feature],
    dates: pd.DatetimeIndex,
) -> tuple[ss.Design, pd.DataFrame]:
    """Return the score's design and its weekly inputs on `dates`: the market composite's
    category scores (NaN before the cache starts) and each available member's percentile."""
    source = ss.MARKET_SOURCE[score]
    mk = ss.market_inputs(market, source)
    extra = mk.index.difference(dates)
    if len(extra):
        raise DataError(f"market cache weeks off the sector grid, e.g. {extra[0].date()}")
    cats = [c.removeprefix("market:") for c in mk.columns]
    available = [i for i in cfg.members[score] if isinstance(feats.get((i, sector.id)), tuple)]
    d = ss.design(sector, score, cfg, specs, cats, table.weights(source), available)
    cols: dict[str, pd.Series] = {}
    for m in d.members:
        if m.id.startswith("market:"):
            cols[m.id] = mk[m.id].reindex(dates)
        else:
            f = feats[(m.id, sector.id)]
            assert isinstance(f, tuple)  # noqa: S101  # filtered by `available` above
            pct = f[1].copy()
            pct.index = pd.DatetimeIndex(pct.index).as_unit("s")
            cols[m.id] = pct.reindex(dates)
    frame = pd.DataFrame(cols, index=dates).astype("float64")
    return d, frame


@dataclass(frozen=True)
class Consistency:
    """Sector Correction Risk, market-cap weighted, against market Correction Risk (both 0-100
    percentiles) on the weeks both are published."""

    weeks: int
    corr: float
    mean_abs_gap: float
    share_large: float
    largest: tuple[tuple[pd.Timestamp, float, float], ...]  # (week, weighted sectors, market)


def consistency(
    sector_scores: pd.DataFrame, shares: pd.DataFrame, market_score: pd.Series
) -> Consistency:
    """Return the check of spec/09b. `sector_scores`: weekly published Sector Correction Risk,
    one column per sector; `shares`: each sector's share of the market's value at each month
    start (carried to the weeks of that month); weights renormalised over the sectors published
    that week (sectors overlap and do not cover the whole market)."""
    w = shares.reindex(sector_scores.index, method="ffill")[sector_scores.columns]
    w = w.where(sector_scores.notna())
    avg = (sector_scores * w).sum(axis=1, min_count=1) / w.sum(axis=1, min_count=1)
    both = pd.concat([avg.rename("sectors"), market_score.rename("market")], axis=1).dropna()
    if len(both) < 2:
        raise DataError("too few weeks with both the sectors and the market published")
    gap = both["sectors"] - both["market"]
    top = gap.abs().sort_values(ascending=False).index[:10]
    return Consistency(
        weeks=len(both),
        corr=float(both["sectors"].corr(both["market"])),
        mean_abs_gap=float(gap.abs().mean()),
        share_large=float((gap.abs() > GAP_POINTS).mean()),
        largest=tuple(
            (t, float(both.loc[t, "sectors"]), float(both.loc[t, "market"])) for t in sorted(top)
        ),
    )


def _first(s: pd.Series) -> str:
    ok = s.dropna()
    return f"{ok.index[0]:%Y-%m}" if len(ok) else "never"


def _num(v: float, d: int = 0) -> str:
    return "n/a" if np.isnan(v) else f"{v:.{d}f}"


def build_report(
    runs: Mapping[tuple[str, str], ss.SectorRun],
    check: Consistency,
    sectors: Sequence[SectorConfig],
    checks: Sequence[str],
    generated_at: datetime,
    snapshot: str,
    market_cache: str,
) -> str:
    """Return `reports/sector_scores_v1.md`."""
    versions = ", ".join(
        f"{k} {v}" for k, v in library_versions(("numpy", "pandas", "duckdb")).items()
    )
    tested = [c for c in sectors if not c.experimental]
    lines = [
        "# Sector scores v1 (phase 3b step 5)",
        "",
        "Generated by `uv run sd sector-scores`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}",
        f"- Code: `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot}",
        f"- Market composites read from the cache of commit `{market_cache}`",
        f"- Libraries: {versions}",
        "- Weekly, 1926-07 to 1999: nothing after 1999 is computed. Ken French industry data, "
        "internal research only (owner, 2026-12-01).",
        "",
        "## What a sector score is",
        "",
        "Percentile display, as the market scores (owner, 2026-12-01): no sector indicator passed "
        "its tier hurdle (`reports/sector_scorecards_v1.md`, `_v2.md`), so nothing is calibrated "
        "and no score is a probability. Each score is a composite of three layers with prior "
        "weights 40/30/30 (spec/09b): the market category scores with this sector's fixed signs "
        "(`market_exposures`, pre-registered 2026-12-08), the generic sector indicators and the "
        "sector-specific ones that were tested for the score (`config/sector_scores.yaml`), "
        "averaged within category first. It is shown as the expanding percentile of its own "
        "published history once 260 weeks exist. Coverage is the share of prior weight present "
        "and fresh (§5): below 50% the score is not published; a layer with no member for the "
        "score (no sector-specific indicator tests Relative Risk, Bottoming, Rebound or the "
        "Opportunity scores) counts as missing, so those scores never exceed 70%. The market "
        "composites start in 1950, so before then only the sector layers count.",
        "",
        "## Checks",
        "",
        *[f"- {c}: pass" for c in checks],
        "",
        "## Coverage by sector and score",
        "",
        "Each cell: first published month / mean coverage of the published weeks (%) / inputs "
        "(market categories + sector indicators).",
        "",
        "| Sector | " + " | ".join(SCORE_NAMES[s] for s in SCORES) + " |",
        "|---|" + "---|" * len(SCORES),
    ]
    for c in tested:
        cells = []
        for s in SCORES:
            r = runs[(c.id, s)]
            cov = r.comp.coverage.where(r.comp.raw.notna())
            n_mk = sum(m.id.startswith("market:") for m in r.members)
            cells.append(
                f"{_first(r.published)} / {_num(100 * float(cov.mean()))} / "
                f"{n_mk}+{len(r.members) - n_mk}"
            )
        lines.append(f"| {c.name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Not scored (listed, not tested): {', '.join(c.name for c in sectors if c.experimental)}.",
        "",
        "## Consistency with market Correction Risk (spec/09b; a warning, not a constraint)",
        "",
        "The sectors' Correction Risk, weighted by each sector's share of the market's value "
        "(French industries, previous month end; renormalised over the sectors published that "
        "week), against market Correction Risk. Both are percentiles of their own history, so "
        "they should move together, not match. Sector Correction Risk is measured at each "
        "sector's own threshold T_s, not at 10%.",
        "",
        f"- Weeks with both published: {check.weeks}",
        f"- Correlation: {check.corr:.2f}",
        f"- Mean absolute gap: {check.mean_abs_gap:.1f} points; weeks with a gap above "
        f"{GAP_POINTS:.0f} points: {100 * check.share_large:.1f}%",
        "",
        "Largest gaps, for review:",
        "",
        "| Week | Sectors (weighted) | Market | Gap |",
        "|---|---|---|---|",
    ]
    for t, a, m in check.largest:
        lines.append(f"| {t:%Y-%m-%d} | {a:.1f} | {m:.1f} | {a - m:+.1f} |")
    lines.append("")
    return "\n".join(lines)
