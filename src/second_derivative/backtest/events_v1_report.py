"""Generate `reports/events_v1.md`: the event library v1 (CLAUDE.md §13 phase 3 step 1).

Pure function of the inputs it is given; the CLI reads prices through `asof` and the weekly
scores from the cache that `sd readouts` writes.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from second_derivative.analog.library import (
    NEAR_MISS_WEEKS,
    SCORES,
    WEEKS_AFTER_TROUGH,
    WEEKS_BEFORE_PEAK,
    Episode,
    EpisodeTags,
    IndexId,
    WarningRun,
    build_episodes,
    tag_names,
    warning_runs,
    weekly_history,
)
from second_derivative.backtest.labels import CORRECTION, drawdown_label
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.provenance import git_hash, library_versions

TRAINING_END = pd.Timestamp("1999-12-31")
# Legs are tagged from 1950, where the score history starts (spec/decisions.md 2026-11-27).
TAG_LEGS_FROM = pd.Timestamp("1950-01-01")
INDEX_NAMES: dict[IndexId, str] = {"spx": "S&P 500", "ixic": "Nasdaq Composite"}


@dataclass(frozen=True)
class Inputs:
    """What the report needs. `scores` holds the cached weekly scores (columns as
    `library.read_score_cache` returns them); `cache` names the folder they came from."""

    spx: pd.Series
    ndx: pd.Series
    usrec: pd.Series
    scores: pd.DataFrame
    cache: str
    tags: Mapping[str, EpisodeTags]
    fragile_cutoff_pct: float
    as_of: date
    generated_at: datetime
    snapshot: str


def library(inputs: Inputs) -> list[Episode]:
    """Return the S&P 500 then the Nasdaq Composite episodes and legs."""
    return build_episodes("spx", inputs.spx, inputs.usrec) + build_episodes(
        "ixic", inputs.ndx, inputs.usrec
    )


def grid_of(closes: pd.Series) -> pd.DatetimeIndex:
    """Return the weekly grid over the closes' dates."""
    first, last = closes.index[0].date(), closes.index[-1].date()
    return pd.DatetimeIndex(weekly_grid(first, last)).as_unit("s")


def near_misses(inputs: Inputs) -> list[WarningRun]:
    """Return the Correction Risk warning runs (score at or above the frozen fragile cut-off for
    `NEAR_MISS_WEEKS`+ weeks) with their outcome against the 12-month Correction Risk label."""
    label = drawdown_label(inputs.spx, inputs.ndx, CORRECTION, 12)
    label.index = pd.DatetimeIndex(label.index).as_unit("s")
    score = inputs.scores["correction_risk"]
    return warning_runs(score, label.reindex(score.index), inputs.fragile_cutoff_pct)


def _weeks(grid: pd.DatetimeIndex, a: pd.Timestamp, b: pd.Timestamp | None) -> str:
    if b is None:
        return "—"
    return str(int(grid.searchsorted(b)) - int(grid.searchsorted(a)))


def _fmt(x: float) -> str:
    return "—" if pd.isna(x) else f"{x:.0f}"


def _rows(eps: Sequence[Episode], inputs: Inputs, grid: pd.DatetimeIndex) -> list[str]:
    rows = [
        "| Id | Peak | Trough | Recovery | Depth | Tier | Weeks to trough | Weeks to recovery "
        "| Recession | Tags | Weeks with CRS history | CRS 52w before / at peak / at trough |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in eps:
        d = e.decline
        h = weekly_history(e, grid, inputs.scores)
        crs = h["correction_risk"]
        at = crs.groupby(h["weeks_from_peak"]).first()
        trough_val = crs[h["weeks_from_trough"] == 0]
        rec = "not yet" if d.recovery is None else f"{d.recovery.date()}"
        tags = ", ".join(tag_names(e, inputs.tags)) or "—"
        rows.append(
            f"| `{e.id}` | {d.peak.date()} | {d.trough.date()} | {rec} | {d.depth:.1%} "
            f"| {d.tier} | {_weeks(grid, d.peak, d.trough)} | {_weeks(grid, d.trough, d.recovery)} "
            f"| {'yes' if e.recession else 'no'} | {tags} "
            f"| {int(crs.notna().sum())} of {len(crs)} "
            f"| {_fmt(at.get(-52, float('nan')))} / {_fmt(at.get(0, float('nan')))} "
            f"/ {_fmt(trough_val.iloc[0] if len(trough_val) else float('nan'))} |"
        )
    return rows


def _counts(eps: Sequence[Episode]) -> list[str]:
    rows = ["| Index | Kind | Pullback | Correction | Bear | Of which peak before 2000 |",
            "|---|---|---|---|---|---|"]  # fmt: skip
    for index in ("spx", "ixic"):
        for kind in ("episode", "leg"):
            sel = [e for e in eps if e.index == index and e.kind == kind]
            tiers = ("pullback", "correction", "bear")
            n = {t: sum(e.decline.tier == t for e in sel) for t in tiers}
            pre = sum(e.decline.peak <= TRAINING_END for e in sel)
            rows.append(
                f"| {INDEX_NAMES[index]} | {kind} | {n['pullback']} | {n['correction']} "
                f"| {n['bear']} | {pre} |"
            )
    return rows


def _tag_rows(eps: Sequence[Episode], inputs: Inputs) -> list[str]:
    rows = ["| Episode | Tag | Why | Source |", "|---|---|---|---|"]
    for e in eps:
        entry = inputs.tags.get(e.id)
        if entry is None:
            continue
        if not entry.tags:
            rows.append(f"| `{e.id}` | — | {entry.note or 'no documented trigger found'} | — |")
        for t in entry.tags:
            title = t.source_title.replace("|", "/")
            rows.append(f"| `{e.id}` | {t.tag} | {t.note} | [{title}]({t.source_url}) |")
    return rows


def _tag_summary(eps: Sequence[Episode], inputs: Inputs) -> list[str]:
    big = [e for e in eps if e.index == "spx" and e.decline.depth >= 0.10 - 1e-12]
    counts: dict[str, int] = {}
    for e in big:
        for t in tag_names(e, inputs.tags):
            counts[t] = counts.get(t, 0) + 1
    in_scope = [e for e in big if e.kind == "episode" or e.decline.peak >= TAG_LEGS_FROM]
    missing = [e.id for e in in_scope if e.id not in inputs.tags and e.decline.recovery is not None]
    early = len(big) - len(in_scope)
    open_ = [e.id for e in big if e.decline.recovery is None]
    lines = [
        f"S&P 500 declines of 10%+ (episodes and legs): {len(big)}. Tag counts: "
        + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none")
        + ".",
        "",
        f"Legs before {TAG_LEGS_FROM.year}, not tagged by design: {early}. Other 10%+ declines "
        f"without an entry in `config/episode_tags.yaml`: "
        f"{', '.join(f'`{m}`' for m in missing) or 'none'}.",
    ]
    if open_:
        lines += ["", f"Not tagged because still open (no recovery yet): "
                      f"{', '.join(f'`{m}`' for m in open_)}."]  # fmt: skip
    return lines


def _near_miss_rows(runs: Sequence[WarningRun]) -> list[str]:
    rows = ["| Start | End | Weeks | Highest score | Outcome |", "|---|---|---|---|---|"]
    names = {"near_miss": "near miss", "followed": "10% decline followed", "open": "label open"}
    for r in runs:
        rows.append(
            f"| {r.start.date()} | {r.end.date()} | {r.weeks} | {r.peak_score:.0f} "
            f"| {names[r.outcome]} |"
        )
    return rows


def _first_weeks(scores: pd.DataFrame) -> str:
    parts = []
    for s in SCORES:
        valid = pd.DatetimeIndex(scores[s].dropna().index)
        span = "none" if valid.empty else f"{valid[0].date()} to {valid[-1].date()}"
        parts.append(f"{s} {span}")
    return "; ".join(parts)


def build_report(inputs: Inputs) -> str:
    """Return `reports/events_v1.md` as Markdown."""
    eps = library(inputs)
    grid_spx, grid_ndx = grid_of(inputs.spx), grid_of(inputs.ndx)
    runs = near_misses(inputs)
    tallies = {k: sum(r.outcome == k for r in runs) for k in ("near_miss", "followed", "open")}
    cats = sorted({c.split(".", 1)[1] for c in inputs.scores.columns if "." in c})
    versions = ", ".join(f"{k} {v}" for k, v in library_versions().items())
    sections: list[str] = []
    grids: tuple[tuple[IndexId, pd.DatetimeIndex], ...] = (("spx", grid_spx), ("ixic", grid_ndx))
    for index, grid in grids:
        for kind, title in (("episode", "primary episodes, 5%+"), ("leg", "zigzag legs")):
            sel = [e for e in eps if e.index == index and e.kind == kind]
            sections += [f"## {INDEX_NAMES[index]} {title}", "", *_rows(sel, inputs, grid), ""]
    lines = [
        "# Event library v1 (phase 3 step 1)",
        "",
        "Generated by `uv run sd report events-v1`. Do not edit by hand.",
        "",
        f"- Generated: {inputs.generated_at:%Y-%m-%d %H:%M %Z}; data as of {inputs.as_of}",
        f"- Code: `{git_hash()}`",
        f"- Weekly scores from the cache `{inputs.cache}` (written by `sd readouts`)",
        f"- Data snapshot (latest ingestion, UTC): {inputs.snapshot}",
        f"- Libraries: {versions}",
        f"- S&P 500 (`yahoo:^GSPC:close`): {inputs.spx.index[0].date()} to "
        f"{inputs.spx.index[-1].date()}; Nasdaq Composite (`yahoo:^IXIC:close`): "
        f"{inputs.ndx.index[0].date()} to {inputs.ndx.index[-1].date()}; NBER "
        f"(`fred:USREC`) to {inputs.usrec.index[-1].date()}",
        "",
        "## Definitions",
        "",
        "- **Primary episode** (spec/09): from a close that is a new high for the index to the "
        "lowest close before it closes at or above that high again; 5% or deeper. Tiers: "
        "pullback 5-10%, correction 10-20%, bear 20%+.",
        "- **Leg:** a down leg of the 10% zigzag (turns on a 10% move in closes) that is not "
        "itself a primary episode. Its recovery is the first close back at the leg's high.",
        "- **Weeks** count weekly-grid dates (last NYSE session of each week); a date's week is "
        "the first grid date on or after it.",
        "- **Recession:** an NBER recession month (`USREC` = 1) lies between the peak's month "
        "and the trough. It is also the `recession` trigger tag; no one enters it by hand.",
        "- **Trigger tags** (rate_shock, credit, oil, theme_bubble, exogenous_shock, policy): "
        "judgment entered with hindsight in `config/episode_tags.yaml`, one cited source each, "
        "for S&P 500 declines of 10%+ (primary episodes since 1928, legs since 1950). They are "
        "labels, never model inputs (owner, 2026-12-31); most sources were read only in search "
        "results. `oil` means a price spike, never a fall. Pullbacks, pre-1950 legs and "
        "Nasdaq-only declines are not tagged.",
        f"- **Weekly history:** from {WEEKS_BEFORE_PEAK} weeks before the peak's week to "
        f"{WEEKS_AFTER_TROUGH} weeks after the trough's week, the published score of "
        f"{', '.join(SCORES)} and each score's category scores ({', '.join(cats)}), as known "
        "each week. The cache covers the pre-2000 training grid only: "
        f"{_first_weeks(inputs.scores)}. Episodes outside it have no history until phase 4 "
        "opens the holdout. The table shows how many weeks of each window have a Correction "
        "Risk score, and that score 52 weeks before the peak, at the peak and at the trough.",
        f"- **Near miss:** Correction Risk at or above the frozen fragile cut-off "
        f"({inputs.fragile_cutoff_pct:.0f}th percentile, `config/scores.yaml`) for "
        f"{NEAR_MISS_WEEKS}+ consecutive weeks, and no week of that run followed by a "
        "Correction Risk event within 12 months (S&P 500 10% or Nasdaq 15% below that week's "
        "close; its 12-month label is 0 on every week of the run). Runs where at least one week "
        "was followed by such a decline are listed too, as the other outcome.",
        "- MSCI World and KOSPI: not included; no free daily history is in the store.",
        "",
        "## Counts",
        "",
        *_counts(eps),
        "",
        "## Trigger tags",
        "",
        *_tag_summary(eps, inputs),
        "",
        *_tag_rows(eps, inputs),
        "",
        "## Near misses and warning runs (Correction Risk, pre-2000 cache)",
        "",
        f"{len(runs)} runs of {NEAR_MISS_WEEKS}+ weeks: {tallies['near_miss']} near misses, "
        f"{tallies['followed']} followed by a 10% decline, {tallies['open']} with labels "
        "still open.",
        "",
        *_near_miss_rows(runs),
        "",
        *sections,
    ]
    return "\n".join(lines)
