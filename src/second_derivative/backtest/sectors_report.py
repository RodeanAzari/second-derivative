"""Generate `reports/sectors_v1.md`: sector thresholds, declines and base rates (CLAUDE.md §13
phase 3b step 1). Pure function of its inputs; the CLI reads the French files through `asof`.

Everything is cut at `TRAINING_END` before any calculation, so no label or statistic sees the
holdout (CLAUDE.md §2 rule 3). Labels whose window reaches past it are unknown, not zero.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from second_derivative.analog.events import Decline, declines_from_highs
from second_derivative.backtest.events_v1_report import TRAINING_END, grid_of
from second_derivative.backtest.labels import bottoming_label, drawdown_episodes, rebound_label
from second_derivative.provenance import git_hash, library_versions
from second_derivative.sectors.labels import (
    annual_vol,
    drop_label,
    recession_drawdowns,
    relative_label,
    sector_threshold,
)
from second_derivative.sectors.registry import SectorConfig

VOL_START = pd.Timestamp("1950-01-01")  # owner, 2026-12-01
VOL_END = TRAINING_END
HORIZONS = (1, 3, 6, 12)
WINDOWS = (("from start", None), ("1950-1999", pd.Timestamp("1950-01-01")))


@dataclass(frozen=True)
class Inputs:
    """Daily total-return index levels per sector id and for the French market; S&P 500 price
    closes (the §9b volatility reference); FRED USREC. Any span is accepted: it is cut here."""

    sectors: Sequence[SectorConfig]
    levels: Mapping[str, pd.Series]
    market: pd.Series
    spx: pd.Series
    usrec: pd.Series
    generated_at: datetime
    snapshot: str


@dataclass(frozen=True)
class SectorSummary:
    """One sector's step-1 facts. Rates are shares of weekly grid dates with a known label."""

    cfg: SectorConfig
    start: pd.Timestamp
    vol: float
    threshold_spx: float  # T_s with the S&P 500 as reference (spec/09b as written)
    threshold_mkt: float  # T_s with the French total market as reference
    declines: list[Decline]  # declines of T_s/2+ (the spx-reference T_s)
    rates: dict[tuple[str, str, int], float]  # (window, "T_s"|"10%", months) -> base rate
    relative_rate: dict[str, float]  # window -> 12-month Relative Risk base rate
    episodes: int  # drawdown episodes of T_s+ with a settled low
    bottoming_rate: float  # Bottoming label share inside episodes
    rebound_rate: float
    recessions: pd.Series  # drawdown per NBER recession covered


def _cut(series: pd.Series) -> pd.Series:
    s = series.loc[:TRAINING_END]
    s.index = pd.DatetimeIndex(s.index).as_unit("s")
    return s


def _weekly_rate(label: pd.Series, grid: pd.DatetimeIndex, start: pd.Timestamp | None) -> float:
    weekly = label.reindex(grid)
    if start is not None:
        weekly = weekly.loc[start:]
    known = weekly.dropna()
    return float(known.mean()) if len(known) else float("nan")


def summarise(inputs: Inputs) -> list[SectorSummary]:
    """Return the step-1 facts for every sector, from data up to `TRAINING_END` only."""
    spx, market = _cut(inputs.spx), _cut(inputs.market)
    usrec = inputs.usrec.loc[:TRAINING_END]
    vol_spx = annual_vol(spx, VOL_START, VOL_END)
    vol_mkt = annual_vol(market, VOL_START, VOL_END)
    out: list[SectorSummary] = []
    for cfg in inputs.sectors:
        lv = _cut(inputs.levels[cfg.id])
        vol = annual_vol(lv, VOL_START, VOL_END)
        t_s = sector_threshold(vol, vol_spx)
        grid = grid_of(lv)
        rates: dict[tuple[str, str, int], float] = {}
        relative: dict[str, float] = {}
        rel = relative_label(lv, market, 12)
        for wname, wstart in WINDOWS:
            for h in HORIZONS:
                rates[(wname, "T_s", h)] = _weekly_rate(drop_label(lv, t_s, h), grid, wstart)
                rates[(wname, "10%", h)] = _weekly_rate(drop_label(lv, 0.10, h), grid, wstart)
            relative[wname] = _weekly_rate(rel, grid, wstart)
        bottom, rebound = bottoming_label(lv, t_s), rebound_label(lv, t_s)
        out.append(
            SectorSummary(
                cfg=cfg, start=lv.index[0], vol=vol,
                threshold_spx=t_s, threshold_mkt=sector_threshold(vol, vol_mkt),
                declines=declines_from_highs(lv, min_depth=t_s / 2),
                rates=rates, relative_rate=relative,
                episodes=len(drawdown_episodes(lv, t_s)),
                bottoming_rate=_weekly_rate(bottom, grid, None),
                rebound_rate=_weekly_rate(rebound, grid, None),
                recessions=recession_drawdowns(lv, usrec),
            )
        )  # fmt: skip
    return out


def _pct(x: float, digits: int = 1) -> str:
    return "—" if np.isnan(x) else f"{100 * x:.{digits}f}%"


def thresholds_config(inputs: Inputs, rows: Sequence[SectorSummary]) -> dict[str, object]:
    """Return the content of `config/sector_labels.yaml`: T_s per sector with the S&P 500 as the
    volatility reference (owner, 2026-12-01)."""
    return {
        "frozen": True,
        "decided": "2026-12-01",
        "source": "reports/sectors_v1.md",
        "rule": "T_s = 10% x sector vol / S&P 500 vol (annualised daily log changes, "
        "1950-1999; sector total return from the French 49 industries, S&P 500 price closes), "
        "rounded to the nearest 5%, at least 10%, at most 30% (spec/09b)",
        "vol_spx": round(annual_vol(_cut(inputs.spx), VOL_START, VOL_END), 6),
        "sectors": {
            r.cfg.id: {
                "threshold": round(r.threshold_spx, 2),
                "vol": round(r.vol, 6),
                "from": f"{r.start:%Y-%m}",
            }
            for r in rows
        },
    }


def build_report(inputs: Inputs, rows: Sequence[SectorSummary] | None = None) -> str:
    """Return `reports/sectors_v1.md` as Markdown (`rows` from `summarise`, computed if None)."""
    rows = summarise(inputs) if rows is None else rows
    spx, market = _cut(inputs.spx), _cut(inputs.market)
    vol_spx = annual_vol(spx, VOL_START, VOL_END)
    vol_mkt = annual_vol(market, VOL_START, VOL_END)
    versions = ", ".join(f"{k} {v}" for k, v in library_versions().items())
    differ = [r.cfg.id for r in rows if abs(r.threshold_spx - r.threshold_mkt) > 1e-9]
    mkt_rec = recession_drawdowns(market, inputs.usrec.loc[:TRAINING_END])
    lines = [
        "# Sector thresholds, declines and base rates v1 (phase 3b step 1)",
        "",
        "Generated by `uv run sd sectors`. Do not edit by hand.",
        "",
        f"- Generated: {inputs.generated_at:%Y-%m-%d %H:%M %Z}",
        f"- Code: `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {inputs.snapshot}",
        f"- Libraries: {versions}",
        f"- Everything is cut at {TRAINING_END.date()} before any calculation: the holdout "
        "is not opened. A label whose window reaches past that date is unknown, not zero.",
        "- History: Ken French 49 industries, daily value-weighted total returns, used for "
        "internal research only (owner, 2026-12-01). A sector is the value-weighted mix of its "
        "industries (weights = firms x average firm size, the market cap at the end of the "
        "previous month), held through each month; an industry joins from its first month with "
        "10+ firms.",
        "",
        "## Thresholds T_s (frozen in `config/sector_labels.yaml`, S&P 500 reference)",
        "",
        "T_s = 10% x sector volatility / reference volatility, rounded to the nearest 5%, at "
        "least 10%, at most 30% (spec/09b); annualised volatility of daily log changes, "
        f"{VOL_START.date()} to {VOL_END.date()} (owner, 2026-12-01). spec/09b names the S&P 500 "
        f"as the reference ({_pct(vol_spx, 2)}, price closes). The French total market "
        f"({_pct(vol_mkt, 2)}, total return) is the like-for-like reference: built from the same "
        "CRSP data as the sectors, with the same damping of daily volatility by thinly traded "
        "stocks. The two give different thresholds for: "
        + (", ".join(f"`{d}`" for d in differ) if differ else "no sector")
        + ".",
        "",
        "| Sector | Industries | From | Volatility | vs S&P 500 | T_s (S&P 500) | T_s (French "
        "market) | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        status = "experimental, not tested" if r.cfg.experimental else "tested"
        lines.append(
            f"| `{r.cfg.id}` {r.cfg.name} | {' + '.join(r.cfg.industries)} | "
            f"{r.start:%Y-%m} | {_pct(r.vol)} | {r.vol / vol_spx:.2f} | "
            f"{_pct(r.threshold_spx, 0)} | {_pct(r.threshold_mkt, 0)} | {status} |"
        )
    lines += [
        "",
        "The owner chose the S&P 500 reference (2026-12-01), as spec/09b is written; the "
        "French-market column is shown for comparison only. Everything below uses it.",
        "",
        "## Base rates",
        "",
        "Share of weekly dates, before 2000, on which the sector went on to close at least T_s "
        "(or 10%) below that week's close within 1, 3, 6 or 12 months. Relative Risk: the "
        "sector's 12-month total return trailed the French market's by 10+ percentage points.",
        "",
    ]
    for wname, _ in WINDOWS:
        lines += [
            f"### {wname}",
            "",
            "| Sector | T_s | T_s 1m | 3m | 6m | 12m | 10% 1m | 3m | 6m | 12m | Relative 12m |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            cells = [_pct(r.rates[(wname, "T_s", h)]) for h in HORIZONS]
            cells += [_pct(r.rates[(wname, "10%", h)]) for h in HORIZONS]
            lines.append(
                f"| `{r.cfg.id}` | {_pct(r.threshold_spx, 0)} | {' | '.join(cells)} | "
                f"{_pct(r.relative_rate[wname])} |"
            )
        lines.append("")
    lines += [
        "## Declines, episodes and recession sensitivity",
        "",
        "Declines: from a running high to the lowest close before the high is regained "
        "(spec/09). Episodes: drawdowns of T_s+ with a settled low, on whose weeks Bottoming "
        "and Rebound are labelled (§10 definitions with T_s in place of 10%). Recession "
        "sensitivity: median of the deepest fall inside each NBER recession the sector's "
        f"history covers before 2000 (French market: {_pct(float(mkt_rec.median()))} over "
        f"{len(mkt_rec)} recessions).",
        "",
        "| Sector | Declines T_s/2+ | of them T_s+ | Episodes | Bottoming share | Rebound share "
        "| Recessions | Median recession drawdown |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        deep = sum(d.depth >= r.threshold_spx - 1e-12 for d in r.declines)
        lines.append(
            f"| `{r.cfg.id}` | {len(r.declines)} | {deep} | {r.episodes} | "
            f"{_pct(r.bottoming_rate)} | {_pct(r.rebound_rate)} | {len(r.recessions)} | "
            f"{_pct(float(r.recessions.median()) if len(r.recessions) else float('nan'))} |"
        )
    lines += ["", "## Every decline of T_s/2 or more, per sector", ""]
    for r in rows:
        lines += [
            f"### `{r.cfg.id}` {r.cfg.name} (T_s {_pct(r.threshold_spx, 0)})",
            "",
            *([f"Note: {r.cfg.note}", ""] if r.cfg.note else []),
            "| Peak | Trough | Recovery | Depth |",
            "|---|---|---|---|",
        ]
        for d in r.declines:
            rec = f"{d.recovery:%Y-%m-%d}" if d.recovery is not None else "not by 1999"
            lines.append(f"| {d.peak:%Y-%m-%d} | {d.trough:%Y-%m-%d} | {rec} | {_pct(d.depth)} |")
        lines.append("")
    return "\n".join(lines)
