"""Generate `reports/data_readiness.md`: the spec §11 readiness table, measured from the store."""

from collections.abc import Sequence
from datetime import date, datetime

import duckdb
import pandas as pd

from second_derivative.ingest.config import DatasetConfig
from second_derivative.ingest.health import SeriesHealth, check_series, series_ids
from second_derivative.provenance import git_hash, library_versions
from second_derivative.store.asof import stored_rows
from second_derivative.volatility.realised import load_volatility_config

# The rows of the spec §11 "MVP data readiness" table and the series that answer each one.
# A pattern ending in ":*" means every series of that dataset. An empty list: not in step 3.
READINESS_ROWS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("S&P 500 and Nasdaq daily closes", ("yahoo:^GSPC:close", "yahoo:^IXIC:close"), ""),
    (
        "Treasury yields, fed funds, oil",
        (
            "fred:T10Y3M",
            "fred:T10Y2Y",
            "fred:DGS10",
            "fred:GS10",
            "fred:TB3MS",
            "fred:DFII10",
            "fred:DFF",
            "fred:FEDFUNDS",
            "fred:DCOILWTICO",
            "fred:WTISPLC",
        ),
        "",
    ),
    (
        "CPI, claims, permits, payrolls, temp help",
        ("fred:CPIAUCSL", "fred:IC4WSA", "fred:CCSA", "fred:PERMIT", "fred:TEMPHELPS"),
        "payrolls (PAYEMS) is not an MVP input (§8.1) and is not ingested",
    ),
    ("Sahm rule", ("fred:SAHMREALTIME",), ""),
    ("Baa and Aaa yields", ("fred:BAA", "fred:BAA10Y"), "Aaa is not an MVP input"),
    ("High-yield, CCC, BBB spreads", ("fred:BAMLH0A0HYM2",), "§0 decision 2"),
    ("Excess bond premium", ("fed_ebp:ebp", "fed_ebp:gz_spread"), "lookahead_risk"),
    ("NFCI", ("fred:NFCI",), "lookahead_risk"),
    ("Shiller CAPE, earnings", ("shiller:cape", "shiller:earnings", "shiller:price"), ""),
    (
        "Margin debt",
        ("finra:margin_debt", "finra:margin_debt_nyse", "finra:margin_debt_finra"),
        "NYSE series (Internet Archive copy) to 2017-11, then FINRA scaled at the join; the "
        "NYSE series stopped in 2017 (`releases: ended`: not scheduled or checked for staleness)",
    ),
    ("VIX, VIX3M", ("cboe:VIX", "cboe:VIX3M", "fred:VIXCLS"), ""),
    (
        "VIX9D, VIX6M, VIX1Y, VVIX, VXO",
        ("cboe:VIX9D", "cboe:VIX6M", "cboe:VIX1Y", "cboe:VVIX", "cboe:SKEW", "fred:VXOCLS"),
        "VXO from FRED (`config/volatility_data.yaml`; Cboe's VXO_History.csv returns "
        "AccessDenied)",
    ),
    (
        "S&P 500 daily open, high, low",
        ("yahoo:^GSPC:open", "yahoo:^GSPC:high", "yahoo:^GSPC:low"),
        "",
    ),
    ("FOMC, CPI and payroll dates", (), "phase 3d: see the scheduled-event line below"),
    ("AAII survey", (), "aaii.com blocks automated downloads (HTTP 403); needs a manual copy"),
    (
        "Ken French industries",
        (
            "french:49_Industry_Portfolios_daily:*",
            "french:F-F_Research_Data_Factors_daily:*",
            "french:49_Industry_Portfolios:*",
        ),
        "",
    ),
    ("NBER recession dates", ("fred:USREC",), "labels only"),
)


def _fmt(day: date | None) -> str:
    return day.isoformat() if day else "—"


def _vintage_text(h: SeriesHealth) -> str:
    if h.periods == 0:
        return "—"
    if h.vintage_periods:
        return (
            f"yes: {h.vintage_periods} periods dated by vintage, {h.lag_periods} by lag; "
            f"first-release delay median {h.delay_median_days:.0f}d"
        )
    if h.revised_periods:
        return f"no; {h.revised_periods} periods revised between our downloads"
    return "no"


def _gap_text(h: SeriesHealth) -> str:
    if h.periods == 0:
        return "—"
    parts = [f"{h.missing_periods} missing"]
    if h.frequency == "daily":
        parts.append(f"{h.extra_periods} non-NYSE days")
    parts.append(f"largest {h.largest_gap_days}d")
    return ", ".join(parts)


def _status(h: SeriesHealth) -> str:
    return "; ".join(h.problems) or "ok"


def _expand(pattern: str, health: dict[str, SeriesHealth]) -> list[SeriesHealth]:
    if pattern.endswith(":*"):
        prefix = pattern[:-1]
        base = pattern[:-2]  # stored under the dataset id when nothing was downloaded
        return [h for sid, h in health.items() if sid.startswith(prefix) or sid == base]
    return [health[pattern]] if pattern in health else []


def _summary_cell(items: list[SeriesHealth], pattern: str) -> str:
    if not items:
        return f"`{pattern}`: not configured"
    if pattern.endswith(":*"):
        data = [h for h in items if h.periods]
        if not data:
            return f"`{pattern}` ({len(items)} series): no data"
        start = min(h.first_period for h in data if h.first_period)
        end = max(h.last_period for h in data if h.last_period)
        rows = sum(h.periods for h in data)
        bad = sorted({p for h in items for p in h.problems})
        return (
            f"`{pattern}` ({len(items)} series): {_fmt(start)} to {_fmt(end)}, {rows:,} values"
            f"{'; ' + '; '.join(bad) if bad else ''}"
        )
    h = items[0]
    if h.periods == 0:
        return f"`{h.series_id}`: **no data**"
    return (
        f"`{h.series_id}`: {_fmt(h.first_period)} to {_fmt(h.last_period)}, {h.periods:,} "
        f"periods; vintages {_vintage_text(h)}; {_status(h)}"
    )


def ohlc_reliable_from(con: duckdb.DuckDBPyConnection, ticker: str) -> str:
    """Return the first year from which at least 99% of days have high > low, every year after."""
    high = stored_rows(con, f"yahoo:{ticker}:high").drop_duplicates("period_date", keep="last")
    low = stored_rows(con, f"yahoo:{ticker}:low").drop_duplicates("period_date", keep="last")
    if high.empty or low.empty:
        return "no data"
    both = (
        high.set_index("period_date")["value"]
        .to_frame("high")
        .join(low.set_index("period_date")["value"].rename("low"), how="inner")
    )
    share = (both["high"] > both["low"]).groupby(pd.DatetimeIndex(both.index).year).mean()
    good = share >= 0.99
    for year in share.index:
        if good.loc[year:].all():
            return f"{year} (share of days with high > low: {share.loc[year]:.1%} that year)"
    return "never (no year from which every year has 99% of days with high > low)"


def event_spans(con: duckdb.DuckDBPyConnection) -> str:
    """Return each stored event calendar's count and first and last date."""
    found = con.execute(
        "SELECT series_id, count(DISTINCT period_date), min(period_date), max(period_date) "
        "FROM observations WHERE series_id LIKE 'events:%' GROUP BY series_id ORDER BY 1"
    ).fetchall()
    if not found:
        return "not ingested (run `sd vol-data --update`)"
    return "; ".join(f"`{sid}` {n:,} from {lo:%Y-%m-%d} to {hi:%Y-%m-%d}"
                     for sid, n, lo, hi in found)  # fmt: skip


def build_report(
    con: duckdb.DuckDBPyConnection,
    datasets: Sequence[DatasetConfig],
    checked_on: date,
    generated_at: datetime,
) -> str:
    """Return the readiness report as Markdown."""
    health: dict[str, SeriesHealth] = {}
    by_dataset: dict[tuple[str, str], list[SeriesHealth]] = {}
    for cfg in datasets:
        items = [check_series(con, sid, cfg, checked_on) for sid in series_ids(con, cfg)]
        by_dataset[(cfg.source, cfg.dataset)] = items
        health.update({h.series_id: h for h in items})
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    versions = ", ".join(f"{k} {v}" for k, v in library_versions().items())
    lines = [
        "# Data readiness (phase 1 step 3)",
        "",
        "Generated by `uv run sd report data-readiness`. Do not edit by hand.",
        "",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M %Z}; checks as of {checked_on}",
        f"- Code: `{git_hash()}`",
        f"- Data snapshot (latest ingestion, UTC): {snapshot[0] if snapshot else '—'}",
        f"- Libraries: {versions}",
        "- Publication lags: `config/publication_lags.yaml`; stamping rules: "
        "`src/second_derivative/ingest/stamping.py` and spec/decisions.md 2026-11-15",
        "",
        "## The spec §11 readiness table, measured",
        "",
        "| Series (§11) | What the downloads show | Note |",
        "|---|---|---|",
    ]
    for label, patterns, note in READINESS_ROWS:
        cells = [_summary_cell(_expand(p, health), p) for p in patterns] or ["not ingested"]
        lines.append(f"| {label} | {'<br>'.join(cells)} | {note} |")
    lines += [
        "",
        f"S&P 500 daily open/high/low differ from the close from: "
        f"{ohlc_reliable_from(con, '^GSPC')}. Range-based volatility inputs start "
        f"{load_volatility_config().range_inputs_from} (`config/volatility.yaml`): before then "
        "the daily high-low range runs 1.4 to 3.4 times what close-to-close returns imply, so it "
        "is not the index's own range (spec/decisions.md 2026-12-18).",
        "",
        f"Scheduled events (`ingest/release_calendar.py`): {event_spans(con)}.",
        "",
        "## Every dataset",
        "",
        "Vintages: for FRED, periods dated by a real ALFRED vintage vs by the configured lag "
        "(history from before the series' first vintage holds the earliest value ALFRED has, "
        "which may be revised). Gaps for daily series are counted against the NYSE calendar, "
        "or against every calendar day for series recorded daily (`calendar: every_day`: "
        "weather, the fed funds rate, Ap, news sentiment).",
        "",
        "| Dataset | Freq | Lag (d) | Series | History | Periods | Vintages | Gaps | Age (d) "
        "| Status |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cfg in datasets:
        items = by_dataset[(cfg.source, cfg.dataset)]
        if len(items) <= 4:
            lines += [_dataset_row(h, len(items)) for h in items]
        else:
            lines.append(_aggregate_row(items))
    lines += ["", "## Raw downloads (latest per file)", ""]
    raw = con.execute(
        """
        SELECT source, name, max(downloaded_at) AS at, arg_max(sha256, downloaded_at) AS sha,
               arg_max(size_bytes, downloaded_at) AS bytes, count(*) AS versions
        FROM raw_downloads GROUP BY source, name ORDER BY source, name
        """
    ).fetchall()
    if not raw:
        lines.append("None.")
    else:
        lines += ["| Source | File | Downloaded (UTC) | Bytes | sha256 | Versions kept |"]
        lines += ["|---|---|---|---|---|---|"]
        for source, name, at, sha, size, versions in raw:
            lines.append(
                f"| {source} | {name} | {at:%Y-%m-%d %H:%M} "
                f"| {size:,} | `{sha[:12]}` | {versions} |"
            )
    return "\n".join(lines) + "\n"


def _dataset_row(h: SeriesHealth, n_series: int) -> str:
    age = h.age_days if h.age_days is not None else "—"
    return (
        f"| `{h.series_id}` | {h.frequency} | {h.lag_days} | {n_series} "
        f"| {_fmt(h.first_period)} to {_fmt(h.last_period)} | {h.periods:,} "
        f"| {_vintage_text(h)} | {_gap_text(h)} | {age} | {_status(h)} |"
    )


def _aggregate_row(items: list[SeriesHealth]) -> str:
    """One row for a dataset with many series (French): ranges, and the worst of each check."""
    data = [h for h in items if h.periods]
    pattern = items[0].series_id.rsplit(":", 1)[0] + ":*"
    if not data:
        return f"| `{pattern}` | {items[0].frequency} | {items[0].lag_days} | {len(items)} " + (
            "| — | 0 | — | — | — | no data |"
        )
    starts = [h.first_period for h in data if h.first_period]
    ends = [h.last_period for h in data if h.last_period]
    problems = "; ".join(sorted({p for h in items for p in h.problems})) or "ok"
    revised = sum(h.revised_periods for h in data)
    vintages = f"no; {revised} revised" if revised else "no"
    return (
        f"| `{pattern}` | {data[0].frequency} | {data[0].lag_days} | {len(items)} "
        f"| {_fmt(min(starts))} to {_fmt(max(ends))} (series start {_fmt(min(starts))} "
        f"to {_fmt(max(starts))}) | {sum(h.periods for h in data):,} | {vintages} "
        f"| most missing {max(h.missing_periods for h in data)}, most non-NYSE days "
        f"{max(h.extra_periods for h in data)} | {max(h.age_days or 0 for h in data)} "
        f"| {problems} |"
    )
