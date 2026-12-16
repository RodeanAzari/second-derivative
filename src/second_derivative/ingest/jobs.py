"""Run ingestion: download, keep the raw file, stamp publication times, write to the store.

Idempotent: running it twice with unchanged sources writes nothing the second time. One dataset
failing does not stop the others; every failure is logged and returned so the caller exits
non-zero (CLAUDE.md §11 "Every job").
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd
import requests
import structlog

from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest import academic, files, fred
from second_derivative.ingest.config import DatasetConfig
from second_derivative.ingest.raw import Download, save_raw
from second_derivative.ingest.stamping import alfred_rows, snapshot_rows
from second_derivative.store.asof import stored_rows, write_observations

log = structlog.get_logger(__name__)


@dataclass
class DatasetResult:
    """What one dataset's ingestion did."""

    source: str
    dataset: str
    series: int = 0
    rows_written: int = 0
    new_periods: int = 0
    revised_periods: int = 0
    not_due: int = 0
    missing_from_source: int = 0
    error: str | None = None


@dataclass(frozen=True)
class Context:
    """What every job needs: the store, where raw files go, the HTTP session and the clock."""

    con: duckdb.DuckDBPyConnection
    data_dir: Path
    session: requests.Session
    downloaded_at: datetime
    fred_api_key: str = field(default="", repr=False)
    # Encrypts raw files of the owner's private store (raw.save_raw); None = plain files.
    seal: Callable[[bytes], bytes] | None = field(default=None, repr=False)
    # Yahoo files with dividends and splits (the private store's total returns); off for the
    # market store, whose files and series stay as they are.
    yahoo_actions: bool = False


def _write_snapshot(
    ctx: Context, cfg: DatasetConfig, parsed: files.Parsed, result: DatasetResult
) -> None:
    for series_id, values in parsed.items():
        stamped = snapshot_rows(
            series_id,
            cfg.source,
            values,
            cfg.lag_days,
            ctx.downloaded_at,
            stored_rows(ctx.con, series_id),
        )
        result.series += 1
        result.rows_written += write_observations(ctx.con, stamped.rows, ctx.downloaded_at)
        result.new_periods += stamped.new_periods
        result.revised_periods += stamped.revised_periods
        result.not_due += stamped.not_due
        result.missing_from_source += stamped.missing_from_source


def _keep(ctx: Context, download: Download) -> bytes:
    save_raw(ctx.con, ctx.data_dir, download, ctx.downloaded_at, ctx.seal)
    return download.content


def _ingest_fred(ctx: Context, cfg: DatasetConfig, result: DatasetResult) -> None:
    """One FRED series, or each member of a FRED panel (`fred:<dataset>:<member>`)."""
    pairs = [(m, f"fred:{cfg.dataset}:{m}") for m in cfg.members] or [
        (cfg.dataset, f"fred:{cfg.dataset}")
    ]
    for fred_id, series_id in pairs:
        vintages = fred.vintage_dates(ctx.session, fred_id, ctx.fred_api_key)
        _keep(ctx, Download("fred", f"{fred_id}_vintage_dates.json",
                            f"{fred.VINTAGE_DATES_URL}?series_id={fred_id}",
                            json.dumps(vintages).encode()))  # fmt: skip
        pages = [
            _keep(ctx, p)
            for p in fred.fetch(ctx.session, fred_id, ctx.fred_api_key, vintages=vintages)
        ]
        coverage = None if cfg.model_history or not vintages else date.fromisoformat(vintages[0])
        rows = alfred_rows(series_id, fred.parse(pages), cfg.lag_days, coverage_start=coverage)
        result.series += 1
        result.new_periods += int(rows["period_date"].nunique()) if not rows.empty else 0
        result.rows_written += write_observations(ctx.con, rows, ctx.downloaded_at)


def run_dataset(ctx: Context, cfg: DatasetConfig, cache: dict[str, files.Parsed]) -> DatasetResult:
    """Ingest one dataset; a file holding several datasets is downloaded once (`cache`). Logs
    nothing (`run` logs each result; the private store must not log tickers)."""
    result = DatasetResult(cfg.source, cfg.dataset)
    if cfg.source == "fred":
        _ingest_fred(ctx, cfg, result)
    elif cfg.source == "yahoo":
        content = _keep(ctx, files.fetch_yahoo(cfg.dataset, ctx.yahoo_actions))
        _write_snapshot(ctx, cfg, files.parse_yahoo(content, cfg.dataset), result)
    elif cfg.source == "cboe":
        content = _keep(ctx, files.fetch_cboe(ctx.session, cfg.dataset))
        _write_snapshot(ctx, cfg, files.parse_cboe(content, cfg.dataset), result)
    elif cfg.source == "french":
        content = _keep(ctx, files.fetch_french(ctx.session, cfg.dataset))
        _write_snapshot(ctx, cfg, files.parse_french(content, cfg.dataset), result)
    else:  # shiller, fed_ebp, finra and the research files: one download, several datasets
        if cfg.source not in cache:
            if cfg.source in academic.SOURCES:
                fetch, parse = academic.SOURCES[cfg.source]
                cache[cfg.source] = parse(*[_keep(ctx, d) for d in fetch(ctx.session)])
            elif cfg.source == "finra":
                cache[cfg.source] = files.parse_margin(
                    _keep(ctx, files.fetch_finra(ctx.session)),
                    _keep(ctx, files.fetch_nyse_margin(ctx.session)),
                )
            elif cfg.source == "shiller":
                cache[cfg.source] = files.parse_shiller(
                    _keep(ctx, files.fetch_shiller(ctx.session))
                )
            else:
                cache[cfg.source] = files.parse_ebp(_keep(ctx, files.fetch_ebp(ctx.session)))
        series_id = f"{cfg.source}:{cfg.dataset}"
        parsed = cache[cfg.source]
        # the dataset's series: itself, or its members `<dataset>:<name>` (GSW parameters)
        mine = {k: v for k, v in parsed.items() if k == series_id or k.startswith(series_id + ":")}
        if not mine:
            raise ConfigError(f"{series_id}: not in the downloaded file")
        _write_snapshot(ctx, cfg, mine, result)
    return result


def run(ctx: Context, datasets: Sequence[DatasetConfig]) -> list[DatasetResult]:
    """Ingest `datasets` in order; return one result per dataset (with `error` set on failure)."""
    results: list[DatasetResult] = []
    cache: dict[str, files.Parsed] = {}
    for cfg in datasets:
        bound = log.bind(source=cfg.source, dataset=cfg.dataset)
        try:
            result = run_dataset(ctx, cfg, cache)
        except (DataError, ConfigError, duckdb.Error, ValueError, KeyError) as exc:
            result = DatasetResult(cfg.source, cfg.dataset, error=f"{type(exc).__name__}: {exc}")
            bound.error("ingest_failed", error=result.error)
        else:
            bound.info(
                "ingested",
                series=result.series,
                rows_written=result.rows_written,
                new_periods=result.new_periods,
                revised_periods=result.revised_periods,
                not_due=result.not_due,
                missing_from_source=result.missing_from_source,
            )
        results.append(result)
    return results


def results_frame(results: Sequence[DatasetResult]) -> pd.DataFrame:
    """Return the results as a table, for the CLI summary."""
    return pd.DataFrame([vars(r) for r in results])
