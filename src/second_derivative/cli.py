"""The `sd` command line (CLAUDE.md 15.1). Subcommands are added by the steps that need them."""

import argparse
import logging
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import structlog

from second_derivative import __version__
from second_derivative.conventions.calendar import NEW_YORK
from second_derivative.provenance import git_hash

READINESS_REPORT = Path("reports/data_readiness.md")
EVENTS_REPORT = Path("reports/events_v0.md")
MARKETS_REPORT = Path("reports/markets_v1.md")


def build_parser() -> argparse.ArgumentParser:
    """Return the top-level `sd` argument parser."""
    parser = argparse.ArgumentParser(prog="sd", description="Second Derivative command line.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")

    ingest = commands.add_parser("ingest", help="download sources into the point-in-time store")
    ingest.add_argument(
        "--source", action="append", help="only this source (repeatable): fred, yahoo, ..."
    )
    ingest.add_argument("--dataset", action="append", help="only this dataset (repeatable)")

    report = commands.add_parser("report", help="generate a report into reports/")
    report.add_argument("name", choices=["data-readiness", "events", "markets"])
    return parser


def _configure_logging(run_id: str) -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    )
    structlog.contextvars.bind_contextvars(run_id=run_id, code=git_hash())


def _ingest(args: argparse.Namespace) -> int:
    from second_derivative.ingest import jobs
    from second_derivative.ingest.config import load_datasets
    from second_derivative.ingest.http import make_session
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    settings = Settings()
    datasets = [
        d
        for d in load_datasets()
        if (not args.source or d.source in args.source)
        and (not args.dataset or d.dataset in args.dataset)
    ]
    if not datasets:
        print("no configured dataset matches")
        return 2
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    con = connect(settings.data_dir / "second_derivative.duckdb")
    key = settings.fred_api_key.get_secret_value() if settings.fred_api_key else ""
    ctx = jobs.Context(con, settings.data_dir, make_session(), datetime.now(UTC), key)
    results = jobs.run(ctx, datasets)
    con.close()
    failed = [r for r in results if r.error]
    print(jobs.results_frame(results).to_string(index=False))
    return 1 if failed else 0


def _report(args: argparse.Namespace) -> int:
    from second_derivative.backtest.events_report import ReportInputs, build_events_report
    from second_derivative.ingest.config import load_datasets
    from second_derivative.ingest.readiness import build_report
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    now = datetime.now(NEW_YORK)
    if args.name == "markets":
        from second_derivative.validation.markets import load_markets, markets_report

        return _write(MARKETS_REPORT, markets_report(load_markets(), now))
    settings = Settings()
    con = connect(settings.data_dir / "second_derivative.duckdb")
    if args.name == "events":
        snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
        inputs = ReportInputs(
            spx=asof(con, "yahoo:^GSPC:close", now.date())["value"],
            ndx=asof(con, "yahoo:^IXIC:close", now.date())["value"],
            usrec=asof(con, "fred:USREC", now.date())["value"],
            as_of=now.date(),
            generated_at=now,
            snapshot=str(snapshot[0]) if snapshot else "—",
        )
        path, text = EVENTS_REPORT, build_events_report(inputs)
    else:
        path, text = READINESS_REPORT, build_report(con, load_datasets(), now.date(), now)
    con.close()
    return _write(path, text)


def _write(path: Path, text: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code (2 = usage shown, no command given)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    _configure_logging(uuid.uuid4().hex[:12])
    if args.command == "ingest":
        return _ingest(args)
    return _report(args)
