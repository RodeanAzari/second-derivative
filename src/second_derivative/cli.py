"""The `sd` command line (CLAUDE.md 15.1). Subcommands are added by the steps that need them."""

import argparse
import logging
import os
import uuid
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from second_derivative import __version__
from second_derivative.conventions.calendar import NEW_YORK
from second_derivative.provenance import code_key, git_hash

if TYPE_CHECKING:
    import duckdb
    import pandas as pd

    from second_derivative.backtest.window import Window
    from second_derivative.indicators.schema import IndicatorSpec
    from second_derivative.positions.history import Holding
    from second_derivative.positions.model import MarginReading, Snapshot
    from second_derivative.positions.outlook import Exposure
    from second_derivative.positions.relative import Relative
    from second_derivative.settings import Settings
    from second_derivative.volatility import daily as vd
    from second_derivative.volatility import forecast as fc
    from second_derivative.volatility.config import VolatilityConfig

READINESS_REPORT = Path("reports/data_readiness.md")
# Holdout components `sd holdout-run` can run so far (phase 4 build order, spec/decisions.md).
HOLDOUT_BUILT = (
    "market_scores", "volatility", "portfolio", "analogs", "scorecards", "sectors",
    "heldout_markets", "recession_curve", "sector_ranking",
)  # fmt: skip
VOLATILITY_DATA = Path("config/volatility_data.yaml")
EVENTS_REPORT = Path("reports/events_v0.md")
EVENTS_V1_REPORT = Path("reports/events_v1.md")
MARKETS_REPORT = Path("reports/markets_v1.md")
BASELINES_REPORT = Path("reports/baselines_v1.md")
BASELINES_SEED = 20261120
SCORECARDS_REPORT = Path("reports/scorecards_v2.md")
SCORECARDS_CSV = Path("reports/scorecards_v2.csv")
COMPOSITE_REPORT = Path("reports/composite_v1.md")
COMPOSITE_CSV = Path("reports/composite_v1.csv")
GATE_REPORT = Path("reports/phase1_gate.md")
SCORES_REPORT = Path("reports/scores_v1.md")
SCORES_CSV = Path("reports/scores_v1.csv")
READOUTS_REPORT = Path("reports/readouts_v1.md")
REGIME_REPORT = Path("reports/regime_v1.md")
REGIME_CSV = Path("reports/regime_v1.csv")
GRAVEYARD_REPORT = Path("reports/graveyard_v1.md")
PHASE2_GATE_REPORT = Path("reports/phase2_gate.md")
REGISTRY_CSV = Path("research/indicator_registry.csv")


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

    jobs_ = commands.add_parser("jobs", help="scheduled ingestion jobs and their run records")
    jobs_cmd = jobs_.add_subparsers(dest="jobs_command", required=True)
    jobs_run = jobs_cmd.add_parser("run", help="run one scheduled job (exit 1 if red)")
    jobs_run.add_argument("job", choices=["daily", "weekly"])
    jobs_status = jobs_cmd.add_parser(
        "status", help="recent runs and whether the last 14 days were green (exit 1 if not)"
    )
    jobs_status.add_argument(
        "--end", type=date.fromisoformat, help="last day of the window (default: last run day)"
    )

    m7 = commands.add_parser("m7", help="run the power study (reports/m7_v3.md)")
    m7.add_argument("--ar1", type=int, default=4800, help="Gaussian AR(1) null runs")
    m7.add_argument("--regime", type=int, default=1200, help="regime-switching null runs")
    m7.add_argument("--signal", type=int, default=100, help="useful runs per strength")
    m7.add_argument("--pool-ar1", type=int, default=3000)
    m7.add_argument("--pool-regime", type=int, default=1000)
    m7.add_argument("--pool-signal", type=int, default=60)
    m7.add_argument("--baskets", type=int, default=4000)
    m7.add_argument("--workers", type=int, default=13)
    m7.add_argument("--seed", type=int, default=20261229)

    cards = commands.add_parser(
        "scorecards",
        help="training scorecards of every pre-registered indicator and the controls "
        "(reports/scorecards_v2.md)",
    )
    cards.add_argument("--workers", type=int, default=4)
    cards.add_argument("--seed", type=int, default=20261121)

    comp = commands.add_parser(
        "composite", help="Correction Risk composite on pre-2000 data (reports/composite_v1.md)"
    )
    comp.add_argument("--workers", type=int, default=4)

    gate = commands.add_parser("gate", help="phase-1 gate report (reports/phase1_gate.md)")
    gate.add_argument("--workers", type=int, default=4)

    scores = commands.add_parser(
        "scores",
        help="Recession Risk, Bottoming and Rebound: composites and walk-forward "
        "(reports/scores_v1.md)",
    )
    scores.add_argument("--workers", type=int, default=4)

    readouts = commands.add_parser(
        "readouts", help="trend metrics and score read-outs (reports/readouts_v1.md)"
    )
    readouts.add_argument("--workers", type=int, default=4)

    regime = commands.add_parser(
        "regime", help="regime state machine on the training weeks (reports/regime_v1.md)"
    )
    regime.add_argument("--workers", type=int, default=4)

    gate2 = commands.add_parser(
        "phase2-gate",
        help="graveyard and phase-2 gate reports (reports/graveyard_v1.md, phase2_gate.md)",
    )
    gate2.add_argument("--end", type=date.fromisoformat, help="last day of the data-health window")

    analog = commands.add_parser(
        "analog", help="analog forecast for one pre-2000 week (spec/09, phase 3 step 4)"
    )
    analog.add_argument("--as-of", type=date.fromisoformat, required=True)
    analog.add_argument("--blend", type=float, default=None, help="snapshot share, 0-1")
    analog.add_argument("--min-similarity", type=float, default=None)
    analog.add_argument(
        "--sector", default=None, help="a tested sector id: its analogs, as history (3b step 7)"
    )

    gate3 = commands.add_parser(
        "phase3-gate",
        help="leave-one-episode-out test of the analog forecast (reports/phase3_gate.md)",
    )
    gate3.add_argument("--workers", type=int, default=8)

    commands.add_parser(
        "sectors",
        help="sector thresholds, declines and base rates (reports/sectors_v1.md, phase 3b step 1)",
    )

    scards = commands.add_parser(
        "sector-scorecards",
        help="training scorecards of the sector indicators and the sector controls "
        "(reports/sector_scorecards_v1.md, phase 3b step 4; --batch 2: v2, step 4b)",
    )
    scards.add_argument("--workers", type=int, default=4)
    scards.add_argument(
        "--batch", type=int, choices=(1, 2), default=1,
        help="1: the step-4 tests; 2: the crowding and valuation indicators and the Relative "
        "Opportunity scores (reports/sector_scorecards_v2.md)",
    )  # fmt: skip
    scards.add_argument("--seed", type=int, default=20261202)

    sscores = commands.add_parser(
        "sector-scores",
        help="each tested sector's six scores on the training weeks, cached by commit "
        "(reports/sector_scores_v1.md, phase 3b step 5)",
    )
    sscores.add_argument("--workers", type=int, default=4)

    commands.add_parser(
        "phase3b-gate",
        help="pre-2000 walk-forward of sector Correction Risk against its baselines "
        "(reports/phase3b_gate.md, phase 3b step 6)",
    )

    gate3c = commands.add_parser(
        "phase3c-gate",
        help="coverage tests of the portfolio engine at pre-2000 month ends "
        "(reports/phase3c_gate.md, phase 3c-i step 5)",
    )
    gate3c.add_argument("--workers", type=int, default=8)

    port = commands.add_parser("portfolio", help="model portfolios (spec/09c, phase 3c-i)")
    port_cmd = port.add_subparsers(dest="portfolio_command", required=True)
    port_hist = port_cmd.add_parser(
        "history", help="each shown model portfolio's yearly returns and worst drawdowns"
    )
    port_hist.add_argument("--as-of", type=date.fromisoformat, default=date(1999, 12, 31))
    port_out = port_cmd.add_parser(
        "outlook", help="each shown model portfolio's simulated drawdowns (unconditioned engine)"
    )
    port_out.add_argument("--as-of", type=date.fromisoformat, required=True)
    port_rep = port_cmd.add_parser(
        "replay", help="past S&P 500 declines of 10%%+ replayed on each shown model portfolio"
    )
    port_rep.add_argument("--as-of", type=date.fromisoformat, default=date(1999, 12, 31))

    pos = commands.add_parser(
        "positions", help="your own brokerage positions, private and read-only (phase 3c-ii)"
    )
    pos_cmd = pos.add_subparsers(dest="positions_command", required=True)
    pos_cmd.add_parser("init-key", help="create POSITIONS_KEY in .env (never printed)")
    pos_imp = pos_cmd.add_parser("import", help="read an IBKR Flex report (XML) into the vault")
    pos_imp.add_argument("file", type=Path)
    pos_cmd.add_parser(
        "fetch", help="fetch the Flex report from IBKR (read-only token) and store it"
    )
    pos_cmd.add_parser(
        "margin", help="read each account's margin from your logged-in IBKR gateway (read-only)"
    )
    pos_cmd.add_parser("show", help="print the latest stored snapshot")
    pos_fac = pos_cmd.add_parser(
        "factors", help="each stock/ETF held: price source, factors and history (private)"
    )
    pos_fac.add_argument("--update", action="store_true", help="download histories first")
    pos_rel = pos_cmd.add_parser(
        "relative", help="each stock/ETF held: betas, captures and past selloffs (private)"
    )
    pos_rel.add_argument(
        "--as-of", type=date.fromisoformat, help="data known by this date (default: today)"
    )
    pos_out = pos_cmd.add_parser(
        "outlook", help="drawdown outlook per account and combined, 1m to 1y (private)"
    )
    pos_out.add_argument(
        "--as-of", type=date.fromisoformat, help="data known by this date (default: today)"
    )
    pos_mo = pos_cmd.add_parser(
        "margin-outlook",
        help="margin accounts: calibration check, falls to a margin call, chances (private)",
    )
    pos_mo.add_argument(
        "--as-of", type=date.fromisoformat, help="data known by this date (default: today)"
    )
    pos_map = pos_cmd.add_parser("map", help="set a holding's Yahoo ticker or sector factor")
    pos_map.add_argument("symbol", help="the broker's symbol, as `sd positions show` prints it")
    pos_map.add_argument("--yahoo", help="Yahoo ticker, e.g. RCI-B.TO")
    pos_map.add_argument(
        "--sector", help="SPDR sector ETF (XLK, XLF, ...), 'none', or 'auto' to clear"
    )
    pos_del = pos_cmd.add_parser("delete", help="delete every stored snapshot")
    pos_del.add_argument("--yes", action="store_true", help="confirm the deletion")

    vol_data = commands.add_parser(
        "vol-data", help="volatility inputs: VXO and the CPI, jobs-report and FOMC calendar"
    )
    vol_data.add_argument("--update", action="store_true", help="download first")
    commands.add_parser("volatility-gate", help="phase-3d gate report (reports/volatility_gate.md)")
    commands.add_parser(
        "vol-walkforward",
        help="volatility ladder: pre-2000 walk-forward and selection (reports/)",
    )
    vol = commands.add_parser(
        "vol", help="volatility forecasts as of a date (frozen fit after 1999; private)"
    )
    vol.add_argument("--as-of", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    vol.add_argument("--level", type=float, help="level calculator: percent from the last close")
    vol.add_argument("--by", type=date.fromisoformat, help="level calculator: a session date")
    vol_daily = commands.add_parser(
        "vol-daily", help="daily job: volatility reading, cached surfaces, live log (private)"
    )
    vol_daily.add_argument("--as-of", type=date.fromisoformat, help="default: today (New York)")
    hrun = commands.add_parser(
        "holdout-run",
        help="phase 4: run holdout components (--dry-run: on 1975-1999 training data, scratch "
        "output; without it: opens the holdout, only on the frozen-v1 commit)",
    )
    how = hrun.add_mutually_exclusive_group()
    how.add_argument("--dry-run", action="store_true", help="training-data window, no opening")
    how.add_argument(
        "--rehearse", action="store_true",
        help="the holdout window on a scratch store with made-up values from 2000 on, no opening",
    )  # fmt: skip
    hrun.add_argument(
        "--component", action="append", choices=HOLDOUT_BUILT,
        help="run only these (repeatable; default: every built component)",
    )  # fmt: skip
    hrun.add_argument("--workers", type=int, default=8)
    freeze = commands.add_parser(
        "freeze-check",
        help="phase 4: is the checkout ready for the frozen-v1 tag (caches, reports, tests)?",
    )
    freeze.add_argument(
        "--skip-tests", action="store_true", help="skip the full test suite (the check then fails)"
    )
    uid = commands.add_parser("ui-data", help="bring the web app's files up to date")
    uid.add_argument("--as-of", type=date.fromisoformat, default=None)
    uid.add_argument("--workers", type=int, default=8)
    serve = commands.add_parser("serve", help="show the web app on this machine only")
    serve.add_argument("--port", type=int, default=8800)
    commands.add_parser(
        "recession", help="gate of Recession Risk from the yield curve (reports/recession_v1.md)"
    )
    commands.add_parser(
        "ladder", help="gate of the 1- and 3-month Correction Risk (reports/ladder_v1.md)"
    )
    commands.add_parser(
        "sector-ranking", help="gate of the sector risk ranking (reports/sector_ranking_v1.md)"
    )
    report = commands.add_parser("report", help="generate a report into reports/")
    report.add_argument(
        "name", choices=["data-readiness", "events", "events-v1", "markets", "baselines"]
    )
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


def _jobs_run(job: str) -> int:
    import dataclasses

    import duckdb

    from second_derivative.alerts import email
    from second_derivative.errors import ConfigError
    from second_derivative.ingest import jobs
    from second_derivative.ingest import schedule as sch
    from second_derivative.ingest.config import load_datasets
    from second_derivative.ingest.http import make_session
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    run_id = str(structlog.contextvars.get_contextvars()["run_id"])
    started = datetime.now(UTC)
    code = git_hash()
    settings = Settings()
    try:
        smtp = email.smtp_config(settings)
    except ConfigError as exc:
        print(f"error: {exc}")
        return 2
    kind: sch.Job = "daily" if job == "daily" else "weekly"
    try:
        con = connect(settings.data_dir / "second_derivative.duckdb")
    except duckdb.Error as exc:
        # Usually another process holds the store; nothing can be recorded, so only email.
        rec = sch.RunRecord(
            run_id, kind, started, datetime.now(UTC), code, 0, 0,
            [f"store: {type(exc).__name__}: could not open the store"], [], "none",
        )  # fmt: skip
        alert = sch.notify(rec, 0, smtp)
        print(f"red: could not open the store ({type(exc).__name__}); alert {alert}")
        return 1
    try:
        datasets = load_datasets()
        key = settings.fred_api_key.get_secret_value() if settings.fred_api_key else ""
        ctx = jobs.Context(con, settings.data_dir, make_session(), started, key)
        results = jobs.run(ctx, sch.datasets_for(kind, datasets))
        health = sch.check_health(con, datasets, datetime.now(NEW_YORK).date())
        rec = sch.make_record(run_id, kind, started, datetime.now(UTC), code, results, health)
        rec = dataclasses.replace(rec, alert=sch.notify(rec, health.lag_reviews, smtp))
        sch.write_record(con, rec)
    finally:
        con.close()
    print(
        f"{rec.status}: {rec.job} run {rec.run_id}: {rec.datasets} datasets, "
        f"{rec.rows_written} rows written, {len(rec.failed)} failed, {len(rec.stale)} stale "
        f"or empty, {health.lag_reviews} lags to review; alert {rec.alert}"
    )
    for line in rec.failed + rec.stale:
        print(f"  - {line}")
    return 0 if rec.status == "green" else 1


def _jobs_status(args: argparse.Namespace) -> int:
    from datetime import timedelta

    from second_derivative.ingest import schedule as sch
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    con = connect(Settings().data_dir / "second_derivative.duckdb")
    runs = sch.read_runs(con)
    con.close()
    if runs.empty:
        print("no job runs recorded yet")
        return 1
    end = args.end or runs["day"].iloc[-1]
    recent = runs[runs["day"] >= end - timedelta(days=sch.GATE_DAYS - 1)]
    cols = ["day", "job", "status", "datasets", "rows_written", "alert", "run_id"]
    print(recent[cols].to_string(index=False))
    v = sch.green_verdict(runs, end)
    print(f"\n{v.start} to {v.end}: {'GREEN' if v.green else 'NOT GREEN'}")
    for r in v.reasons:
        print(f"  - {r}")
    return 0 if v.green else 1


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


M7_STRENGTHS = (0.15, 0.3, 0.5, 0.8)


def _m7(args: argparse.Namespace) -> int:
    import os

    # One maths thread per worker process; the study is parallel across runs.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    import pandas as pd

    from second_derivative.backtest import scorecards as scs
    from second_derivative.backtest.graveyard_report import read_scorecards
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.provenance import git_hash
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect
    from second_derivative.validation import pooled_study as ps
    from second_derivative.validation import power_report as rep
    from second_derivative.validation import power_study as pw
    from second_derivative.validation.international import load_international
    from second_derivative.validation.markets import load_markets

    code = git_hash()  # before the runs are saved: a new file in the checkout reads as "dirty"
    con = connect(Settings().data_dir / "second_derivative.duckdb")
    common = scs.common_inputs(con)
    real = rep.real_inputs(con, common)
    pool_ = rep.real_pool(con, common, load_markets())
    con.close()
    tests = rep.real_tests(
        read_scorecards(SCORECARDS_CSV),
        [read_scorecards(Path(str(SECTOR_SCORECARDS_CSV).format(batch=b))) for b in (1, 2)],
        load_indicators(), frozenset(load_international().indicators),
    )  # fmt: skip
    s = pw.Settings()
    jobs = pw.plan(real.spans, args.ar1, args.regime, M7_STRENGTHS, args.signal, args.seed)
    more = pw.plan(real.spans, args.pool_ar1, args.pool_regime, M7_STRENGTHS, args.pool_signal,
                   args.seed + 1)  # fmt: skip
    world = ps.PooledSettings(pool_.samples(), rep.RET_CORR)
    frames: dict[Path, pd.DataFrame] = {}
    for path, todo, where in ((rep.RUNS, jobs, real), (rep.POOL_RUNS, more, world)):
        frames[path] = pw.run_jobs(todo, where, s, args.workers)
        frames[path].to_csv(path, index=False, float_format="%.6g")  # hours of work: saved first
    runs, pool = frames[rep.RUNS], frames[rep.POOL_RUNS]
    lines = rep.basket_lines(tests, runs, pool, args.baskets, args.seed + 2)
    text = rep.build_report(
        real, pool_, tests, runs, pool, (len(jobs), len(more)), lines, s, args.baskets,
        args.seed, datetime.now(NEW_YORK), common, code,
    )  # fmt: skip
    return _write(rep.REPORT, text)


def _scorecards(args: argparse.Namespace) -> int:
    import os

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    import pandas as pd

    from second_derivative.backtest import family
    from second_derivative.backtest import scorecards as scs
    from second_derivative.backtest import simulated_run as sr
    from second_derivative.backtest.controls import drawdown_from_high
    from second_derivative.backtest.scorecards_report import build_report, to_csv_frame
    from second_derivative.errors import DataError
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect
    from second_derivative.validation import scorecard as sc
    from second_derivative.validation.international import load_international
    from second_derivative.validation.markets import load_markets
    from second_derivative.validation.simulated_null import check_sizes

    code = code_key()
    shared = family.folder(Settings().data_dir, code)
    db = Settings().data_dir / "second_derivative.duckdb"
    con = connect(db)
    common = scs.common_inputs(con)
    spx = asof(con, "yahoo:^GSPC:close", scs.LABEL_AS_OF)["value"]
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    con.close()
    selected = ("mvp", "paid", "phase2", "control")  # every pre-registered indicator
    specs = {k: s for k, s in load_indicators().items() if s.status in selected}
    reasons = {k: r for k, s in specs.items() if (r := scs.not_tested(s)) is not None}
    testable = [s for k, s in specs.items() if k not in reasons]
    prepared: dict[str, scs.Prepared | str] = dict(reasons)
    prepared |= scs.prepare_all(
        str(db), common, testable, load_international(), load_markets(), args.workers
    )
    settings, by_tier = scs.frozen_settings()
    drawdown = drawdown_from_high(spx, pd.DatetimeIndex(common.grid))
    controls = scs.control_jobs(prepared, common, drawdown, settings, args.seed, by_tier)
    # Saved work is reused only by the same code.
    checkpoint = Settings().data_dir / "checkpoints" / "scorecards" / str(code)
    con = connect(db)
    study = sr.build_study(con, prepared, common, by_tier, settings.noise_reps, args.seed)
    con.close()
    nulls = sr.run_study(study, args.workers, checkpoint)
    check_sizes(nulls)  # before any real card is compared with a path
    cards = scs.run_all(
        prepared, specs, common, settings, args.seed, args.workers, by_tier, controls, checkpoint,
        nulls,
    )  # fmt: skip
    family.save(shared, "market", cards)
    frame = sc.finish(cards, family.others(shared, "market"))
    try:
        sr.check_not_simulated(frame, specs)
    except DataError as why:
        family.refuse(shared, "market", why)
    paths = {k: p.path for k, p in prepared.items() if isinstance(p, scs.Prepared)}
    text = build_report(
        frame, settings, args.seed, paths, datetime.now(NEW_YORK),
        f"{snapshot[0] if snapshot else '-'}; {family.label(shared)}", by_tier,
    )  # fmt: skip
    to_csv_frame(frame).to_csv(SCORECARDS_CSV, index=False, float_format="%.6g")
    return _write(SCORECARDS_REPORT, text)


RECESSION_REPORT = Path("reports/recession_v1.md")


def _recession() -> int:
    from second_derivative.backtest import recession
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    con = connect(Settings().data_dir / "second_derivative.duckdb")
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    study = recession.run(con, load_indicators())
    con.close()
    text = recession.build_report(
        study, datetime.now(NEW_YORK), str(snapshot[0]) if snapshot else "-", git_hash()
    )
    return _write(RECESSION_REPORT, text)


LADDER_REPORT = Path("reports/ladder_v1.md")


def _ladder() -> int:
    from second_derivative.backtest import ladder
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    con = connect(Settings().data_dir / "second_derivative.duckdb")
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    stated, labels = ladder.load(con, load_indicators())
    con.close()
    studies = {h: ladder.run(stated, labels, h) for h in ladder.HORIZONS}
    text = ladder.build_report(
        studies, datetime.now(NEW_YORK), str(snapshot[0]) if snapshot else "-", git_hash()
    )
    return _write(LADDER_REPORT, text)


RANKING_REPORT = Path("reports/sector_ranking_v1.md")


def _sector_ranking() -> int:
    import numpy as np

    from second_derivative.backtest import sector_ranking as rk
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    con = connect(Settings().data_dir / "second_derivative.duckdb")
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    levels, market = rk.load_levels(con)
    con.close()
    panels = [rk.panel(levels, market, lag) for lag in (rk.SOURCE_LAG, rk.ONE_DAY)]
    at_source, one_day = (
        {k: rk.score(o, p.outcome) for k, o in rk.orders(p).items()} for p in panels
    )
    first = panels[0]
    shuffled = rk.placebo(rk.ranking(first), first.outcome, np.random.default_rng(rk.SEED))
    text = rk.build_report(
        at_source, one_day, shuffled, first.outcome, datetime.now(NEW_YORK),
        str(snapshot[0]) if snapshot else "-", git_hash(),
    )  # fmt: skip
    return _write(RANKING_REPORT, text)


def _composite(args: argparse.Namespace) -> int:
    from second_derivative.backtest import baselines as bl
    from second_derivative.backtest import composite_report as cr
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    db = Settings().data_dir / "second_derivative.duckdb"
    con = connect(db)
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    con.close()
    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)
    r = cr.run(str(db), specs, cfg, table, bl.grid(), args.workers)
    text = cr.build_report(
        r, specs, table, cfg.correction_risk.min_rank_weeks, datetime.now(NEW_YORK),
        str(snapshot[0]) if snapshot else "-",
    )  # fmt: skip
    import pandas as pd

    frame = pd.DataFrame({"coverage": r.comp.coverage, "composite": r.comp.raw, "score": r.score})
    frame.index.name = "week"
    frame.to_csv(COMPOSITE_CSV, float_format="%.6g")
    return _write(COMPOSITE_REPORT, text)


def _gate(args: argparse.Namespace) -> int:
    import numpy as np

    from second_derivative.backtest import baselines as bl
    from second_derivative.backtest import composite_report as cr
    from second_derivative.backtest import gate_report as gr
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    db = Settings().data_dir / "second_derivative.duckdb"
    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)
    con = connect(db)
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    features = bl.weekly_features(con, specs)
    labels = bl.weekly_labels(con)
    con.close()
    r = cr.run(str(db), specs, cfg, table, bl.grid(), args.workers)
    weights = table.weights("correction_risk")
    comp = gr.composite_features(r, specs, weights, cfg.correction_risk.min_rank_weeks)
    study = bl.run_study(
        features.join(comp.set_axis(features.index)), labels,
        np.random.default_rng(BASELINES_SEED), baselines=(*bl.BASELINES, *gr.COMPOSITES),
    )  # fmt: skip
    text = gr.build_report(
        study, gr.lookahead_members(r, specs), datetime.now(NEW_YORK),
        str(snapshot[0]) if snapshot else "-",
    )  # fmt: skip
    return _write(GATE_REPORT, text)


def _scores(args: argparse.Namespace) -> int:
    import pandas as pd

    from second_derivative.backtest import baselines as bl
    from second_derivative.backtest import composite_report as cr
    from second_derivative.backtest import scorecards as scs
    from second_derivative.backtest import scores_report as sr
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    db = Settings().data_dir / "second_derivative.duckdb"
    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)
    con = connect(db)
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    features = bl.weekly_features(con, specs)
    labels = scs.common_inputs(con).labels
    con.close()
    cards = pd.read_csv(SCORECARDS_CSV)
    grades = {(i, s): str(g) for i, s, g in zip(cards.indicator, cards.score, cards.grade,
                                                 strict=True)}  # fmt: skip
    results = []
    frames = {}
    for score in sr.SCORES:
        r = cr.run(str(db), specs, cfg, table, bl.grid(), args.workers, score)
        results.append(sr.study(score, r, cfg.display(score).graded, table.weights(score),
                                features, labels))  # fmt: skip
        frames[f"{score}:coverage"] = r.comp.coverage
        frames[f"{score}:composite"] = r.comp.raw
        frames[f"{score}:score"] = r.score
    text = sr.build_report(
        results, specs, grades, table, cfg, datetime.now(NEW_YORK),
        str(snapshot[0]) if snapshot else "-",
    )  # fmt: skip
    frame = pd.DataFrame(frames)
    frame.index.name = "week"
    frame.to_csv(SCORES_CSV, float_format="%.6g")
    return _write(SCORES_REPORT, text)


def _readouts(args: argparse.Namespace) -> int:
    import tempfile

    import pandas as pd

    from second_derivative.backtest import baselines as bl
    from second_derivative.backtest import composite_report as cr
    from second_derivative.backtest import readouts_report as rr
    from second_derivative.backtest import scorecards as scs
    from second_derivative.errors import DataError
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.scores import readout as ro
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    db = Settings().data_dir / "second_derivative.duckdb"
    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)
    con = connect(db)
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    vol = bl.weekly_features(con, specs)[list(rr.VOLATILITY.values())]
    labels = scs.common_inputs(con).labels
    closes = asof(con, "yahoo:^GSPC:close", bl.LABEL_AS_OF)["value"]
    con.close()
    closes.index = pd.DatetimeIndex(closes.index)
    inp = rr.Inputs(labels, closes, vol.set_axis(pd.DatetimeIndex(vol.index)))
    tops = ro.market_tops(closes)
    code = git_hash()
    # Derived outputs are cached by commit (§15.6); a dirty tree caches in a temporary folder.
    tmp = tempfile.TemporaryDirectory()
    clean = "-dirty" not in code and " " not in code
    cache = Settings().data_dir / "derived" / "scores" / code if clean else Path(tmp.name)
    tables: dict[str, pd.DataFrame] = {}
    checks: list[tuple[str, str]] = []
    runs = {}
    for own in ("correction_risk", "recession_risk", "bottoming", "rebound"):
        r = cr.run(str(db), specs, cfg, table, bl.grid(), args.workers, own)
        ro.save_outputs(r, cache / f"{own}.parquet")
        runs[own] = (r, ro.load_outputs(cache / f"{own}.parquet", r.members))
    for score in rr.SCORES:
        own = rr.OWN_RUN.get(score, score)
        live, cached = runs[own]
        out = rr.score_readouts(score, cached, inp, tops, specs, table, cfg)
        direct = rr.score_readouts(score, live, inp, tops, specs, table, cfg)
        pd.testing.assert_frame_equal(out, direct, check_freq=False)
        moved = out.filter(like="moved_").sum(axis=1, min_count=1)
        ok = out["change_1w"].notna()
        err = float((moved[ok] - out.loc[ok, "change_1w"]).abs().max())
        if err > 1e-9 or moved[~ok].notna().any():
            raise DataError(f"{score}: contributions do not sum to the change ({err})")
        for share in rr.TRUNCATION_CHECKS:
            n = int(len(out) * share)
            short = rr.truncated(cached, n, table.weights(own), cfg.display(own).min_rank_weeks)
            again = rr.score_readouts(score, short, inp, tops, specs, table, cfg)
            pd.testing.assert_frame_equal(again, out.iloc[:n], check_freq=False)
        checks.append((f"{rr.NAMES[score]}: read-outs from the cached outputs equal the live "
                       f"run; contributions sum to each weekly change (max error {err:.1e}); "
                       f"inputs cut at {len(rr.TRUNCATION_CHECKS)} dates give the same "
                       "read-outs up to the cut", "pass"))  # fmt: skip
        tables[score] = out
    tmp.cleanup()
    text = rr.build_report(
        tables, checks, datetime.now(NEW_YORK), str(snapshot[0]) if snapshot else "-",
        cfg.readouts.fragile_cutoff_pct,
    )  # fmt: skip
    return _write(READOUTS_REPORT, text)


def _regime(args: argparse.Namespace) -> int:
    import numpy as np
    import pandas as pd

    from second_derivative.backtest import baselines as bl
    from second_derivative.backtest import composite_report as cr
    from second_derivative.backtest import readouts_report as ror
    from second_derivative.backtest import regime_report as rgr
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.scores import regime as rg
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    db = Settings().data_dir / "second_derivative.duckdb"
    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)
    rcfg = rg.load_regime()
    con = connect(db)
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    feats = bl.weekly_features(con, specs)
    closes = asof(con, "yahoo:^GSPC:close", bl.LABEL_AS_OF)["value"]
    con.close()
    closes.index = pd.DatetimeIndex(closes.index)
    spx_vs_ma = feats["spx_trend"].set_axis(pd.DatetimeIndex(feats.index))
    runs = {
        own: cr.run(str(db), specs, cfg, table, bl.grid(), args.workers, own)
        for own in ("correction_risk", "bottoming", "rebound")
    }
    min_weeks = cfg.display("correction_risk").min_rank_weeks

    def machine(n: int | None) -> tuple[pd.DataFrame, pd.Series]:
        r = {
            k: v
            if n is None
            else ror.truncated(v, n, table.weights(k), cfg.display(k).min_rank_weeks)
            for k, v in runs.items()
        }
        inputs = rgr.regime_inputs(
            r["correction_risk"], r["bottoming"], r["rebound"], spx_vs_ma, min_weeks
        )
        return inputs, rg.states(inputs, rcfg)

    inputs, states = machine(None)
    # No look-ahead on the real data: the inputs cut at three dates and recomputed from scratch
    # give the same states up to the cut (CLAUDE.md §2 rule 1).
    for share in ror.TRUNCATION_CHECKS:
        n = int(len(states) * share)
        pd.testing.assert_series_equal(machine(n)[1], states.iloc[:n])
    weeks = pd.DatetimeIndex(states.index)
    outcomes = rgr.forward_outcomes(closes, weeks)
    eps = rgr.episodes(states, closes, weeks[-1])
    conc = rgr.concordance_by_sample(states, outcomes["dd_12m"], np.random.default_rng(rgr.SEED))
    text = rgr.build_report(
        rcfg, states, outcomes, eps, conc, datetime.now(NEW_YORK),
        str(snapshot[0]) if snapshot else "-",
    )  # fmt: skip
    frame = inputs.assign(state=states).join(outcomes)
    frame.index.name = "week"
    REGIME_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(REGIME_CSV, float_format="%.6g")
    return _write(REGIME_REPORT, text)


def _phase2_gate(args: argparse.Namespace) -> int:
    import pandas as pd

    from second_derivative.backtest import graveyard_report as gy
    from second_derivative.backtest import phase2_gate_report as p2
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.ingest import schedule as sch
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    now = datetime.now(NEW_YORK)
    specs = load_indicators()
    frame = gy.read_scorecards(SCORECARDS_CSV)
    header = SCORECARDS_REPORT.read_text(encoding="utf-8").splitlines()
    run = next((h for h in header if h.startswith("- Generated:")), "- Generated: unknown")
    source = f"`{SCORECARDS_CSV}` ({run.removeprefix('- Generated: ')})"
    lines = gy.lines(frame, specs)
    ctl = frame[frame.control != ""]
    text = gy.build_report(
        lines, gy.tier_counts(lines, frame), gy.control_lines(frame),
        int((ctl.status != "tested").sum()),
        gy.waiting(pd.read_csv(REGISTRY_CSV, dtype=str), specs), source, now,
    )  # fmt: skip

    con = connect(Settings().data_dir / "second_derivative.duckdb")
    runs = sch.read_runs(con)
    con.close()
    health, verdict = p2.health_check(runs, args.end)
    checks = [
        health,
        *p2.score_checks(load_scores(specs, load_categories())),
        p2.Check("Graveyard report produced", bool(text), f"`{GRAVEYARD_REPORT}`"),
    ]
    # Build both before writing either: each stamps the git hash, and a report written first
    # would mark the second one's hash "-dirty".
    gate = p2.build_report(checks, verdict, runs, now)
    _write(GRAVEYARD_REPORT, text)
    _write(PHASE2_GATE_REPORT, gate)
    return 0 if all(c.met for c in checks) else 1


def _vol_data(args: argparse.Namespace) -> int:
    """`sd vol-data [--update]`: VXO and the scheduled-event calendar (public data, market
    store; phase 3d step 1)."""
    from second_derivative.errors import ConfigError, DataError
    from second_derivative.ingest import jobs, release_calendar
    from second_derivative.ingest.config import load_datasets
    from second_derivative.ingest.http import make_session
    from second_derivative.ingest.readiness import event_spans
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    settings = Settings()
    con = connect(settings.data_dir / "second_derivative.duckdb")
    try:
        if args.update:
            key = settings.fred_api_key.get_secret_value() if settings.fred_api_key else ""
            now = datetime.now(UTC)
            ctx = jobs.Context(con, settings.data_dir, make_session(), now, key)
            try:
                for result in jobs.run(ctx, load_datasets(VOLATILITY_DATA)):
                    if result.error:
                        print(f"could not download {result.dataset}: {result.error}")
                counts = release_calendar.ingest(con, settings.data_dir, ctx.session, now, key)
            except (DataError, ConfigError) as exc:
                print(f"error: {exc}")
                return 1
            print("events stored: " + ", ".join(f"{k} {n}" for k, n in counts.items()))
        row = con.execute("SELECT count(DISTINCT period_date), min(period_date), "
                          "max(period_date) FROM observations WHERE series_id = 'fred:VXOCLS'"
                          ).fetchone()  # fmt: skip
        vxo = (f"{row[0]:,} days from {row[1]:%Y-%m-%d} to {row[2]:%Y-%m-%d}"
               if row and row[0] else "not ingested")  # fmt: skip
        print(f"VXO: {vxo}")
        print(f"Scheduled events: {event_spans(con)}")
    finally:
        con.close()
    return 0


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
    elif args.name == "events-v1":
        path, text = EVENTS_V1_REPORT, _events_v1_text(con, settings.data_dir, now)
    elif args.name == "baselines":
        import numpy as np

        from second_derivative.backtest import baselines as bl
        from second_derivative.backtest.baselines_report import build_report as baselines_report
        from second_derivative.indicators.registry import load_indicators

        snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
        study = bl.run_study(
            bl.weekly_features(con, load_indicators()),
            bl.weekly_labels(con),
            np.random.default_rng(BASELINES_SEED),
        )
        path = BASELINES_REPORT
        text = baselines_report(study, now, str(snapshot[0]) if snapshot else "—")
    else:
        datasets = load_datasets() + load_datasets(VOLATILITY_DATA)
        path, text = READINESS_REPORT, build_report(con, datasets, now.date(), now)
    con.close()
    return _write(path, text)


def _events_v1_text(con: "duckdb.DuckDBPyConnection", data_dir: Path, now: datetime) -> str:
    import pandas as pd

    from second_derivative.analog import library as lib
    from second_derivative.backtest import events_v1_report as ev
    from second_derivative.errors import DataError
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.provenance import matching_cache
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.store.asof import asof

    cache = matching_cache(data_dir / "derived" / "scores", lib.SCORE_CACHE_INPUTS)
    if cache is None:
        raise DataError("no score cache matches the current code: run `uv run sd readouts`")

    def closes(series: str) -> pd.Series:
        s = asof(con, series, now.date())["value"]
        s.index = pd.DatetimeIndex(s.index).as_unit("s")
        return s

    spx, ndx = closes("yahoo:^GSPC:close"), closes("yahoo:^IXIC:close")
    usrec = asof(con, "fred:USREC", now.date())["value"]
    usrec.index = pd.DatetimeIndex(usrec.index)
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    cfg = load_scores(load_indicators(), load_categories())
    episodes = lib.build_episodes("spx", spx, usrec) + lib.build_episodes("ixic", ndx, usrec)
    inputs = ev.Inputs(
        spx=spx, ndx=ndx, usrec=usrec,
        scores=lib.read_score_cache(cache), cache=cache.name,
        tags=lib.load_tags(episodes),
        fragile_cutoff_pct=cfg.readouts.fragile_cutoff_pct,
        as_of=now.date(), generated_at=now,
        snapshot=str(snapshot[0]) if snapshot else "—",
    )  # fmt: skip
    return ev.build_report(inputs)


def _analog(args: argparse.Namespace) -> int:
    import pandas as pd

    from second_derivative.analog import forecast as fc
    from second_derivative.analog import library as lib
    from second_derivative.analog.match import match_week
    from second_derivative.backtest.events_v1_report import TRAINING_END, grid_of
    from second_derivative.backtest.labels import CORRECTION, drawdown_label
    from second_derivative.errors import DataError
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.provenance import matching_cache
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    if args.as_of > TRAINING_END.date():
        print(
            f"error: --as-of must be on or before {TRAINING_END:%Y-%m-%d} (the holdout is closed)"
        )
        return 2
    blend = fc.DEFAULT_BLEND if args.blend is None else args.blend
    min_sim = fc.DEFAULT_MIN_SIMILARITY if args.min_similarity is None else args.min_similarity
    settings = Settings()
    cache = matching_cache(settings.data_dir / "derived" / "scores", lib.SCORE_CACHE_INPUTS)
    if cache is None:
        print("error: no score cache matches the current code: run `uv run sd readouts`")
        return 1
    con = connect(settings.data_dir / "second_derivative.duckdb")
    try:

        def closes(series: str) -> pd.Series:
            s = asof(con, series, args.as_of)["value"]
            s.index = pd.DatetimeIndex(s.index).as_unit("s")
            return s

        spx, ndx = closes("yahoo:^GSPC:close"), closes("yahoo:^IXIC:close")
        usrec = asof(con, "fred:USREC", args.as_of)["value"]
        # Trigger tags are labels entered with hindsight against the full-history library.
        spx_all = asof(con, "yahoo:^GSPC:close", datetime.now(NEW_YORK).date())["value"]
        spx_all.index = pd.DatetimeIndex(spx_all.index).as_unit("s")
        usrec_all = asof(con, "fred:USREC", datetime.now(NEW_YORK).date())["value"]
        usrec_all.index = pd.DatetimeIndex(usrec_all.index)
    finally:
        con.close()
    usrec.index = pd.DatetimeIndex(usrec.index)
    grid = grid_of(spx)
    as_of = pd.Timestamp(grid[-1])
    panel = lib.read_score_cache(cache)
    cutoff = load_scores(load_indicators(), load_categories()).readouts.fragile_cutoff_pct
    try:
        tags = lib.load_tags(lib.build_episodes("spx", spx_all, usrec_all))
        label = drawdown_label(spx, ndx, CORRECTION, 12)
        label.index = pd.DatetimeIndex(label.index).as_unit("s")
        score = panel["correction_risk"].loc[:as_of]
        runs = lib.warning_runs(score, label.reindex(score.index), cutoff)
        m = match_week(
            panel, as_of, spx, usrec, grid, tags, fc.near_miss_weeks(runs, grid), blend, min_sim
        )
    except DataError as exc:
        print(f"error: {exc}")
        return 1
    print(fc.render(m.forecast, as_of, m.n_candidates, blend, min_sim, m.differences, m.benchmark))
    return 0


def _sector_analog(args: argparse.Namespace) -> int:
    import duckdb
    import numpy as np
    import pandas as pd

    from second_derivative.analog import forecast as fc
    from second_derivative.analog import gate as gt
    from second_derivative.analog import library as lib
    from second_derivative.analog import sector as sa
    from second_derivative.backtest import sector_scorecards as scs
    from second_derivative.errors import DataError
    from second_derivative.indicators.registry import SECTOR, load_indicators
    from second_derivative.indicators.schema import SectorScore
    from second_derivative.provenance import matching_cache
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.sectors import inputs as si
    from second_derivative.sectors import labels as sl
    from second_derivative.sectors import scores as ss
    from second_derivative.sectors.registry import load_sectors, load_thresholds
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    if args.as_of > scs.TRAINING_END:
        print(f"error: --as-of must be on or before {scs.TRAINING_END} (the holdout is closed)")
        return 2
    by_id = {c.id: c for c in scs.testable(load_sectors())}
    cfg_sector = by_id.get(args.sector)
    if cfg_sector is None:
        print(f"error: --sector must be one of the tested sectors: {', '.join(sorted(by_id))}")
        return 2
    blend = fc.DEFAULT_BLEND if args.blend is None else args.blend
    min_sim = fc.DEFAULT_MIN_SIMILARITY if args.min_similarity is None else args.min_similarity
    settings = Settings()
    derived = settings.data_dir / "derived"
    mk_dir = matching_cache(derived / "scores", lib.SCORE_CACHE_INPUTS)
    sec_dir = matching_cache(derived / "sector_scores",
                             (*lib.SCORE_CACHE_INPUTS, *SECTOR_SCORE_CACHE_INPUTS))  # fmt: skip
    if mk_dir is None or sec_dir is None:
        print("error: no score cache matches the current code: run `uv run sd readouts` and "
              "`uv run sd sector-scores`")  # fmt: skip
        return 1
    specs = load_indicators(scopes=SECTOR)
    cfg = ss.load_config(specs)
    table = load_categories()
    market = lib.read_score_cache(mk_dir, ("correction_risk", "bottoming", "rebound"))
    designs = {}
    for score in sa.SECTOR_SCORES:
        frame_cols = duckdb.read_parquet(str(sec_dir / f"{args.sector}__{score}.parquet")).columns
        own = [c.removeprefix("pct:") for c in frame_cols
               if c.startswith("pct:") and not c.startswith("pct:market:")]  # fmt: skip
        source = ss.MARKET_SOURCE[score]
        cats = [c.removeprefix("market:") for c in ss.market_inputs(market, source).columns]
        s: SectorScore = score  # type: ignore[assignment]  # one of SECTOR_SCORES
        designs[score] = ss.design(cfg_sector, s, cfg, specs, cats, table.weights(source), own)
    features, dropped = sa.snapshot_features(designs)
    threshold = load_thresholds()[args.sector]
    con = connect(settings.data_dir / "second_derivative.duckdb")
    try:
        levels = si.sector_level(con, cfg_sector, args.as_of)
        usrec = asof(con, "fred:USREC", args.as_of)["value"]
    except DataError as exc:
        print(f"error: {args.sector}: no sector history as of {args.as_of} ({exc})")
        return 1
    finally:
        con.close()
    levels.index = pd.DatetimeIndex(levels.index).as_unit("s")
    usrec.index = pd.DatetimeIndex(usrec.index)
    try:
        panel = sa.read_sector_cache(sec_dir, args.sector)
        sa.check_duplicates(panel, dropped)
        grid = pd.DatetimeIndex(scs.grid()).as_unit("s")
        grid = grid[grid <= pd.Timestamp(args.as_of)]
        as_of = pd.Timestamp(grid[-1])
        episodes = sa.known_sector_episodes(args.sector, levels, usrec, as_of, grid,
                                            threshold / 2)  # fmt: skip
        cands = fc.candidate_matches(panel, as_of, episodes, grid, features, sa.SECTOR_SCORES)
        cutoff = load_scores(load_indicators(), table).readouts.fragile_cutoff_pct
        label = sa.weekly_label(sl.drop_label(levels, threshold, 12), grid)
        score_crs = panel["sector_correction_risk"].loc[:as_of]
        runs = lib.warning_runs(score_crs, label.reindex(score_crs.index), cutoff)
        forecast = fc.build_forecast(
            cands, episodes, {args.sector: levels}, grid, blend, min_sim,
            sa.no_tags(episodes), fc.near_miss_weeks(runs, grid),
        )  # fmt: skip
        diffs = (fc.differences(panel, as_of, list(forecast.matches["week"]), features=features)
                 if forecast else [])  # fmt: skip
        in_cands = set(cands["episode"])
        pool = [e for e in episodes if e.id in in_cands]
        benchmark = gt.base_quantiles(
            [e.id for e in pool], {e.id: gt.episode_base_outcomes(e, levels, grid) for e in pool}
        )
    except DataError as exc:
        print(f"error: {exc}")
        return 1
    bench = benchmark if np.isfinite(benchmark).all() else None
    subject = (f"{cfg_sector.name} total return, declines of {100 * threshold / 2:.1f}%+; "
               "French industry history")  # fmt: skip
    print(fc.render(forecast, as_of, len(cands), blend, min_sim, diffs, bench, subject,
                    sa.NO_SKILL, decline_types=False))  # fmt: skip
    return 0


# Code the cached analog candidate rows depend on, besides the score cache's inputs.
ANALOG_ROWS_INPUTS = (
    "src/second_derivative/analog/events.py",
    "src/second_derivative/analog/library.py",
    "src/second_derivative/analog/snapshot.py",
    "src/second_derivative/analog/trendline.py",
    "src/second_derivative/analog/forecast.py",
    "src/second_derivative/analog/gate.py",
)
PHASE3_GATE_REPORT = Path("reports/phase3_gate.md")


def _phase3_gate(args: argparse.Namespace) -> int:
    import duckdb
    import numpy as np
    import pandas as pd

    from second_derivative.analog import gate as gt
    from second_derivative.analog import library as lib
    from second_derivative.analog.events import declines_from_highs
    from second_derivative.backtest import phase3_gate_report as p3
    from second_derivative.backtest.events_v1_report import grid_of
    from second_derivative.errors import DataError
    from second_derivative.provenance import matching_cache
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    settings = Settings()
    cache = matching_cache(settings.data_dir / "derived" / "scores", lib.SCORE_CACHE_INPUTS)
    if cache is None:
        print("error: no score cache matches the current code: run `uv run sd readouts`")
        return 1
    end = gt.TRAINING_END.date()
    con = connect(settings.data_dir / "second_derivative.duckdb")
    try:
        spx = asof(con, "yahoo:^GSPC:close", end)["value"]
        usrec = asof(con, "fred:USREC", end)["value"]
        snap = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    finally:
        con.close()
    spx.index = pd.DatetimeIndex(spx.index).as_unit("s")
    usrec.index = pd.DatetimeIndex(usrec.index)
    grid = grid_of(spx)
    panel = lib.read_score_cache(cache)
    candidates = gt.gate_weeks(grid, gt.TRAINING_END)
    weeks = candidates[candidates.isin(panel.index)]

    root = settings.data_dir / "derived" / "analog_gate"
    inputs = (*lib.SCORE_CACHE_INPUTS, *ANALOG_ROWS_INPUTS)
    found = matching_cache(root, inputs)
    if found is not None and (found / "rows.parquet").exists():
        rows = duckdb.read_parquet(str(found / "rows.parquet")).df()
        skipped_df = duckdb.read_parquet(str(found / "skipped.parquet")).df()
        rows_cache = found.name
    else:
        rows, skipped = gt.gather_rows(panel, spx, usrec, grid, weeks, args.workers)
        skipped_df = pd.DataFrame(
            {"week": [w for w, _ in skipped], "reason": [r for _, r in skipped]}
        ).astype({"week": "datetime64[s]", "reason": "object"})
        code = git_hash()
        rows_cache = "not cached (dirty tree)"
        if "-dirty" not in code and " " not in code:
            folder = root / code
            folder.mkdir(parents=True, exist_ok=True)
            duckdb.from_df(rows).write_parquet(str(folder / "rows.parquet"))
            duckdb.from_df(skipped_df).write_parquet(str(folder / "skipped.parquet"))
            rows_cache = code
    for col in ("as_of", "week", "peak", "trough", "recovery", "window_start", "window_end"):
        rows[col] = pd.to_datetime(rows[col]).dt.as_unit("s")
    try:
        test = pd.DatetimeIndex(rows["as_of"].unique()).sort_values().as_unit("s")
        outcomes = pd.Series(gt.further_declines(spx, grid, test), index=test)
        folds = pd.Series(
            gt.assign_folds(test, declines_from_highs(spx, lib.MIN_DEPTH)), index=test
        )
        base = gt.base_rate_outcomes(rows, spx, grid)
        result = gt.evaluate(rows, outcomes, folds, base, np.random.default_rng(gt.SEED))
    except DataError as exc:
        print(f"error: {exc}")
        return 1
    skipped_list = [
        (pd.Timestamp(w), str(r))
        for w, r in zip(skipped_df["week"], skipped_df["reason"], strict=True)
    ]
    no_scores = candidates[~candidates.isin(panel.index)]
    skipped_list += [(pd.Timestamp(w), "no score history yet") for w in no_scores]
    text = p3.build_report(
        p3.Inputs(
            result=result, generated_at=datetime.now(NEW_YORK), cache=cache.name,
            rows_cache=rows_cache, snapshot=str(snap[0]) if snap else "—",
            candidate_weeks=len(candidates),
            skipped=skipped_list,
            censored_share=float(rows["censored"].mean()),
        )
    )  # fmt: skip
    print(f"phase-3 gate {'met' if result.passed else 'not met'}")
    return _write(PHASE3_GATE_REPORT, text)


SECTORS_REPORT = Path("reports/sectors_v1.md")
SECTOR_SCORECARDS_REPORT = Path("reports/sector_scorecards_v{batch}.md")
SECTOR_SCORECARDS_CSV = Path("reports/sector_scorecards_v{batch}.csv")


def _sector_scorecards(args: argparse.Namespace) -> int:
    import os

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    import pandas as pd

    from second_derivative.backtest import family
    from second_derivative.backtest import scorecards as scs
    from second_derivative.backtest import sector_scorecards as ss
    from second_derivative.backtest import simulated_sector_run as sr
    from second_derivative.backtest.scorecards_report import to_csv_frame
    from second_derivative.backtest.sector_scorecards_report import build_report
    from second_derivative.indicators.registry import SECTOR, load_indicators
    from second_derivative.sectors.registry import load_sectors, load_thresholds
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect
    from second_derivative.validation import scorecard as sc
    from second_derivative.validation.panel import Panel
    from second_derivative.validation.simulated_null import check_sizes

    code = code_key()
    shared = family.folder(Settings().data_dir, code)
    db = Settings().data_dir / "second_derivative.duckdb"
    sectors = load_sectors()
    tested = ss.testable(sectors)
    thresholds = load_thresholds()
    g = ss.grid()
    dates = pd.DatetimeIndex(g)
    con = connect(db)
    inputs = ss.load_sector_inputs(con, tested, thresholds, dates)
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    con.close()
    specs = load_indicators(scopes=SECTOR)
    feats = ss.features(str(db), specs, sectors, g, args.workers)
    every: dict[tuple[str, str], Panel | str] = {
        (i, str(score)): ss.build_panel(spec, score, feats, inputs, dates)
        for i, spec in specs.items()
        for score in sorted({k for signs in spec.sector_feeds.values() for k in signs})
    }
    panels = {k: p for k, p in every.items() if ss.in_batch(*k, args.batch)}
    settings, by_tier = scs.frozen_settings()
    # Owner, 2026-12-03: both sector batches stop the LOEO check at the first breaking window.
    import dataclasses

    settings = dataclasses.replace(settings, loeo_first_break=True)
    # Saved work is reused only by the same code.
    name = "sector_scorecards" if args.batch == 1 else f"sector_scorecards_v{args.batch}"
    saved = Settings().data_dir / "checkpoints"
    checkpoint = saved / name / str(code)
    # One set of paths for both batches: the second batch finds the first one's saved.
    con = connect(db)
    study = sr.build_study(con, every, specs, tested, thresholds, by_tier, settings, args.seed)
    con.close()
    paths = saved / "simulated_sectors" / str(code)
    nulls = sr.run_study(study, args.workers, paths)
    check_sizes({k: n.aucs for k, n in nulls.items()})  # before a real card is compared with a path
    cards = ss.run_all(panels, specs, inputs, dates, settings, by_tier, args.seed, args.workers,
                       checkpoint, ss.BATCH_CONTROL_SCORES[args.batch], nulls)  # fmt: skip
    run = f"sectors-{args.batch}"
    family.save(shared, run, cards)
    frame = sc.finish(cards, family.others(shared, run))
    notes = {k: (v if isinstance(v, str) else v[2]) for k, v in feats.items()}
    text = build_report(
        frame, settings, args.seed, by_tier, sectors, thresholds, notes,
        datetime.now(NEW_YORK), f"{snapshot[0] if snapshot else '-'}; {family.label(shared)}",
        args.batch,
    )  # fmt: skip
    csv_path = Path(str(SECTOR_SCORECARDS_CSV).format(batch=args.batch))
    to_csv_frame(frame).to_csv(csv_path, index=False, float_format="%.6g")
    return _write(Path(str(SECTOR_SCORECARDS_REPORT).format(batch=args.batch)), text)


SECTOR_SCORES_REPORT = Path("reports/sector_scores_v1.md")
# What the sector score cache depends on besides the market score cache's inputs: the sector
# code and configs (§15.6: a change to any of them invalidates the cache).
SECTOR_SCORE_CACHE_INPUTS = (
    "src/second_derivative/sectors",
    "src/second_derivative/backtest/sector_features.py",
    "src/second_derivative/backtest/sector_scorecards.py",
    "src/second_derivative/backtest/sector_scores_report.py",
    "src/second_derivative/backtest/features.py",
    "config/sectors",
    "config/sector_labels.yaml",
    "config/sector_scores.yaml",
)


def _sector_scores(args: argparse.Namespace) -> int:
    import os

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    import tempfile

    import pandas as pd

    from second_derivative.analog import library as lib
    from second_derivative.backtest import sector_scorecards as scs
    from second_derivative.backtest import sector_scores_report as rep
    from second_derivative.errors import DataError
    from second_derivative.indicators.registry import SECTOR, load_indicators
    from second_derivative.provenance import matching_cache
    from second_derivative.scores.config import load_categories
    from second_derivative.sectors import inputs as si
    from second_derivative.sectors import scores as ss
    from second_derivative.sectors.registry import load_sectors
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    data_dir = Settings().data_dir
    db = data_dir / "second_derivative.duckdb"
    found = matching_cache(data_dir / "derived" / "scores", lib.SCORE_CACHE_INPUTS)
    if found is None:
        raise DataError("no market score cache matches this code: run `uv run sd readouts`")
    market = lib.read_score_cache(found, ("correction_risk", "bottoming", "rebound"))
    sectors = load_sectors()
    tested = scs.testable(sectors)
    specs = load_indicators(scopes=SECTOR)
    cfg = ss.load_config(specs)
    table = load_categories()
    g = scs.grid()
    dates = pd.DatetimeIndex(g).as_unit("s")
    con = connect(db)
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    shares = pd.DataFrame(
        {c.id: si.crowding_series(con, "market_value_share", c, scs.LABEL_DATE) for c in tested}
    )
    con.close()
    shares.index = pd.DatetimeIndex(shares.index).as_unit("s")
    members = {i for ids in cfg.members.values() for i in ids}
    feats = scs.features(str(db), {i: specs[i] for i in members}, sectors, g, args.workers)
    code = git_hash()
    tmp = tempfile.TemporaryDirectory()
    clean = "-dirty" not in code and " " not in code
    cache = data_dir / "derived" / "sector_scores" / code if clean else Path(tmp.name)
    runs: dict[tuple[str, str], ss.SectorRun] = {}
    for c in tested:
        for score in rep.SCORES:
            d, x = rep.inputs(c, score, cfg, specs, market, table, feats, dates)
            live = ss.run(d, x, cfg.min_rank_weeks, c.id, score)
            path = cache / f"{c.id}__{score}.parquet"
            ss.save(live, path)
            back = ss.load(path, d, c.id, score)
            pd.testing.assert_series_equal(back.published, live.published, check_freq=False)
            pd.testing.assert_frame_equal(back.comp.parts, live.comp.parts, check_freq=False)
            for share in (0.4, 0.7, 0.9):
                n = int(len(x) * share)
                short = ss.run(d, x.iloc[:n], cfg.min_rank_weeks, c.id, score)
                pd.testing.assert_series_equal(short.published, live.published.iloc[:n],
                                               check_freq=False)  # fmt: skip
            runs[(c.id, score)] = back
    tmp.cleanup()
    crs = pd.DataFrame({c.id: runs[(c.id, "sector_correction_risk")].published for c in tested})
    check = rep.consistency(crs, shares, market["correction_risk"])
    checks = [
        f"{len(runs)} scores ({len(tested)} sectors x {len(rep.SCORES)}) read back from the "
        "cache equal the live run",
        "inputs cut at 40%, 70% and 90% of the weeks give the same published score up to the cut",
    ]
    text = rep.build_report(runs, check, sectors, checks, datetime.now(NEW_YORK),
                            str(snapshot[0]) if snapshot else "-", found.name)  # fmt: skip
    return _write(SECTOR_SCORES_REPORT, text)


PHASE3B_GATE_REPORT = Path("reports/phase3b_gate.md")


def _phase3b_gate() -> int:
    import duckdb
    import numpy as np
    import pandas as pd

    from second_derivative.analog import library as lib
    from second_derivative.backtest import baselines as bl
    from second_derivative.backtest import sector_gate as sg
    from second_derivative.backtest import sector_scorecards as scs
    from second_derivative.errors import DataError
    from second_derivative.indicators.registry import SECTOR, load_indicators
    from second_derivative.indicators.schema import SectorScore
    from second_derivative.provenance import matching_cache
    from second_derivative.scores.composite import Member
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.sectors import inputs as si
    from second_derivative.sectors import scores as ss
    from second_derivative.sectors.registry import load_sectors, load_thresholds
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    data_dir = Settings().data_dir
    mk_dir = matching_cache(data_dir / "derived" / "scores", lib.SCORE_CACHE_INPUTS)
    if mk_dir is None:
        raise DataError("no market score cache matches this code: run `uv run sd readouts`")
    sec_dir = matching_cache(data_dir / "derived" / "sector_scores",
                             (*lib.SCORE_CACHE_INPUTS, *SECTOR_SCORE_CACHE_INPUTS))  # fmt: skip
    if sec_dir is None:
        raise DataError("no sector score cache matches this code: run `uv run sd sector-scores`")
    specs = load_indicators()
    sector_specs = load_indicators(scopes=SECTOR)
    table = load_categories()
    weights = table.weights("correction_risk")
    ids = load_scores(specs, table).display("correction_risk").members
    members = tuple(Member(i, specs[i].category, int(specs[i].feeds["correction_risk"]))
                    for i in ids)  # fmt: skip
    # Market Correction Risk and its member percentiles, as cached each week.
    raw = duckdb.read_parquet(str(mk_dir / "correction_risk.parquet")).df().set_index("week")
    raw.index = pd.DatetimeIndex(raw.index).as_unit("s")
    pct = raw[[f"pct:{i}" for i in ids]].rename(columns=lambda c: c.removeprefix("pct:"))
    full = sg.market_categories(pct, members, weights)
    cached = raw[[c for c in raw.columns if c.startswith("cat:")]]
    cached = cached.rename(columns=lambda c: f"market:{c.removeprefix('cat:')}")
    pd.testing.assert_frame_equal(full[cached.columns], cached.astype("float64"),
                                  check_names=False, check_freq=False)  # fmt: skip
    la_market = [i for i in ids if specs[i].lookahead_risk]
    clean_market = sg.market_categories(pct, members, weights, la_market)
    cats = [c.removeprefix("market:") for c in cached.columns]
    priors = table.weights("correction_risk")
    cfg = ss.load_config(sector_specs)
    sectors = load_sectors()
    tested = scs.testable(sectors)
    thresholds = load_thresholds()
    dates = pd.DatetimeIndex(bl.grid()).as_unit("s")
    con = connect(data_dir / "second_derivative.duckdb")
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    sector_dates = pd.DatetimeIndex(scs.grid()).as_unit("s")
    inputs = scs.load_sector_inputs(con, tested, thresholds, sector_dates)
    market_level = si.market_level(con, scs.LABEL_DATE)
    levels = {c.id: si.sector_level(con, c, scs.LABEL_DATE) for c in tested}
    con.close()
    market_score = raw["score"].astype("float64").reindex(dates)
    score: SectorScore = "sector_correction_risk"
    la_sector: list[str] = []
    results = []
    rng = np.random.default_rng(BASELINES_SEED)
    for c in tested:
        path = sec_dir / f"{c.id}__{score}.parquet"
        frame = duckdb.read_parquet(str(path)).df()
        have = [k.removeprefix("pct:") for k in frame.columns if k.startswith("pct:")]
        own = [k for k in have if not k.startswith("market:")]
        d = ss.design(c, score, cfg, sector_specs, cats, priors, own)
        run = ss.load(path, d, c.id, score)
        again = ss.run(d, run.pct, cfg.min_rank_weeks, c.id, score)
        pd.testing.assert_series_equal(again.published, run.published, check_freq=False)
        clean, drop = sg.without_lookahead(c, score, cfg, sector_specs, cats, priors, run,
                                           clean_market)  # fmt: skip
        la_sector += drop
        feats = sg.gate_features(run.published, clean.published, levels[c.id], market_level,
                                 market_score, dates)  # fmt: skip
        y = pd.Series(inputs[c.id].labels[score], index=sector_dates).reindex(dates)
        _, out = sg.study(c.id, y, feats, rng)
        results += out
    text = sg.build_report(
        results, {c.id: c.name for c in tested}, sorted({*la_market, *la_sector}),
        datetime.now(NEW_YORK), str(snapshot[0]) if snapshot else "-", mk_dir.name[:7],
        sec_dir.name[:7],
    )  # fmt: skip
    return _write(PHASE3B_GATE_REPORT, text)


def _sectors() -> int:
    import pandas as pd
    import yaml

    from second_derivative.backtest import sectors_report as sr
    from second_derivative.errors import DataError
    from second_derivative.sectors import history as hist
    from second_derivative.sectors import registry as sector_registry
    from second_derivative.sectors.registry import load_sectors
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    now = datetime.now(NEW_YORK)
    con = connect(Settings().data_dir / "second_derivative.duckdb")

    def series(sid: str) -> pd.Series:
        s = asof(con, sid, now.date())["value"]
        s.index = pd.DatetimeIndex(s.index)
        return s

    def frame(dataset: str, industries: Sequence[str]) -> pd.DataFrame:
        return pd.DataFrame({i: series(f"french:{dataset}:{i}") for i in industries})

    sectors = load_sectors()
    levels = {}
    for cfg in sectors:
        weights = hist.monthly_weights(
            frame("49_Industry_Portfolios", cfg.industries),
            frame("49_Industry_Portfolios_avg_size", cfg.industries),
        )
        daily = frame("49_Industry_Portfolios_daily", cfg.industries)
        levels[cfg.id] = hist.total_return_index(hist.sector_returns(daily, weights))
    factors = "french:F-F_Research_Data_Factors_daily"
    market = hist.total_return_index(
        hist.market_returns(series(f"{factors}:Mkt-RF"), series(f"{factors}:RF"))
    )
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    inputs = sr.Inputs(
        sectors=sectors, levels=levels, market=market,
        spx=series("yahoo:^GSPC:close"), usrec=series("fred:USREC"),
        generated_at=now, snapshot=str(snapshot[0]) if snapshot else "—",
    )  # fmt: skip
    con.close()
    rows = sr.summarise(inputs)
    config = sr.thresholds_config(inputs, rows)
    path = sector_registry.THRESHOLDS_PATH
    if path.exists():
        # Frozen: a rerun must reproduce the thresholds, never change them.
        frozen = sector_registry.load_thresholds(path)
        now_t = {r.cfg.id: round(r.threshold_spx, 2) for r in rows}
        if frozen != now_t:
            raise DataError(f"{path}: frozen thresholds differ from the recomputed ones: "
                            f"{frozen} vs {now_t}")  # fmt: skip
    else:
        path.write_text(
            "# Sector Correction Risk thresholds T_s (spec/09b, phase 3b step 1).\n"
            "# Generated by `uv run sd sectors`; frozen before any sector indicator is tested.\n"
            + yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        print(f"wrote {path}")
    return _write(SECTORS_REPORT, sr.build_report(inputs, rows))


def _write(path: Path, text: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")
    return 0


VOL_WALKFORWARD_REPORT = Path("reports/volatility_walkforward.md")


def _vol_setup(
    con: "duckdb.DuckDBPyConnection",
) -> tuple["VolatilityConfig", "fc.WalkForward", "pd.DataFrame", str, int, "fc.Inputs"]:
    """Run the pre-2000 walk-forward: config, result, weekly inputs, score cache, proxy rows,
    inputs."""
    import pandas as pd

    from second_derivative.analog.library import SCORE_CACHE_INPUTS
    from second_derivative.conventions.calendar import trading_days, weekly_grid
    from second_derivative.errors import DataError
    from second_derivative.provenance import matching_cache
    from second_derivative.settings import Settings
    from second_derivative.volatility import forecast as fc
    from second_derivative.volatility.config import load_volatility_config

    cache = matching_cache(Settings().data_dir / "derived" / "scores", SCORE_CACHE_INPUTS)
    if cache is None:
        raise DataError("no market score cache for this code: run `uv run sd readouts` first")
    cfg = load_volatility_config()
    mood_grid = weekly_grid(date(1986, 1, 1), fc.TRAINING_END)
    weekly = fc.weekly_from_cache(con, cache, mood_grid)
    sessions = pd.DatetimeIndex(trading_days(date(1928, 1, 3), fc.TRAINING_END)).as_unit("s")
    inputs = fc.load_inputs(
        con, fc.TRAINING_END, weekly, sessions[sessions >= pd.Timestamp("1986-01-01")]
    )
    proxy = inputs.implied["proxy"] & inputs.implied["implied_pct"].notna()
    wf = fc.walk_forward(inputs, cfg, sessions)
    return cfg, wf, weekly, cache.name[:7], int(proxy.sum()), inputs


def _vol_walkforward(args: argparse.Namespace) -> int:
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect
    from second_derivative.volatility import forecast as fc
    from second_derivative.volatility import report as vr

    con = connect(Settings().data_dir / "second_derivative.duckdb")
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    cfg, wf, _, cache, proxy_rows, _ = _vol_setup(con)
    con.close()
    selections = {d: fc.select(wf.forecasts[d], d) for d in cfg.windows_calendar_days}
    text = vr.build_report(
        wf, selections, cfg, proxy_rows, datetime.now(NEW_YORK),
        str(snapshot[0]) if snapshot else "-", cache,
    )  # fmt: skip
    return _write(VOL_WALKFORWARD_REPORT, text)


VOL_GATE_REPORT = Path("reports/volatility_gate.md")


def _volatility_gate(args: argparse.Namespace) -> int:
    import numpy as np
    import pandas as pd

    from second_derivative.conventions.calendar import trading_days
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect
    from second_derivative.volatility import daily as vd
    from second_derivative.volatility import evaluate as ev
    from second_derivative.volatility import forecast as fc
    from second_derivative.volatility import gate as vg
    from second_derivative.volatility import gate_report as gr

    con = connect(Settings().data_dir / "second_derivative.duckdb")
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    cfg, wf, _, cache, _, inputs = _vol_setup(con)
    con.close()
    frozen = vd.frozen_from(wf, cfg)
    published = {d: c.published for d, c in frozen.chosen.items()}
    dm = vg.benchmark_tests(wf.forecasts, published)
    cov = vg.coverage_tests(wf.forecasts, published)
    grades = {d: vg.grade(wf.forecasts[d], published[d], d, cov) for d in published}
    others = [m for m in (*fc.LADDER[3:], *fc.BRANCHES)]
    against, conditions, misses = [], {}, {}
    for days, frame in wf.forecasts.items():
        common = fc.common_rows(frame, (*fc.LADDER, *fc.BRANCHES))
        target = common["target"].to_numpy()
        rest = [m for m in others if m != published[days]]
        best = min(
            rest, key=lambda m: float(np.mean(ev.qlike(target, common[f"{m}:mean"].to_numpy())))
        )
        h = fc.DM_HORIZON_SESSIONS[days]
        up, down = (
            fc.compare(common, best, "vol_implied", h),
            fc.compare(common, "vol_implied", best, h),
        )
        against.append({
            "window": days, "rung": best, "qlike": up.mean_qlike_upper,
            "qlike_implied": up.mean_qlike_lower,
            "skill": 1.0 - up.mean_qlike_upper / up.mean_qlike_lower,
            "p_rung": up.p_upper_better, "p_implied": down.p_upper_better,
        })  # fmt: skip
        events = fc.event_counts(inputs.events, pd.DatetimeIndex(common.index), days)
        models = [published[days], "vol_ewma", "vol_garch", best]
        conditions[days] = vg.condition_table(frame, published[days], models, events)
        misses[days] = vg.largest_misses(
            frame, published[days], days, inputs.implied["implied_pct"]
        )
    sessions = pd.DatetimeIndex(trading_days(date(1990, 1, 2), fc.TRAINING_END)).as_unit("s")
    dates = vg.grading_dates(sessions)
    garch = {y: wf.fits[y].garch for y in sorted({d.year for d in dates})}
    table = vg.calculator_table(dates, inputs, wf.forecasts, published, garch, cfg)
    text = gr.build_report(
        gr.GateInputs(
            published=published, dm=dm, coverage=cov, grades=grades,
            against_implied=pd.DataFrame(against), conditions=conditions, misses=misses,
            cells=vg.score_cells(table),
            reliability={m: vg.reliability(table, m) for m in ("model", "implied", "ewma")},
            calculator_dates=len(dates),
        ),
        datetime.now(NEW_YORK), str(snapshot[0]) if snapshot else "-", cache,
    )  # fmt: skip
    return _write(VOL_GATE_REPORT, text)


def _vol_frozen(con: "duckdb.DuckDBPyConnection") -> "vd.Frozen":
    """Return the walk-forward summary from its cache, building it on a miss (~3 min)."""
    from second_derivative.provenance import matching_cache
    from second_derivative.settings import Settings
    from second_derivative.volatility import daily as vd

    root = Settings().data_dir / "derived" / "vol"
    cache = matching_cache(root, vd.VOL_CACHE_INPUTS)
    code = git_hash()
    if cache is None and "-dirty" not in code and " " not in code:
        cache = root / code

    def build() -> "vd.Frozen":
        cfg, wf, _, _, _, _ = _vol_setup(con)
        return vd.frozen_from(wf, cfg)

    return vd.load_or_build(cache, build)


def _vol_weekly(con: "duckdb.DuckDBPyConnection", as_of: date) -> "pd.DataFrame":
    """Return the weekly inputs a reading as of `as_of` needs."""
    from second_derivative.analog.library import SCORE_CACHE_INPUTS
    from second_derivative.conventions.calendar import weekly_grid
    from second_derivative.provenance import matching_cache
    from second_derivative.settings import Settings
    from second_derivative.volatility import forecast as fc

    if as_of > fc.TRAINING_END:
        return fc.mood_only_weekly(con, weekly_grid(as_of - timedelta(days=13), as_of))
    cache = matching_cache(Settings().data_dir / "derived" / "scores", SCORE_CACHE_INPUTS)
    if cache is None:
        from second_derivative.errors import DataError

        raise DataError("no market score cache for this code: run `uv run sd readouts` first")
    return fc.weekly_from_cache(con, cache, weekly_grid(date(1986, 1, 1), fc.TRAINING_END))


def _vol(args: argparse.Namespace) -> int:
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect
    from second_derivative.volatility import daily as vd
    from second_derivative.volatility import implied as vi
    from second_derivative.volatility import touch as vt
    from second_derivative.volatility.config import load_volatility_config

    as_of: date = args.as_of
    if (args.level is None) != (args.by is None):
        raise SystemExit("--level and --by go together")
    con = connect(Settings().data_dir / "second_derivative.duckdb")
    try:
        frozen = _vol_frozen(con)
        r = vd.reading(con, as_of, load_volatility_config(), frozen, _vol_weekly(con, as_of))
    finally:
        con.close()
    lines = vi.outlook_lines(as_of, r.fit_made, r.windows)
    if r.option is None:
        lines.append("Option-priced chances: an implied index is missing; not shown.")
    else:
        lines += vt.grid_lines(r.model, r.option)
        if args.level is not None:
            lines += vt.level_lines(r.model, r.option, args.level, args.by)
    for line in lines:
        print(line)
    return 0


def _vol_daily(args: argparse.Namespace) -> int:
    from second_derivative import livelog
    from second_derivative.alerts import email
    from second_derivative.conventions.calendar import is_trading_day
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect
    from second_derivative.volatility import daily as vd
    from second_derivative.volatility import forecast as fc
    from second_derivative.volatility.config import load_volatility_config

    settings = Settings()
    as_of: date = args.as_of or datetime.now(NEW_YORK).date()
    if not is_trading_day(as_of):
        print(f"{as_of}: not a trading day; no reading")
        return 0
    if as_of <= fc.TRAINING_END:
        raise SystemExit("live readings are for dates after 1999 only")
    log = livelog.log_path(settings.data_dir)
    surface = vd.surface_path(settings.data_dir, as_of)
    logged = livelog.find(log, vd.LIVE_KIND, as_of)
    if logged is not None:
        # A logged reading is final: never recomputed, and its surface must be the one logged.
        vd.check_surface(surface, logged)
        print(f"{as_of}: volatility reading already logged (entry {logged['seq']}); unchanged")
        return 0
    try:
        con = connect(settings.data_dir / "second_derivative.duckdb")
        try:
            frozen = _vol_frozen(con)
            r = vd.reading(con, as_of, load_volatility_config(), frozen, _vol_weekly(con, as_of))
        finally:
            con.close()
        sha = vd.save_surfaces(surface, r)
        entry, _ = livelog.append(
            log, vd.LIVE_KIND, as_of, vd.payload(r, sha), datetime.now(UTC), git_hash()
        )
    except Exception as exc:
        smtp = email.smtp_config(settings)
        if smtp is not None:
            body = f"sd vol-daily failed for {as_of}: {type(exc).__name__}: {exc}"
            email.send(smtp, email.build_message(smtp, "Second Derivative: vol-daily failed", body))
        raise
    print(f"{as_of}: volatility reading logged, entry {entry['seq']}; surfaces {sha[:12]}")
    return 0


PHASE3C_GATE_REPORT = Path("reports/phase3c_gate.md")


def _phase3c_gate(args: argparse.Namespace) -> int:
    import duckdb
    import numpy as np
    import pandas as pd

    from second_derivative.analog import library as lib
    from second_derivative.backtest import baselines as bl
    from second_derivative.backtest import portfolio_gate as pg
    from second_derivative.errors import DataError
    from second_derivative.portfolio import engine as en
    from second_derivative.portfolio import model as pm
    from second_derivative.portfolio import returns as pr
    from second_derivative.portfolio.config import load_model_portfolios
    from second_derivative.provenance import matching_cache
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    data_dir = Settings().data_dir
    mk_dir = matching_cache(data_dir / "derived" / "scores", lib.SCORE_CACHE_INPUTS)
    if mk_dir is None:
        raise DataError("no market score cache matches this code: run `uv run sd readouts`")
    raw = duckdb.read_parquet(str(mk_dir / "correction_risk.parquet")).df().set_index("week")
    raw.index = pd.DatetimeIndex(raw.index).as_unit("s")
    cfg = load_model_portfolios()
    shown = cfg.shown()
    portfolios = (*shown, pg.MARKET_INDEX)
    spread = cfg.financing.loan_spread_pct_points
    end = pd.Timestamp(bl.TRAINING_END)
    con = connect(data_dir / "second_derivative.duckdb")
    try:
        snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
        labels = bl.weekly_labels(con)
        assets_end = pr.asset_returns(con, bl.TRAINING_END)
        closes = asof(con, pr.SP500, bl.TRAINING_END)["value"]
        origins = pg.origin_dates(pd.DatetimeIndex(assets_end.index), end)
        loaded = []
        for o in origins:
            try:
                bill = pr.bill_rate_pct(con, o.date())
            except DataError:
                bill = float("nan")  # no bill rate published yet (before 1934)
            loaded.append((o, pr.asset_returns(con, o.date()), bill))
    finally:
        con.close()
    # Correction Risk's walk-forward probability, as mapped in the phase-1 gate.
    dates = pd.DatetimeIndex(bl.grid()).as_unit("s")
    x = raw["score"].astype("float64").reindex(dates).to_numpy()
    y = labels["correction_risk"].to_numpy(dtype="float64")
    prob = pd.Series(bl.walk_forward(x, y, dates).prob, index=dates)
    week = dates.searchsorted(pd.DatetimeIndex([o for o, _, _ in loaded]), side="right") - 1
    inputs = [
        pg.OriginInput(o, a, bill, float(prob.iloc[w]) if w >= 0 else float("nan"))
        for (o, a, bill), w in zip(loaded, week, strict=True)
    ]
    day_lab, day_ends = pg.day_labels(closes)
    settings = en.EngineSettings()
    ctx = pg.Context(
        realised={p.id: pm.portfolio_returns(assets_end, p, spread) for p in portfolios},
        labels=day_lab,
        label_ends=day_ends,
        walk=pg.walk_drawdowns(
            settings.paths, list(en.HORIZONS.values()), np.random.default_rng(en.DEFAULT_SEED)
        ),
        spread_pct_points=spread,
        conditioned=tuple(p.id for p in shown),
        bonds=tuple(p.id for p in shown if "treasury_10y" in p.weights),
        settings=settings,
        seed=en.DEFAULT_SEED,
    )
    frame, notes = pg.run(inputs, portfolios, ctx, args.workers)
    text = pg.build_report(
        frame, {p.id: p.name for p in portfolios}, [p.id for p in shown], notes,
        datetime.now(NEW_YORK), str(snapshot[0]) if snapshot else "-", mk_dir.name[:7],
    )  # fmt: skip
    # The CSV is written after the report text, so the git hash in it is not `-dirty`.
    frame.to_csv(PHASE3C_GATE_REPORT.with_suffix(".csv"), index=False, float_format="%.6g")
    return _write(PHASE3C_GATE_REPORT, text)


def _portfolio_replay(args: argparse.Namespace) -> int:
    from second_derivative.backtest.sector_scorecards import TRAINING_END
    from second_derivative.errors import DataError
    from second_derivative.portfolio import margin as mg
    from second_derivative.portfolio import replay as rp
    from second_derivative.portfolio import returns as pr
    from second_derivative.portfolio.config import load_model_portfolios
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    if args.as_of > TRAINING_END:
        print(f"error: --as-of must be on or before {TRAINING_END} (the holdout is closed)")
        return 2
    cfg = load_model_portfolios()
    con = connect(Settings().data_dir / "second_derivative.duckdb")
    try:
        assets = pr.asset_returns(con, args.as_of)
        close = asof(con, pr.SP500, args.as_of)["value"]
        low = asof(con, pr.SP500_LOW, args.as_of)["value"]
    except DataError as exc:
        print(f"error: {exc}")
        return 1
    finally:
        con.close()
    spread = cfg.financing.loan_spread_pct_points
    print(f"Past S&P 500 declines of 10%+ (from a high, recovered by {args.as_of}) replayed on "
          "each model portfolio, set up at the peak close and run to the trough; training "
          "data only")  # fmt: skip
    for p in cfg.shown():
        reps = rp.replay_all(assets, p, spread, close, low, args.as_of)
        print(f"  {p.id} ({p.name}): {len(reps)} declines its history covers")
        for x in reps:
            line = (f"    {x.peak:%Y-%m-%d} to {x.trough:%Y-%m-%d}  S&P 500 -{x.index_depth:4.1%}"
                    f"  portfolio worst {x.worst_drawdown:5.1%}, "
                    f"at the trough {x.end_return:+6.1%}")  # fmt: skip
            if x.first_breach_day:
                parts = []
                for m in (mg.MAINTENANCE, mg.HOUSE_STRESS):
                    day = x.first_breach_day[m]
                    hit = f"liquidated day {day}" if day is not None else "no liquidation"
                    parts.append(f"{m:.0%}: {hit}, lowest cushion {x.lowest_cushion[m]:.0%}")
                line += "  |  " + "; ".join(parts)
                if not x.intraday_lows:
                    line += " (closes only, before 1962)"
            print(line)
    print("Information only. Not investment advice.")
    return 0


def _portfolio_outlook(args: argparse.Namespace) -> int:
    import pandas as pd

    from second_derivative.backtest import portfolio_gate as pg
    from second_derivative.backtest.sector_scorecards import TRAINING_END
    from second_derivative.errors import DataError
    from second_derivative.portfolio import engine as en
    from second_derivative.portfolio import margin as mg
    from second_derivative.portfolio import returns as pr
    from second_derivative.portfolio.config import ModelPortfolio, load_model_portfolios
    from second_derivative.settings import Settings
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    if args.as_of > TRAINING_END:
        print(f"error: --as-of must be on or before {TRAINING_END} (the holdout is closed)")
        return 2
    cfg = load_model_portfolios()
    con = connect(Settings().data_dir / "second_derivative.duckdb")
    try:
        assets = pr.asset_returns(con, args.as_of)
        bill = pr.bill_rate_pct(con, args.as_of)
        lows = mg.excursions(asof(con, pr.SP500, args.as_of)["value"],
                             asof(con, pr.SP500_LOW, args.as_of)["value"], args.as_of,
                             en.EngineSettings().ewma_lambda)  # fmt: skip
    except DataError as exc:
        print(f"error: {exc}")
        return 1
    finally:
        con.close()
    index = ModelPortfolio(id="sp500_index", name="S&P 500 (price, the market drawdown outlook)",
                           weights={"sp500_price": 1.0}, leverage=1.0, shown=True)  # fmt: skip
    spread = cfg.financing.loan_spread_pct_points
    print(f"Drawdown outlook as of {args.as_of}: unconditioned engine (volatility-filtered "
          "historical simulation), not conditioned on any score; training data only")  # fmt: skip
    print("Worst drop from the start or any later high within the horizon; median / 1 in 4 / "
          "1 in 10 / 1 in 20 paths; chance of a 20% drawdown")  # fmt: skip
    gate_csv = PHASE3C_GATE_REPORT.with_suffix(".csv")
    gate_cells = (
        pg.cells(pd.read_csv(gate_csv, parse_dates=["origin"]), pg.ENGINE)
        if gate_csv.exists()
        else []
    )
    if not gate_cells:
        print(f"Accuracy not measured: {gate_csv} missing (run `sd phase3c-gate`)")
    for p in (*cfg.shown(), index):
        rate = bill + spread if p.leverage > 1.0 else 0.0
        try:
            o = en.outlook(assets, p, rate, args.as_of, excursion_pool=lows)
        except DataError as exc:
            print(f"  {p.id:<14} not computed: {exc}")
            continue
        print(f"  {p.id} ({p.name}; history {o.history_start:%Y-%m-%d} to "
              f"{o.history_end:%Y-%m-%d}, {o.paths:,} paths)")  # fmt: skip
        for name, h in o.horizons.items():
            q = h.drawdown_quantiles
            print(f"    {name:>2}: {q[0.5]:5.1%} / {q[0.75]:5.1%} / {q[0.9]:5.1%} / {q[0.95]:5.1%}"
                  f"   P(20%+) {h.prob_drawdown_at_least[0.2]:5.1%} "
                  f"(+/- {1.96 * h.prob_standard_error[0.2]:.1%})")  # fmt: skip
        note = pg.exceedance_note(gate_cells, p.id)
        if note is not None:
            print(f"    {note}")
        if o.margin is not None:
            m = o.margin
            for req, label in ((mg.MAINTENANCE, "normal"), (mg.HOUSE_STRESS, "house stress")):
                chances = ", ".join(f"{n} {v:.1%}" for n, v in m.prob_liquidation[req].items())
                warn, liq = m.fall_to_warning[req], m.fall_to_liquidation[req]
                print(f"    margin, {label} ({req:.0%} maintenance): a {warn:.1%} fall from a "
                      f"month start brings the warning, {liq:.1%} liquidation; chance of "
                      f"liquidation {chances}")  # fmt: skip
    if any(p.leverage > 1.0 for p in cfg.shown()):
        print(f"Margin loan at the 3-month bill ({bill:.2f}%) + {spread} points, an assumption. "
              "Liquidation is tested at each simulated day's intraday low; the drawdown figures "
              "show the account as if it were never sold out. Broker margin rules can change "
              "without notice; your broker's own figures are authoritative.")  # fmt: skip
    print("Information only. Not investment advice.")
    return 0


def _flex_fetch(settings: "Settings") -> str:
    """Return the Flex report XML fetched with the read-only token in `.env`."""
    import time
    from collections.abc import Mapping

    from second_derivative.errors import ConfigError
    from second_derivative.ingest import http
    from second_derivative.positions import flex_web

    if settings.ibkr_flex_token is None or not settings.ibkr_flex_query_id:
        raise ConfigError("IBKR_FLEX_TOKEN and IBKR_FLEX_QUERY_ID must be set in .env")
    session = http.make_session()

    def get(url: str, params: Mapping[str, str]) -> str:
        return http.get_bytes(session, url, params).decode("utf-8")

    def audit(endpoint: str, result: str) -> None:
        flex_web.append_audit(settings.data_dir, datetime.now(NEW_YORK), endpoint, result)

    return flex_web.fetch_report(
        settings.ibkr_flex_token.get_secret_value(), settings.ibkr_flex_query_id,
        get, time.sleep, audit,
    )  # fmt: skip


def _gateway_margin(settings: "Settings", secret: str) -> "MarginReading":
    """Return the margin figures read now from the owner's local Client Portal Gateway."""
    import warnings

    from urllib3.exceptions import InsecureRequestWarning

    from second_derivative.ingest import http
    from second_derivative.positions import flex_web, gateway, vault

    session = http.make_session()
    session.verify = False  # the gateway's self-signed certificate; loopback only (gateway_url)

    def get(url: str) -> str:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InsecureRequestWarning)
            return http.get_bytes(session, url).decode("utf-8")

    def audit(endpoint: str, result: str) -> None:
        flex_web.append_audit(settings.data_dir, datetime.now(NEW_YORK), endpoint, result)

    return gateway.read_margin(
        settings.ibkr_gateway_url, get, audit, lambda raw: vault.account_key(secret, raw),
        datetime.now(NEW_YORK).replace(tzinfo=None, microsecond=0),
    )  # fmt: skip


def _positions(args: argparse.Namespace) -> int:
    """`sd positions ...`: prints to the owner's terminal only; logs counts, never holdings."""
    from second_derivative.errors import ConfigError, DataError
    from second_derivative.positions import flex, vault
    from second_derivative.settings import Settings

    log = structlog.get_logger()
    env = Path(".env")
    if args.positions_command == "init-key":
        lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
        if any(ln.startswith("POSITIONS_KEY=") and ln.strip() != "POSITIONS_KEY=" for ln in lines):
            print("POSITIONS_KEY is already set in .env; not changed")
            return 1
        lines = [ln for ln in lines if ln.strip() != "POSITIONS_KEY="]
        lines.append(f"POSITIONS_KEY={vault.new_key()}")
        fd = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(fd, 0o600)  # an existing .env keeps its mode on open: narrow it, it holds keys
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print("POSITIONS_KEY written to .env. Copy it to a password manager: without it the "
              "stored snapshots cannot be read.")  # fmt: skip
        return 0

    settings = Settings()
    if args.positions_command == "delete":
        if not args.yes:
            print("this deletes every stored position snapshot; rerun with --yes")
            return 2
        removed = vault.delete_all(settings.data_dir)
        log.info("positions deleted", files=removed)
        print(f"deleted {removed} file(s) under {vault.folder(settings.data_dir)}")
        return 0
    if settings.positions_key is None:
        print("error: POSITIONS_KEY is not set (run `sd positions init-key`)")
        return 1
    secret = settings.positions_key.get_secret_value()
    try:
        if args.positions_command in ("import", "fetch"):
            if args.positions_command == "import":
                xml_text = args.file.read_text(encoding="utf-8")
            else:
                xml_text = _flex_fetch(settings)
            snap = flex.parse(xml_text, lambda raw: vault.account_key(secret, raw))
            path, new = vault.save(snap, settings.data_dir, secret)
            log.info(f"positions {args.positions_command}ed", new=new,
                     accounts=len(snap.accounts), positions=len(snap.positions))  # fmt: skip
            print(f"{'stored' if new else 'already stored'}: report of {snap.report_date}, "
                  f"{len(snap.accounts)} account(s), {len(snap.positions)} position(s) "
                  f"-> {path.name}")  # fmt: skip
            return 0
        if args.positions_command == "margin":
            reading = _gateway_margin(settings, secret)
            path = vault.save_margin(reading, settings.data_dir, secret)
            log.info("margin read", accounts=len(reading.accounts))
            print(f"stored: margin of {len(reading.accounts)} account(s) at {reading.read_at} "
                  f"-> {path.name}; see `sd positions show`")  # fmt: skip
            return 0
        if args.positions_command == "map":
            return _positions_map(args, settings.data_dir, secret)
        if args.positions_command == "factors":
            return _positions_factors(args, settings, secret)
        if args.positions_command == "relative":
            return _positions_relative(args, settings, secret)
        if args.positions_command == "outlook":
            return _positions_outlook(args, settings, secret)
        if args.positions_command == "margin-outlook":
            return _positions_margin_outlook(args, settings, secret)
        snap = vault.latest(settings.data_dir, secret)
        margin = vault.latest_margin(settings.data_dir, secret)
    except (DataError, ConfigError) as exc:
        print(f"error: {exc}")
        return 1
    print(f"Positions as of {snap.report_date} (generated {snap.generated_at}); private")
    for a in snap.accounts:
        nlv = "n/a" if a.net_liquidation is None else f"{a.net_liquidation:,.0f}"
        print(f"  account {a.account_key} ({a.account_type or 'type unknown'}), "
              f"net liquidation {nlv} {a.base_currency}")  # fmt: skip
        m = next((m for m in (margin.accounts if margin else ()) if m.account_key == a.account_key),
                 None)  # fmt: skip
        if margin is not None and m is not None:
            print(f"    margin read {margin.read_at:%Y-%m-%d %H:%M} ET: maintenance "
                  f"{_amount(m.maintenance_requirement)}, excess liquidity "
                  f"{_amount(m.excess_liquidity)}, net liquidation {_amount(m.net_liquidation)} "
                  f"{m.currency}{_gap(m.net_liquidation, a.net_liquidation)}")  # fmt: skip
        for p in (p for p in snap.positions if p.account_key == a.account_key):
            label = p.symbol if p.sub_category is None else f"{p.symbol} ({p.sub_category})"
            print(f"    {label:<28} {p.asset_category:<6} {p.quantity:>12,.2f} x "
                  f"{p.mark_price:>10,.2f} {p.currency}  = {p.position_value:>14,.0f} "
                  f"({p.position_value * p.fx_to_base:,.0f} {a.base_currency})")  # fmt: skip
        for c in (c for c in snap.cash if c.account_key == a.account_key):
            print(f"    cash {c.currency:<23} {c.amount:>14,.0f}")
    print("Information only. Not investment advice. Your broker's own figures are authoritative.")
    return 0


def _positions_map(args: argparse.Namespace, data_dir: Path, secret: str) -> int:
    """`sd positions map`: store an override (encrypted); prints, never logs, the symbol."""
    from second_derivative.positions import history

    mapping = history.load_mapping(data_dir, secret)
    if args.yahoo is None and args.sector is None:
        print("nothing to change: give --yahoo and/or --sector")
        return 2
    if args.yahoo is not None:
        mapping.yahoo[args.symbol] = args.yahoo.strip()
    if args.sector is not None:
        choice = args.sector.strip().upper()
        if choice == "AUTO":
            mapping.sector.pop(args.symbol, None)
        elif choice == "NONE":
            mapping.sector[args.symbol] = None
        elif choice in history.SECTOR_ETFS.values():
            mapping.sector[args.symbol] = choice
        else:
            print(f"error: --sector must be one of {sorted(history.SECTOR_ETFS.values())}, "
                  "none or auto")  # fmt: skip
            return 2
    history.save_mapping(mapping, data_dir, secret)
    structlog.get_logger().info("positions mapping changed")
    print(f"saved: {args.symbol}")
    return 0


def _ratio(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _measure_holdings(
    settings: "Settings", secret: str, as_of: date
) -> "tuple[Snapshot, list[tuple[Holding, Relative | str]], dict[str, pd.Series], float | None, dict[str, pd.Series]]":  # noqa: E501
    """Return the latest snapshot, each stock/ETF held with its relative movement as of
    `as_of` (or why it was not measured), the factor returns, the latest USD/CAD rate (CAD
    per USD, None if not stored) and each measured holding's daily total returns by symbol,
    all from data known on `as_of`."""
    from second_derivative.errors import DataError
    from second_derivative.portfolio import returns as pr
    from second_derivative.positions import history, vault
    from second_derivative.positions import relative as rel
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    snap = vault.latest(settings.data_dir, secret)
    held = history.holdings(snap, history.load_mapping(settings.data_dir, secret))
    con = history.connect(settings.data_dir, secret)
    market_con = connect(settings.data_dir / "second_derivative.duckdb")
    try:
        factors = history.factor_series(market_con, con, as_of,
                                        lambda c, d: pr.asset_returns(c, d)["sp500"])  # fmt: skip
        sp500_close = asof(market_con, pr.SP500, as_of)["value"]
        fx = asof(con, history.USDCAD, as_of)["value"].dropna()
        rows: list[tuple[history.Holding, rel.Relative | str]] = []
        own_returns: dict[str, pd.Series] = {}
        for h in held:
            if h.yahoo is None:
                rows.append((h, "no price source (`sd positions map`)"))
                continue
            market = factors["sp500"] if h.market == "sp500" else factors[history.TSX]
            sector = factors[h.sector] if h.sector else None
            prior = (rel.sector_prior(sector, factors["sp500"], as_of)
                     if sector is not None and not sector.empty else 1.0)  # fmt: skip
            try:
                own = history.total_return(con, h.yahoo, as_of)
                rows.append((h, rel.relative(own, market, sector, sp500_close, as_of, prior)))
                own_returns[h.symbol] = own
            except DataError as exc:
                rows.append((h, str(exc)))
    finally:
        market_con.close()
        con.close()
    return snap, rows, factors, (float(fx.iloc[-1]) if len(fx) else None), own_returns


def _positions_relative(args: argparse.Namespace, settings: "Settings", secret: str) -> int:
    """`sd positions relative [--as-of]`: prints to the owner's terminal only; logs counts,
    never tickers or figures."""
    from second_derivative.positions import relative as rel

    as_of = args.as_of or datetime.now(NEW_YORK).date()
    snap, rows, _, _, _ = _measure_holdings(settings, secret, as_of)
    done = [(h, r) for h, r in rows if isinstance(r, rel.Relative)]
    structlog.get_logger().info("positions relative", holdings=len(rows), measured=len(done))
    print(f"Relative movement as of {as_of}, snapshot of {snap.report_date} (private). "
          "Description of past prices, not a tested forecast.")  # fmt: skip
    print(f"  {'symbol':<10} {'market':<6} {'beta':>5} {'raw':>5} {'se':>5} {'sector':<5} "
          f"{'s.beta':>6} {'down':>5} {'crisis':>6} {'up/down cap mkt':>15} "
          f"{'up/down cap sec':>15} {'idio vol':>8} {'weeks':>5}")  # fmt: skip
    for h, r in rows:
        if not isinstance(r, rel.Relative):
            print(f"  {h.symbol:<10} not measured: {r}")
            continue
        print(f"  {h.symbol:<10} {h.market:<6} {r.beta_market:>5.2f} {r.beta_market_raw:>5.2f} "
              f"{r.beta_market_se:>5.2f} {(h.sector or '-'):<5} {_ratio(r.beta_sector):>6} "
              f"{_ratio(r.downside_beta):>5} {_ratio(r.crisis_beta):>6} "
              f"{_ratio(r.up_capture_market) + '/' + _ratio(r.down_capture_market):>15} "
              f"{_ratio(r.up_capture_sector) + '/' + _ratio(r.down_capture_sector):>15} "
              f"{r.idio_vol:>8.1%} {r.weeks:>5}")  # fmt: skip
    print("In past selloffs:")
    for h, r in done:
        market_name = "S&P 500" if h.market == "sp500" else "TSX"
        print(f"  {h.symbol}: {rel.sentence(r, market_name, h.sector)}")
        for e in r.episodes:
            print(f"      S&P 500 {e.peak} to {e.trough} ({-e.market_depth:.0%}"
                  f"{', ongoing' if e.ongoing else ''}): it {e.holding_return:+.0%}, "
                  f"its market {e.market_return:+.0%}, its worst fall inside "
                  f"{-e.holding_drawdown:.0%}")  # fmt: skip
    print("beta: shrunk toward the sector ETF's beta (raw and its standard error beside it); "
          "s.beta: to the sector's return over the market; down: in the market's down weeks; "
          "crisis: in S&P 500 declines of 10%+; idio vol: annualised residual. "
          "Information only. Not investment advice.")  # fmt: skip
    return 0


def _exposures(
    measured: "list[tuple[Holding, Relative]]",
) -> "tuple[dict[tuple[str, str | None], str], list[Exposure]]":
    """Return the key of each measured holding by (symbol, listing exchange) and its
    exposure for the simulation (two-factor betas with a sector, else the single beta)."""
    from second_derivative.positions import history
    from second_derivative.positions import outlook as po

    keys: dict[tuple[str, str | None], str] = {}
    exposures = []
    for h, r in measured:
        key = h.symbol if sum(g.symbol == h.symbol for g, _ in measured) == 1 else (
            f"{h.symbol} ({h.listing_exchange})")  # fmt: skip
        keys[(h.symbol, h.listing_exchange)] = key
        two = h.sector is not None and r.beta_sector is not None and r.beta_market_2f is not None
        market = "sp500" if h.market == "sp500" else history.TSX
        exposures.append(po.Exposure(
            key, h.currency, market, h.sector if two else None,
            r.beta_market_2f if two and r.beta_market_2f is not None else r.beta_market,
            r.beta_sector if two else None, r.idio_vol))  # fmt: skip
    return keys, exposures


def _positions_outlook(args: argparse.Namespace, settings: "Settings", secret: str) -> int:
    """`sd positions outlook [--as-of]`: prints to the owner's terminal only; logs counts,
    never tickers or figures."""
    import pandas as pd

    from second_derivative.backtest import portfolio_gate as pg
    from second_derivative.errors import DataError
    from second_derivative.positions import outlook as po
    from second_derivative.positions import relative as rel

    as_of = args.as_of or datetime.now(NEW_YORK).date()
    snap, rows, factors, usdcad, _ = _measure_holdings(settings, secret, as_of)
    measured = [(h, r) for h, r in rows if isinstance(r, rel.Relative)]
    keys, exposures = _exposures(measured)
    if usdcad is None:
        print("error: no USD/CAD rate stored; set FRED_API_KEY and run "
              "`sd positions factors --update`")  # fmt: skip
        return 1
    books = po.books_from(snap, keys, usdcad)
    names = po.needed_factors(exposures, books)
    try:
        frame = po.factor_frame({**factors, po.FX: factors["usdcad"]}, names,
                                pd.DatetimeIndex(factors["sp500"].index))  # fmt: skip
        rates = {("USD", "CAD"): usdcad, ("CAD", "USD"): 1.0 / usdcad}
        result = po.outlook(books, exposures, frame, rates, as_of)
    except DataError as exc:
        print(f"error: {exc}")
        return 1
    structlog.get_logger().info("positions outlook", books=len(result), holdings=len(exposures),
                                not_measured=len(rows) - len(measured))  # fmt: skip
    gate_csv = PHASE3C_GATE_REPORT.with_suffix(".csv")
    cells = (pg.cells(pd.read_csv(gate_csv, parse_dates=["origin"]), pg.ENGINE)
             if gate_csv.exists() else [])  # fmt: skip
    note = pg.exceedance_note(cells, "us_equity")
    print(f"Drawdown outlook as of {as_of} (factor history {frame.index[0]:%Y-%m-%d} to "
          f"{frame.index[-1]:%Y-%m-%d}), snapshot of {snap.report_date} (private). "
          f"{len(exposures)} stock(s)/ETF(s) modelled, buy and hold, no loan interest. "
          "A model with no tested skill on these holdings, not a reliable forecast.")  # fmt: skip
    if (as_of - frame.index[-1].date()).days > po.STALE_DAYS:
        print(f"  warning: the factor history ends {frame.index[-1]:%Y-%m-%d}, more than "
              f"{po.STALE_DAYS} days before {as_of}: run `sd positions factors "
              "--update`")  # fmt: skip
    for h, why in rows:
        if not isinstance(why, rel.Relative):
            print(f"  left out, not measured: {h.symbol} ({why})")
    for b in result:
        book = next(x for x in books if x.name == b.name)
        title = "All accounts combined" if b.name == "combined" else f"Account {b.name}"
        other = (f"; cash in {', '.join(book.other_cash)} not modelled"
                 if book.other_cash else "")  # fmt: skip
        print(f"{title} ({b.base}), modelled value {b.start_value:,.0f}; left out "
              f"{b.left_out_share:.1%} of gross value (options, bonds, futures, crypto, "
              f"unmeasured){other}")  # fmt: skip
        print("  worst drawdown  median / 1 in 4 / 1 in 10 / 1 in 20   P(10%+ / 20%+ / 30%+ / "
              "50%+)   worst-5% average")  # fmt: skip
        for name, hz in b.horizons.items():
            q, pr_ = hz.drawdown_quantiles, hz.prob_drawdown_at_least
            print(f"    {name:>2}: {q[0.5]:6.1%} / {q[0.75]:6.1%} / {q[0.9]:6.1%} / {q[0.95]:6.1%}"
                  f"   {pr_[0.1]:5.1%} / {pr_[0.2]:5.1%} / {pr_[0.3]:5.1%} / {pr_[0.5]:5.1%}"
                  f"   {hz.worst_5pct_average_drawdown:6.1%}")  # fmt: skip
        shares = sorted(b.risk_share["1y"].items(), key=lambda kv: -kv[1])
        print("  share of the 1y worst-5% average drawdown: " + ", ".join(
            f"{k} {v:.0%}" for k, v in shares[:10]) + (
            f", {len(shares) - 10} more {sum(v for _, v in shares[10:]):.0%}"
            if len(shares) > 10 else ""))  # fmt: skip
        print(f"  concentration: top 5 holdings {b.top5:.0%} of modelled value, Herfindahl "
              f"{b.herfindahl:.3f}")  # fmt: skip
    if note is not None:
        print(f"Engine accuracy, all-stock model portfolio (the closest tested case): {note}")
    else:
        print(f"Engine accuracy not measured: {gate_csv} missing (run `sd phase3c-gate`)")
    print("Information only. Not investment advice.")
    return 0


def _pct(value: float | None) -> str:
    return "over the range searched" if value is None else f"{value:.1%}"


def _positions_margin_outlook(args: argparse.Namespace, settings: "Settings", secret: str) -> int:
    """`sd positions margin-outlook [--as-of]`: prints to the owner's terminal only; logs
    counts, never tickers, accounts or figures."""
    import numpy as np
    import pandas as pd

    from second_derivative.errors import DataError
    from second_derivative.portfolio import engine as en
    from second_derivative.portfolio import margin as mg
    from second_derivative.portfolio import returns as pr
    from second_derivative.portfolio.config import load_model_portfolios
    from second_derivative.positions import history, vault
    from second_derivative.positions import margin_risk as mr
    from second_derivative.positions import outlook as po
    from second_derivative.positions import relative as rel
    from second_derivative.store.asof import asof
    from second_derivative.store.schema import connect

    as_of = args.as_of or datetime.now(NEW_YORK).date()
    snaps = [vault.load(p, secret) for p in vault.snapshots(settings.data_dir)]
    readings = vault.margin_readings(settings.data_dir, secret)
    cal = mr.calibrate(mr.pairs(snaps, readings))
    log = structlog.get_logger()
    print(f"Margin as of {as_of} (private). Model: FINRA minimums (25% of long, 30% of short "
          "stock value) x one scale per account fitted to IBKR's requirement on the first "
          "evening read; every later evening read tests it (within 10%). Description, not a "
          "tested forecast.")  # fmt: skip
    if not cal:
        print("No margin read yet pairs with a Flex report of the same close. Run "
              "`sd positions margin` after 16:00 ET (or before 09:30 the next trading day) "
              "and import that day's Flex report.")  # fmt: skip
        log.info("positions margin outlook", accounts=0, readings=len(readings))
        return 0
    snap, rows, factors, usdcad, own = _measure_holdings(settings, secret, as_of)
    if usdcad is None:
        print("error: no USD/CAD rate stored; set FRED_API_KEY and run "
              "`sd positions factors --update`")  # fmt: skip
        return 1
    measured = [(h, r) for h, r in rows if isinstance(r, rel.Relative)]
    keys, exposures = _exposures(measured)
    single = {keys[(h.symbol, h.listing_exchange)]: r.beta_market for h, r in measured}
    own_by_key = {keys[(h.symbol, h.listing_exchange)]: own[h.symbol] for h, _ in measured}
    tsx = factors.get(history.TSX, pd.Series(dtype="float64"))
    tsx_on_sp = rel.sector_prior(tsx, factors["sp500"], as_of) if not tsx.empty else 1.0
    sp_on_tsx = rel.sector_prior(factors["sp500"], tsx, as_of) if not tsx.empty else 1.0
    market_con = connect(settings.data_dir / "second_derivative.duckdb")
    try:
        frame = po.factor_frame({**factors, po.FX: factors["usdcad"]},
                                po.needed_factors(exposures, po.books_from(snap, keys, usdcad)),
                                pd.DatetimeIndex(factors["sp500"].index))  # fmt: skip
        sim = po.simulate(exposures, frame, as_of)
        loan_rate = (pr.bill_rate_pct(market_con, as_of)
                     + load_model_portfolios().financing.loan_spread_pct_points)  # fmt: skip
        pool = mg.excursions(asof(market_con, pr.SP500, as_of)["value"],
                             asof(market_con, pr.SP500_LOW, as_of)["value"], as_of,
                             en.EngineSettings().ewma_lambda)  # fmt: skip
        sp500_close = asof(market_con, pr.SP500, as_of)["value"]
    except DataError as exc:
        print(f"error: {exc}")
        return 1
    finally:
        market_con.close()
    draws = pool[np.random.default_rng(en.DEFAULT_SEED + 1).integers(
        0, len(pool), sim.paths.shape[:2])]  # fmt: skip
    print(f"Snapshot of {snap.report_date}; loan rate {loan_rate:.2f}% a year (3-month bill + "
          "the 3c-i spread, an assumption); FX unchanged in the falls below.")  # fmt: skip
    shown = 0
    for a in snap.accounts:
        c = cal.get(a.account_key)
        if c is None or a.net_liquidation is None:
            print(f"Account {a.account_key}: no margin requirement paired yet (cash or "
                  "registered account, or no evening read)")  # fmt: skip
            continue
        shown += 1
        lines = []
        cash_base = sum(x.amount * (1.0 if x.currency == a.base_currency else
                                    usdcad if x.currency == "USD" else 1.0 / usdcad)
                        for x in snap.cash if x.account_key == a.account_key
                        and x.currency in po.SUPPORTED)  # fmt: skip
        for p in snap.positions:
            if p.account_key != a.account_key or p.asset_category != "STK":
                continue
            key = keys.get((p.symbol, p.listing_exchange))
            e = next((x for x in exposures if x.key == key), None)
            lines.append(mr.Line(key or p.symbol, p.position_value * p.fx_to_base, e,
                                 single.get(key or "", 0.0)))  # fmt: skip
        acct = mr.Account(a.account_key, a.base_currency, a.net_liquidation, tuple(lines),
                          c.scale)  # fmt: skip
        req = float(acct.requirement(acct.values()))
        checks = ", ".join(f"{d} {e:+.1%}" for d, e in c.checks) or "none yet"
        print(f"Account {a.account_key} ({a.base_currency}): calibrated on {c.calibrated_on}, "
              f"IBKR's requirement = {c.scale:.2f} x the FINRA minimums; later checks: "
              f"{checks}; gate part 1: {c.gate} ({len(c.checks)} of {mr.GATE_PAIRS})")  # fmt: skip
        print(f"  equity {a.net_liquidation:,.0f}, modelled requirement {req:,.0f} (excess "
              f"{float(mr.excess_share(acct, acct.values())):.0%} of it); "
              f"{sum(ln.exposure is None for ln in lines)} stock line(s) not measured stay "
              "fixed")  # fmt: skip
        print("  move that brings the warning / liquidation (normal; house stress 40%):")
        for sh in mr.shocks(acct, tsx_on_sp, sp_on_tsx):
            stress = f"{_pct(sh.warning_stress)} / {_pct(sh.liquidation_stress)}"
            print(f"    {sh.label}: {_pct(sh.warning)} / {_pct(sh.liquidation)} "
                  f"(stress {stress})")  # fmt: skip
        beta_sp = np.array([mr.beta_to(ln, "sp500", tsx_on_sp) for ln in lines])
        ch = mr.chances(acct, sim, cash_base, loan_rate, draws, beta_sp)
        for label, warn, liq in (
            ("normal", ch.warning, ch.liquidation),
            ("house stress", ch.warning_stress, ch.liquidation_stress),
        ):
            print(f"  chance by horizon, {label} (intraday lows): warning "
                  + ", ".join(f"{h} {v:.1%}" for h, v in warn.items()) + "; liquidation "
                  + ", ".join(f"{h} {v:.1%}" for h, v in liq.items()))  # fmt: skip
        replays = mr.replay(acct, own_by_key, factors, sp500_close, tsx_on_sp)
        worst = sorted(replays, key=lambda x: x.equity_change)[:10]
        breaches = sum(x.excess_share <= 0.0 for x in replays)
        print(f"  {len(replays)} S&P 500 declines of 10%+ replayed on today's holdings: "
              f"{breaches} end below the requirement; worst 10:")  # fmt: skip
        for x in worst:
            print(f"    {x.peak} to {x.trough} (S&P {-x.market_depth:.0%}): equity "
                  f"{x.equity_change:+.0%}, excess {x.excess_share:.0%} of the requirement "
                  f"(stress {x.excess_share_stress:.0%})"
                  + (f", {x.proxies} holding(s) by factor proxy" if x.proxies else ""))  # fmt: skip
    log.info("positions margin outlook", accounts=shown, readings=len(readings))
    print("Information only. Not investment advice. IBKR's own figures are authoritative; "
          "IBKR can raise requirements or liquidate without notice.")  # fmt: skip
    return 0


def _positions_factors(args: argparse.Namespace, settings: "Settings", secret: str) -> int:
    """`sd positions factors [--update]`: prints holdings to the owner's terminal only; logs
    counts, never tickers."""
    import duckdb

    from second_derivative.errors import ConfigError, DataError
    from second_derivative.ingest import jobs
    from second_derivative.ingest.http import make_session
    from second_derivative.portfolio import returns as pr
    from second_derivative.positions import history, vault
    from second_derivative.store.schema import connect

    log = structlog.get_logger()
    snap = vault.latest(settings.data_dir, secret)
    mapping = history.load_mapping(settings.data_dir, secret)
    held = history.holdings(snap, mapping)
    con = history.connect(settings.data_dir, secret)
    try:
        if args.update:
            fred_key = settings.fred_api_key.get_secret_value() if settings.fred_api_key else ""
            ctx = jobs.Context(con, history.folder(settings.data_dir), make_session(),
                               datetime.now(UTC), fred_key, seal=vault.seal(secret),
                               yahoo_actions=True)  # fmt: skip
            tickers = [h.yahoo for h in held if h.yahoo] + list(history.FACTOR_TICKERS)
            todo = history.price_datasets(tickers) + ([history.FX_DATASET] if fred_key else [])
            failed = []
            for cfg in todo:
                try:
                    jobs.run_dataset(ctx, cfg, {})
                except (DataError, ConfigError, duckdb.Error, ValueError, KeyError) as exc:
                    failed.append(cfg.dataset)
                    print(f"  could not download {cfg.dataset}: {exc}")
            if not fred_key:
                print("  USD/CAD not downloaded: FRED_API_KEY is not set")
            looked_up = 0
            for h in held:
                if (h.asset_class == "stock" and h.sector_source == "unknown" and h.yahoo
                        and h.yahoo not in mapping.yahoo_sector):  # fmt: skip
                    mapping.yahoo_sector[h.yahoo] = history.lookup_sector(h.yahoo)
                    looked_up += 1
            history.save_mapping(mapping, settings.data_dir, secret)
            held = history.holdings(snap, mapping)
            log.info("positions histories updated", datasets=len(todo) - len(failed),
                     failed=len(failed), sectors_looked_up=looked_up)  # fmt: skip
        today = datetime.now(NEW_YORK).date()
        print(f"Holdings in the snapshot of {snap.report_date} (private): {len(held)} stock(s) "
              f"and ETF(s); {sum(p.asset_category != 'STK' for p in snap.positions)} other "
              "position(s) are mapped in later steps")  # fmt: skip
        for h in held:
            start, end, days = (history.history_span(con, f"yahoo:{h.yahoo}:close", today)
                                if h.yahoo else (None, None, 0))  # fmt: skip
            span = f"{start} to {end} ({days} days)" if days else "no history"
            print(f"  {h.symbol:<10} {h.yahoo or '?':<10} {h.asset_class:<5} "
                  f"{h.country or '?':<2} {h.currency:<3} market {h.market:<5} sector "
                  f"{(h.sector or '-'):<4} ({h.sector_source}); {span}")  # fmt: skip
        print("Factors:")
        market = connect(settings.data_dir / "second_derivative.duckdb")
        try:
            rows = [("sp500 (total return)", market, pr.SP500),
                    ("10-year yield", market, history.UST10),
                    ("Baa spread", market, history.BAA_SPREAD),
                    ("USD/CAD", con, history.USDCAD)]  # fmt: skip
            rows += [(t, con, f"yahoo:{t}:close") for t in history.FACTOR_TICKERS]
            for name, where, sid in rows:
                start, end, days = history.history_span(where, sid, today)
                print(f"  {name:<22} " + (f"{start} to {end} ({days} days)" if days
                                           else "no history (run with --update)"))  # fmt: skip
        finally:
            market.close()
    finally:
        con.close()
    if any(h.yahoo is None for h in held):
        print("A '?' ticker has no price source: set one with `sd positions map <symbol> "
              "--yahoo <ticker>`.")  # fmt: skip
    return 0


def _amount(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f}"


def _gap(live: float | None, snapshot: float | None) -> str:
    """Return how far the live net liquidation is from the snapshot's, as a note."""
    if live is None or snapshot is None or snapshot == 0:
        return ""
    return f" ({(live - snapshot) / abs(snapshot):+.1%} vs the snapshot)"


def _portfolio_history(args: argparse.Namespace) -> int:
    import numpy as np
    import pandas as pd

    from second_derivative.backtest.sector_scorecards import TRAINING_END
    from second_derivative.errors import DataError
    from second_derivative.portfolio import model as pm
    from second_derivative.portfolio import returns as pr
    from second_derivative.portfolio.config import load_model_portfolios
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    if args.as_of > TRAINING_END:
        print(f"error: --as-of must be on or before {TRAINING_END} (the holdout is closed)")
        return 2
    cfg = load_model_portfolios()
    con = connect(Settings().data_dir / "second_derivative.duckdb")
    try:
        assets = pr.asset_returns(con, args.as_of)
    except DataError as exc:
        print(f"error: {exc}")
        return 1
    finally:
        con.close()
    spread = cfg.financing.loan_spread_pct_points
    print(f"Model portfolios as of {args.as_of} (training data only; proxies in spec/decisions.md "
          f"2026-12-08; loan at the 3-month bill + {spread} points, an assumption)")  # fmt: skip
    years: dict[str, pd.DataFrame] = {}
    for p in cfg.shown():
        r = pm.portfolio_returns(assets, p, spread)
        dd = pm.worst_drawdown(r)
        span = (r.index[-1] - r.index[0]).days / 365.25
        growth = float(np.prod(1.0 + r.to_numpy()) ** (1.0 / span) - 1.0)
        vol = float(r.std() * np.sqrt(len(r) / span))
        print(f"  {p.id:<14} {r.index[0]:%Y-%m-%d} to {r.index[-1]:%Y-%m-%d}  "
              f"{growth:6.1%} a year, volatility {vol:5.1%}, worst drawdown {dd.depth:5.1%} "
              f"({dd.peak:%Y-%m-%d} to {dd.trough:%Y-%m-%d})")  # fmt: skip
        years[p.id] = pm.yearly(r)
    hidden = [p for p in cfg.portfolios if not p.shown]
    for p in hidden:
        print(f"  {p.id:<14} hidden: {p.hidden_reason}")
    print("\nCalendar years: return / worst drawdown within the year")
    ids = list(years)
    print("  year  " + "".join(f"{i:>20}" for i in ids))
    all_years = sorted({y for t in years.values() for y in t.index})
    for y in all_years:
        cells = []
        for i in ids:
            t = years[i]
            if y in t.index:
                row = t.loc[y]
                cells.append(f"{row['return']:>+9.1%} / {row['worst_drawdown']:>6.1%}")
            else:
                cells.append("")
        print(f"  {y}  " + "".join(f"{c:>20}" for c in cells))
    return 0


def _holdout_component(
    component: str,
    window: "Window",
    workers: int,
    command: str,
    dry_run: bool = False,
    scratch: Path | None = None,
) -> str:
    """Return the Markdown report of one holdout component on `window` (`dry_run`: the
    held-out markets component reads the discovery markets' raw files instead of FRED;
    `scratch`: a rehearsal, on this store and with few draws)."""
    from second_derivative.backtest import baselines as bl
    from second_derivative.backtest import holdout_run as hr
    from second_derivative.backtest import rehearsal as rh
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect

    db = scratch or Settings().data_dir / "second_derivative.duckdb"
    boot = rh.SETTINGS.boot_reps if scratch else bl.BOOT_REPS
    counts = rh.counts() if scratch else None
    con = connect(db)
    snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    con.close()
    snap = str(snapshot[0]) if snapshot else "-"
    if component == "market_scores":
        specs = load_indicators()
        table = load_categories()
        cfg = load_scores(specs, table)
        ms = hr.market_scores(str(db), specs, table, cfg, window, workers, boot)
        return hr.market_scores_report(ms, datetime.now(NEW_YORK), snap, command)
    if component == "volatility":
        from second_derivative.backtest.window import DRY_RUN
        from second_derivative.volatility import forecast as fc

        refit = hr.VOL_DRY_RUN_REFIT_YEAR if window == DRY_RUN else fc.FROZEN_REFIT_YEAR
        con = connect(db)
        try:
            vcfg, wf, _, _, _, _ = _vol_setup(con)
            v = hr.volatility(con, vcfg, wf, refit, window.grid_end)
        finally:
            con.close()
        return hr.volatility_report(v, datetime.now(NEW_YORK), snap, command)
    if component == "portfolio":
        from second_derivative.portfolio.config import load_model_portfolios

        con = connect(db)
        try:
            p = hr.portfolio(con, load_model_portfolios(), window, workers)
        finally:
            con.close()
        return hr.portfolio_report(p, datetime.now(NEW_YORK), snap, command)
    if component == "analogs":
        specs = load_indicators()
        table = load_categories()
        panel = hr.score_panel(str(db), specs, table, load_scores(specs, table), window, workers)
        con = connect(db)
        try:
            a = hr.analogs(con, panel, window, workers)
        finally:
            con.close()
        return hr.analogs_report(a, datetime.now(NEW_YORK), snap, command)
    if component == "scorecards":
        import os

        from second_derivative.backtest.scorecards import training_hurdles

        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        specs = {k: s for k, s in load_indicators().items() if s.status in hr.SCORECARD_STATUSES}
        hurdles = training_hurdles(hr.TRAINING_CARDS)
        cards = hr.scorecards(str(db), specs, window, workers, hurdles, counts=counts)
        return hr.scorecards_report(cards, datetime.now(NEW_YORK), snap, command)
    if component == "sectors":
        # One opening (the guard's `sectors`): the gate study (part 7a), then the sector
        # scorecards (part 7b), in one report.
        import os

        from second_derivative.backtest.scorecards import training_hurdles
        from second_derivative.indicators.registry import SECTOR
        from second_derivative.sectors.registry import load_sectors, load_thresholds

        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        specs = load_indicators()
        sector_specs = load_indicators(scopes=SECTOR)
        sector_list, thresholds = load_sectors(), load_thresholds()
        table = load_categories()
        s = hr.sectors(str(db), specs, sector_specs, table, load_scores(specs, table),
                       sector_list, thresholds, window, workers, boot)  # fmt: skip
        gate = hr.sectors_report(s, datetime.now(NEW_YORK), snap, command)
        hurdles = {k: v for p in hr.SECTOR_TRAINING_CARDS for k, v in training_hurdles(p).items()}
        cards = hr.sector_scorecards(str(db), sector_specs, sector_list, thresholds, window,
                                     workers, hurdles, counts=counts)  # fmt: skip
        return gate + "\n" + hr.sector_scorecards_report(cards, datetime.now(NEW_YORK), snap,
                                                         command)  # fmt: skip
    if component == "heldout_markets":
        return _heldout_markets(window, workers, command, dry_run, snap, scratch is not None)
    if component == "recession_curve":
        con = connect(db)
        try:
            h = hr.recession_curve(con, load_indicators()["curve_10y3m"], window, boot)
        finally:
            con.close()
        return hr.recession_curve_report(h, datetime.now(NEW_YORK), snap, command)
    if component == "sector_ranking":
        con = connect(db)
        try:
            ranked = hr.sector_ranking(con, window)
        finally:
            con.close()
        return hr.sector_ranking_report(ranked, datetime.now(NEW_YORK), snap, command)
    raise ValueError(f"holdout component {component!r} is not built")


def _heldout_markets(
    window: "Window", workers: int, command: str, dry_run: bool, snap: str, rehearse: bool = False
) -> str:
    """Part 8: score the held-out markets (the dry run and the rehearsal: the discovery markets
    standing in, in the rehearsal with made-up values from 2000 on)."""
    import hashlib

    import duckdb

    from second_derivative.backtest import heldout_markets as hm
    from second_derivative.backtest import holdout_run as hr
    from second_derivative.backtest import rehearsal as rh
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.ingest.http import make_session
    from second_derivative.ingest.raw import Download, save_raw
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect
    from second_derivative.validation.international import load_international
    from second_derivative.validation.markets import load_markets

    settings = Settings()
    markets = load_markets()
    specs = load_indicators()
    intl = load_international(markets=markets).indicators
    now = datetime.now(NEW_YORK)
    if dry_run or rehearse:
        con = duckdb.connect(str(settings.data_dir / "second_derivative.duckdb"), read_only=True)
        source, codes = hm.stored_source(con, settings.data_dir), list(markets.discovery)
        if rehearse:
            source = rh.made_up_source(source)
    else:
        key = settings.fred_api_key.get_secret_value() if settings.fred_api_key else ""
        con = connect(":memory:")  # records the raw files kept; the report lists them

        def keep(d: Download) -> tuple[str, str]:
            path = save_raw(con, settings.data_dir, d, now)
            return str(path.relative_to(settings.data_dir)), hashlib.sha256(d.content).hexdigest()

        source, codes = hm.fred_source(make_session(), key, keep), list(markets.heldout)
    try:
        h = hm.run(source, specs, intl, markets, codes, window,
                   rh.SETTINGS if rehearse else hm.frozen_settings(), now, workers,
                   stand_in=dry_run or rehearse)  # fmt: skip
    finally:
        con.close()
    return hr.heldout_markets_report(h, datetime.now(NEW_YORK), snap, command)


def _holdout_run(args: argparse.Namespace) -> int:
    """Run the chosen holdout components; the real run opens each through the guard first. A
    rehearsal goes on after a component that fails, and then returns 1."""
    import time
    import traceback
    from dataclasses import replace

    from second_derivative.backtest import holdout as ho
    from second_derivative.backtest import rehearsal as rh
    from second_derivative.backtest import window as wd
    from second_derivative.errors import HoldoutError
    from second_derivative.settings import Settings

    now = datetime.now(NEW_YORK)
    scratch: Path | None = None
    if args.dry_run:
        window, out = wd.DRY_RUN, Settings().data_dir / "holdout_dry"
        command = "uv run sd holdout-run --dry-run"
    elif args.rehearse:
        data = Settings().data_dir
        window, out = (
            replace(wd.holdout(now.date()), name=rh.WINDOW_NAME),
            data / "holdout_rehearsal",
        )
        command = "uv run sd holdout-run --rehearse"
        scratch = out / "second_derivative.duckdb"
        made = rh.build_store(data / "second_derivative.duckdb", scratch)
        print(f"scratch store: {made} values from {rh.FROM} on made up")
    else:
        window, out = wd.holdout(now.date()), Path("reports/holdout")
        command = "uv run sd holdout-run"
    times = []
    failed = 0
    for component in args.component or HOLDOUT_BUILT:
        if not args.dry_run and not args.rehearse:
            try:
                ho.open_holdout(component, f"{window.name}: {', '.join(window.samples)}", now,
                                Path.cwd(), ho.HOLDOUT_LOG)  # fmt: skip
            except HoldoutError as e:
                print(f"error: {e}")
                return 1
        start = time.monotonic()
        try:
            text = _holdout_component(component, window, args.workers, command, args.dry_run,
                                      scratch)  # fmt: skip
        except Exception:
            if not args.rehearse:
                raise
            failed += 1
            text = f"# {component} failed\n\n```\n{traceback.format_exc()}```\n"
            print(text)
        _write(out / f"{component}.md", text)
        times.append(f"| {component} | {time.monotonic() - start:.0f} |")
    lines = [f"# Run times, {window.name} window ({now:%Y-%m-%d %H:%M %Z})", "",
             "| Component | Seconds |", "|---|---:|", *times]  # fmt: skip
    return max(_write(out / "run_times.md", "\n".join(lines) + "\n"), min(failed, 1))


def _freeze_check(args: argparse.Namespace) -> int:
    """Print the training cut-offs in the code and every freeze check; 0 when all pass."""
    import subprocess
    import sys

    from second_derivative.analog import library as lib
    from second_derivative.backtest import holdout as ho
    from second_derivative.provenance import matching_cache
    from second_derivative.settings import Settings
    from second_derivative.volatility.daily import VOL_CACHE_INPUTS

    repo = Path.cwd()
    settings = Settings()
    derived = settings.data_dir / "derived"
    cutoffs = ho.cutoff_literals(repo / "src")
    print(f"Date literals 1999-2003 in src/ ({len(cutoffs)}; the holdout run moves these):")
    for path, number, line in cutoffs:
        print(f"  {Path(path).relative_to(repo)}:{number}: {line}")
    checks = [ho.tree_check(repo), *ho.report_checks(repo, repo / "reports")]
    checks += ho.cache_checks({
        "scores": matching_cache(derived / "scores", lib.SCORE_CACHE_INPUTS),
        "sector_scores": matching_cache(
            derived / "sector_scores", (*lib.SCORE_CACHE_INPUTS, *SECTOR_SCORE_CACHE_INPUTS)
        ),
        "analog_gate": matching_cache(
            derived / "analog_gate", (*lib.SCORE_CACHE_INPUTS, *ANALOG_ROWS_INPUTS)
        ),
        "vol": matching_cache(derived / "vol", VOL_CACHE_INPUTS),
    })  # fmt: skip
    if args.skip_tests:
        checks.append(ho.Check("tests", False, "not run (--skip-tests)"))
    else:
        log = settings.data_dir / "logs" / "freeze-check-pytest.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as out:
            # The suite of this checkout, run by this interpreter; no user input in the command.
            done = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"], cwd=repo, stdout=out, stderr=out,
                check=False,
            )  # fmt: skip
        tail = log.read_text(encoding="utf-8").strip().splitlines()[-1:] or ["no output"]
        checks.append(ho.Check("tests", done.returncode == 0, f"{tail[0]} (log: {log})"))
    print()
    for c in checks:
        print(f"{'PASS' if c.ok else 'FAIL'}  {c.name}: {c.detail}")
    ok = ho.all_passed(checks)
    failed = sum(not c.ok for c in checks)
    print(f"\nfreeze check: {'passed' if ok else f'{failed} of {len(checks)} checks failed'}")
    return 0 if ok else 1


def _evidence(folder: Path, specs: "dict[str, IndicatorSpec]") -> int:
    """Put the last scorecard run in the web app's `folder`."""
    from second_derivative.ingest.config import load_datasets
    from second_derivative.web import build, evidence

    found = evidence.record(SCORECARDS_CSV, SCORECARDS_REPORT, specs, load_datasets())
    build.write_json(found, folder / build.EVIDENCE)
    age = "out of date" if found["stale"] else "current"
    print(f"evidence: {len(found['indicators'])} indicators, grades of {found['run']}, {age}")
    return 0


def _ui_data(args: argparse.Namespace) -> int:
    from second_derivative import livelog
    from second_derivative.backtest import sector_ranking
    from second_derivative.indicators.registry import load_indicators
    from second_derivative.portfolio import daily as portfolio_daily
    from second_derivative.portfolio.config import load_model_portfolios
    from second_derivative.scores.config import load_categories, load_scores
    from second_derivative.settings import Settings
    from second_derivative.store.schema import connect
    from second_derivative.web import build

    code = git_hash()
    data_dir = Settings().data_dir
    folder = build.folder(data_dir, code)
    if folder is None:
        print("error: the first build needs a clean checkout (its folder is named by the commit)")
        return 1
    now = datetime.now(NEW_YORK)
    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)
    with build.store_copy(data_dir / "second_derivative.duckdb", folder.parent) as db:
        meta = build.build_all(str(db), folder, specs, cfg, table, args.as_of or now.date(), now,
                               code, args.workers)  # fmt: skip
        print(f"{folder}: week of {meta['week']}, {meta['weeks_computed']} weeks computed")
        if args.as_of is not None:  # a past date is not a live reading
            return _evidence(folder, specs)
        con = connect(db)
        try:
            beside, logged = portfolio_daily.update(
                con, now, livelog.log_path(data_dir), PHASE3C_GATE_REPORT.with_suffix(".csv"),
                load_model_portfolios(), code,
            )  # fmt: skip
        finally:
            con.close()
        build.write_json(beside, folder / build.PORTFOLIOS)
        print(
            f"model portfolios: {'logged' if logged else 'nothing new to log'}, {beside['as_of']}"
        )
        # After the live log, which a fault in a report must not stop; the sectors come last of
        # all, because the two files they rest on are downloaded apart and can disagree.
        done = _evidence(folder, specs)
        con = connect(db)
        try:
            levels, market = sector_ranking.levels_on(con, now.date())
        finally:
            con.close()
        build.write_json(build.sector_record(levels, market, now.date()), folder / build.SECTORS)
    return done


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from second_derivative.settings import Settings
    from second_derivative.web import build
    from second_derivative.web.app import create_app

    data_dir = Settings().data_dir
    folder = build.folder(data_dir, None)
    if folder is None:
        print("error: no app data for this code; run `uv run sd ui-data`")
        return 1
    print(f"http://127.0.0.1:{args.port} (this machine only; Ctrl+C stops it)")
    uvicorn.run(create_app(folder, data_dir), host="127.0.0.1", port=args.port, log_level="warning")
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
    if args.command == "jobs":
        return _jobs_run(args.job) if args.jobs_command == "run" else _jobs_status(args)
    if args.command == "scorecards":
        return _scorecards(args)
    if args.command == "gate":
        return _gate(args)
    if args.command == "scores":
        return _scores(args)
    if args.command == "composite":
        return _composite(args)
    if args.command == "readouts":
        return _readouts(args)
    if args.command == "regime":
        return _regime(args)
    if args.command == "phase2-gate":
        return _phase2_gate(args)
    if args.command == "phase3-gate":
        return _phase3_gate(args)
    if args.command == "sectors":
        return _sectors()
    if args.command == "sector-scorecards":
        return _sector_scorecards(args)
    if args.command == "sector-scores":
        return _sector_scores(args)
    if args.command == "phase3b-gate":
        return _phase3b_gate()
    if args.command == "phase3c-gate":
        return _phase3c_gate(args)
    if args.command == "analog":
        return _sector_analog(args) if args.sector else _analog(args)
    if args.command == "positions":
        return _positions(args)
    if args.command == "vol-data":
        return _vol_data(args)
    if args.command == "vol-walkforward":
        return _vol_walkforward(args)
    if args.command == "vol":
        return _vol(args)
    if args.command == "vol-daily":
        return _vol_daily(args)
    if args.command == "volatility-gate":
        return _volatility_gate(args)
    if args.command == "portfolio":
        if args.portfolio_command == "outlook":
            return _portfolio_outlook(args)
        if args.portfolio_command == "replay":
            return _portfolio_replay(args)
        return _portfolio_history(args)
    if args.command == "ui-data":
        return _ui_data(args)
    if args.command == "serve":
        return _serve(args)
    if args.command == "holdout-run":
        return _holdout_run(args)
    if args.command == "freeze-check":
        return _freeze_check(args)
    if args.command == "recession":
        return _recession()
    if args.command == "ladder":
        return _ladder()
    if args.command == "sector-ranking":
        return _sector_ranking()
    if args.command == "m7":
        return _m7(args)
    return _report(args)
