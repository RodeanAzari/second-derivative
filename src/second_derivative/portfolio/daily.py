"""The model portfolios' live reading and past declines (spec/19 §19.3; spec/decisions.md
2026-12-26), written by `sd ui-data` and shown by the web app.

The outlook of each trading day is appended once to the live log (CLAUDE.md §2 rule 7). The
replays are history and are written again on every update, beside each portfolio's accuracy
before 2000: no forecast is made without it.
"""

import json
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from second_derivative import livelog
from second_derivative.backtest import portfolio_gate as pg
from second_derivative.conventions.calendar import NEW_YORK, asof_cutoff, trading_days
from second_derivative.errors import DataError
from second_derivative.livelog import JsonValue
from second_derivative.portfolio import engine as en
from second_derivative.portfolio import margin as mg
from second_derivative.portfolio import replay as rp
from second_derivative.portfolio import returns as pr
from second_derivative.portfolio.config import ModelPortfolios
from second_derivative.store.asof import asof

LIVE_KIND = "portfolio"


def reading_day(now: datetime) -> date:
    """Return the newest trading day whose as-of cut-off (18:00 New York) has passed at `now`."""
    today = now.astimezone(NEW_YORK).date()
    days = trading_days(today - timedelta(days=14), today)
    return max(d for d in days if asof_cutoff(d) <= now)


def outlooks(
    assets: pd.DataFrame,
    bill_pct: float,
    excursions: np.ndarray,
    cfg: ModelPortfolios,
    as_of: date,
    settings: en.EngineSettings | None = None,
) -> dict[str, JsonValue]:
    """Return the day's outlook for every shown portfolio as the live log keeps it: fractions,
    drawdowns positive, keys as text ("0.9" = the 1-in-10 figure). A margin loan pays `bill_pct`
    plus the configured spread, percent a year."""
    spread = cfg.financing.loan_spread_pct_points
    rows = []
    for p in cfg.shown():
        rate = bill_pct + spread if p.leverage > 1.0 else 0.0
        o = en.outlook(assets, p, rate, as_of, settings, excursion_pool=excursions)
        rows.append({
            "id": p.id, "history_start": f"{o.history_start:%Y-%m-%d}",
            "history_end": f"{o.history_end:%Y-%m-%d}", "paths": o.paths,
            "horizons": {name: asdict(h) for name, h in o.horizons.items()},
            "margin": None if o.margin is None else asdict(o.margin),
        })  # fmt: skip
    out = {"seed": en.DEFAULT_SEED, "bill_pct": bill_pct, "loan_spread_pct_points": spread,
           "portfolios": rows}  # fmt: skip
    return cast(dict[str, JsonValue], json.loads(json.dumps(out, allow_nan=False)))


def background(
    assets: pd.DataFrame, close: pd.Series, low: pd.Series, gate: pd.DataFrame,
    cfg: ModelPortfolios, as_of: date,
) -> dict[str, object]:  # fmt: skip
    """Return what stands beside the outlook: each shown portfolio's accuracy before 2000 (`gate`
    is the phase-3c-i gate's rows) and every recovered decline replayed on it, oldest first."""
    cells = pg.cells(gate, pg.ENGINE)
    ids = [p.id for p in cfg.shown()]
    tests = pg.holm_table(cells, ids)
    rows = []
    for p in cfg.shown():
        note = pg.exceedance_note(cells, p.id)
        own = {c.horizon: [c.hits90, c.n] for c in cells if c.series == p.id}
        if note is None or set(own) != set(en.HORIZONS):
            raise DataError(f"{p.id}: the gate has no accuracy for every horizon; not shown")
        spread = cfg.financing.loan_spread_pct_points
        replays = rp.replay_all(assets, p, spread, close, low, as_of)
        rows.append({
            "id": p.id, "name": p.name, "note": note, "exceeded": own,
            "replays": [
                {
                    "peak": f"{r.peak:%Y-%m-%d}", "trough": f"{r.trough:%Y-%m-%d}",
                    "index": r.index_depth, "worst": r.worst_drawdown,
                    "sold_out": {str(k): v for k, v in r.first_breach_day.items()},
                }
                for r in replays
            ],
        })  # fmt: skip
    return {
        "as_of": as_of.isoformat(), "portfolios": rows,
        "tests": len(tests), "rejected": int(tests["rejects"].sum()),
    }  # fmt: skip


def update(
    con: duckdb.DuckDBPyConnection, now: datetime, log: Path, gate_csv: Path,
    cfg: ModelPortfolios, code: str, settings: en.EngineSettings | None = None,
) -> tuple[dict[str, object], bool]:  # fmt: skip
    """Log the outlook of the newest closed trading day, unless it is logged already or its close
    is not in the store yet, and return (`background`, whether an outlook was logged)."""
    if not gate_csv.exists():
        raise DataError(f"{gate_csv} missing: no portfolio forecast without its accuracy")
    gate = pd.read_csv(gate_csv, parse_dates=["origin"])
    day = reading_day(now)
    close, low = (asof(con, s, day)["value"] for s in (pr.SP500, pr.SP500_LOW))
    assets = pr.asset_returns(con, day)
    beside = background(assets, close, low, gate, cfg, day)
    if close.index[-1].date() != day or livelog.find(log, LIVE_KIND, day) is not None:
        return beside, False
    pool = mg.excursions(close, low, day, en.EngineSettings().ewma_lambda)
    payload = outlooks(assets, pr.bill_rate_pct(con, day), pool, cfg, day, settings)
    return beside, livelog.append(log, LIVE_KIND, day, payload, now.astimezone(UTC), code)[1]
