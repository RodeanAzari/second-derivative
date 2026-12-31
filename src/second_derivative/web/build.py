"""Weekly score history for the web app, 1950 to today (`sd ui-data`).

Each indicator's percentile is computed as known on each weekly grid date, by the code the
backtests use (§2 rule 6), and kept: what was known in a past week does not change once its data
are in the store, so an update computes only new weeks and the last `UNSETTLED_DAYS`. The folder
is keyed by the code that made it (`FEATURE_INPUTS`): a change to an indicator starts it again.
No test is computed on any week (spec/decisions.md 2026-12-25).
"""

import json
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from second_derivative.analog.library import (
    SCORE_CACHE_INPUTS,
    EpisodeTags,
    build_episodes,
    load_tags,
    read_score_cache,
    tag_names,
)
from second_derivative.analog.match import match_week
from second_derivative.analog.snapshot import window_weeks
from second_derivative.backtest import baselines as bl
from second_derivative.backtest import readouts_report as rr
from second_derivative.backtest import recession
from second_derivative.backtest import sector_ranking as rk
from second_derivative.backtest.composite_report import Run
from second_derivative.backtest.features import weekly_feature
from second_derivative.backtest.scorecards import score_labels
from second_derivative.backtest.window import holdout
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.schema import IndicatorSpec, Score
from second_derivative.provenance import matching_cache
from second_derivative.scores import readout as ro
from second_derivative.scores.composite import Member, build, rank
from second_derivative.scores.config import CategoryTable, ScoresConfig
from second_derivative.sectors.registry import load_sectors
from second_derivative.store.asof import asof
from second_derivative.store.schema import connect, worker_reader
from second_derivative.volatility import implied as vi
from second_derivative.volatility import realised as rv
from second_derivative.volatility.config import load_volatility_config

OWN_SCORES: tuple[Score, ...] = ("correction_risk", "recession_risk", "bottoming", "rebound")
FEATURES, META, MEMBERS = "features.parquet", "meta.json", "members.json"
RECESSION = "recession.parquet"  # Recession Risk as shown: a chance, from the yield curve alone
ANALOGS, PORTFOLIOS, EVIDENCE = "analogs.json", "portfolios.json", "evidence.json"
SECTORS, SECTOR_WEEKS = "sectors.json", 104
# Most sources are downloaded on Saturdays, so a week computed on its Friday evening can miss
# values already public by then. Weeks this recent are computed again on every update.
UNSETTLED_DAYS = 28
VOLATILITY, VOL_FROM = "volatility.parquet", date(1990, 1, 1)
VOL = tuple(rr.VOLATILITY.values())


# What a stored weekly percentile depends on; everything else is computed again on every update.
FEATURE_INPUTS = (*SCORE_CACHE_INPUTS, "src/second_derivative/backtest/features.py")


def folder(data_dir: Path, code: str | None) -> Path | None:
    """Return the app's folder for this code: the one already built, else a new one named by the
    commit `code`; None if there is none and `code` is missing or has uncommitted changes."""
    root = data_dir / "derived" / "web"
    found = matching_cache(root, FEATURE_INPUTS)
    if found is not None:
        return found
    return root / code if code and "-dirty" not in code and " " not in code else None


@contextmanager
def store_copy(db: Path, where: Path) -> Iterator[Path]:
    """Yield a copy of the store in `where`, deleted afterwards: a long build must not hold the
    store the scheduled jobs write to. The store is held only while it is copied."""
    where.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(suffix=".duckdb", dir=where)
    os.close(fd)
    try:
        con = connect(db)
        try:
            shutil.copyfile(db, name)
        finally:
            con.close()
        yield Path(name)
    finally:
        Path(name).unlink(missing_ok=True)


def _feature(args: tuple[str, str, IndicatorSpec, list[date]]) -> pd.DataFrame:
    db, name, spec, grid = args
    try:
        f = weekly_feature(worker_reader(db), spec, grid)
    except DataError as e:
        if "no value on any grid date" not in str(e):
            raise
        # A few new weeks on which a source is stale: missing, as §5 says.
        nan = pd.Series(np.nan, index=pd.DatetimeIndex(grid))
        return pd.DataFrame({f"value:{name}": nan, f"pct:{name}": nan})
    return pd.DataFrame({f"value:{name}": f.value, f"pct:{name}": f.pct})


def members_of(specs: Mapping[str, IndicatorSpec], cfg: ScoresConfig, score: Score) -> list[str]:
    """Return the ids of the indicators that make up `score`."""
    if score not in OWN_SCORES:
        raise DataError(f"{score} has no composite of its own")
    return [i for i in cfg.display(score).members if i in specs]


def read_frame(path: Path) -> pd.DataFrame:
    """Return a weekly Parquet file indexed by week."""
    frame: pd.DataFrame = duckdb.read_parquet(str(path)).df().set_index("week")
    frame.index = pd.DatetimeIndex(frame.index).as_unit("s")
    return frame


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    """Write a weekly frame to Parquet, through a temporary file."""
    out = frame.copy()
    out.index = pd.DatetimeIndex(out.index)
    out.index.name = "week"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    duckdb.from_df(out.reset_index()).write_parquet(str(tmp))
    tmp.replace(path)


def update_features(
    db: str, specs: Mapping[str, IndicatorSpec], names: list[str], grid: list[date],
    path: Path, workers: int,
) -> tuple[pd.DataFrame, int]:  # fmt: skip
    """Return every indicator's weekly value and percentile on `grid`, computing only the weeks
    missing from `path` and the unsettled last ones, and how many weeks were computed."""
    if not grid:
        raise DataError("empty grid")
    old = read_frame(path) if path.exists() else None
    if old is not None:
        old = old.loc[: pd.Timestamp(grid[-1] - timedelta(days=UNSETTLED_DAYS))]
    have = set() if old is None else {d.date() for d in old.index}
    todo = [d for d in grid if d not in have]
    every = bl.feature_specs(specs) | {n: specs[n] for n in names}
    wanted = sorted({*names, *VOL})
    jobs = [(db, n, every[n], todo) for n in wanted]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        new = pd.concat(list(pool.map(_feature, jobs)), axis=1)
    new.index = pd.DatetimeIndex(new.index).as_unit("s")
    if old is not None:
        if list(old.columns) != list(new.columns):
            raise DataError(f"{path}: its indicators differ from the configured ones")
        new = pd.concat([old, new]).sort_index()
    write_frame(new, path)
    return new, len(todo)


def volatility_history(
    con: duckdb.DuckDBPyConnection, closes: pd.Series, as_of: date
) -> pd.DataFrame:
    """Return, per session since 1990 and for each window, the matching Cboe index and the
    realised volatility of the window just ended, in volatility points. Shown, never scored."""
    cfg = load_volatility_config()
    recent = closes.loc[pd.Timestamp(VOL_FROM) :]
    daily = rv.close_to_close_variance(recent)
    sessions = pd.DatetimeIndex(recent.index)
    out = pd.DataFrame(index=sessions)
    for days in cfg.windows_calendar_days:
        implied = asof(con, vi.MATCHING_INDEX[days], as_of)["value"]
        implied.index = pd.DatetimeIndex(implied.index).as_unit("s")
        out[f"implied_{days}"] = implied.reindex(sessions)
        out[f"realised_{days}"] = rv.volatility_pct(rv.window_variance(
            daily, sessions, days, side="trailing",
            trading_days_per_year=cfg.trading_days_per_year,
        ))  # fmt: skip
    return out


def score_run(
    features: pd.DataFrame, specs: Mapping[str, IndicatorSpec], cfg: ScoresConfig,
    table: CategoryTable, score: Score,
) -> Run:  # fmt: skip
    """Return `score`'s composite and published percentile from the weekly features."""
    ids = members_of(specs, cfg, score)
    members = tuple(Member(i, specs[i].category, int(specs[i].feeds[score])) for i in ids)
    pct = features[[f"pct:{i}" for i in ids]].set_axis(ids, axis=1)
    comp = build(pct, members, table.weights(score))
    return Run(members, pct, comp, rank(comp.raw, cfg.display(score).min_rank_weeks))


def analog_record(
    panel: pd.DataFrame,
    week: pd.Timestamp,
    spx: pd.Series,
    usrec: pd.Series,
    tags: Mapping[str, EpisodeTags],
) -> dict[str, object]:
    """Return the past weeks most like `week` and what followed each, as the analogs page shows
    them. Declines are fractions; weeks are the episode's own calendar weeks. `weeks_seen` is how
    much of the year after a match its episode's record holds: nothing later is read. Near misses
    are left out: they compare a score with its outcome, which the app never does after 1999
    (spec/decisions.md 2026-12-25)."""
    grid = pd.DatetimeIndex(weekly_grid(spx.index[0].date(), week.date())).as_unit("s")
    m = match_week(panel, week, spx, usrec, grid, tags, near_miss_weeks=grid[:0])
    out: dict[str, object] = {"week": f"{week:%Y-%m-%d}", "candidates": m.n_candidates}
    if m.forecast is None or m.benchmark is None:
        return out | {"matches": []}
    rows = []
    for r, gaps in zip(m.forecast.matches.to_dict("records"), m.differences, strict=True):
        e, ratio = m.episodes[str(r["episode"])], float(r["speed_ratio"])
        clock = pd.Timestamp(str(r["week"]))
        end = pd.Timestamp(window_weeks(e, grid).index[-1])
        left = int(grid.searchsorted(end)) - int(grid.searchsorted(clock))
        rows.append({
            "episode": e.id, "part": e.kind == "leg", "peak": f"{e.decline.peak:%Y-%m-%d}",
            "depth": e.decline.depth, "tier": e.decline.tier, "tags": tag_names(e, tags),
            "week": f"{clock:%Y-%m-%d}", "from_peak": int(r["weeks_from_peak"]),
            "from_low": int(r["weeks_from_trough"]), "similarity": float(r["similarity"]),
            "fall": float(r["further_decline"]),
            "weeks_to_low": round(float(r["weeks_to_low"]) * ratio),
            "weeks_seen": min(left, round(52 * ratio)), "cut": bool(r["censored"]),
            "record_end": f"{end:%Y-%m-%d}", "differs": gaps,
        })  # fmt: skip
    f = m.forecast
    falls = f.ranges.loc["further_decline"].to_numpy(dtype="float64")
    return out | {
        "matches": rows, "best": f.best_similarity, "typical": f.typical_similarity,
        "agreement": f.agreement, "falls": falls.tolist(),
        "benchmark": m.benchmark.tolist(),
    }  # fmt: skip


def write_json(value: object, path: Path) -> None:
    """Write strict JSON through a temporary file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sector_record(levels: pd.DataFrame, market: pd.Series, as_of: date) -> dict[str, object]:
    """Return the sectors' order on `as_of`, riskiest first, with their places 3 and 12 months
    earlier and their path over two years (100 = riskiest). It holds no outcome."""
    now = pd.Timestamp(as_of)
    earlier = [now - pd.DateOffset(months=m) for m in (3, 12)]
    path = [now - pd.Timedelta(weeks=k) for k in range(SECTOR_WEEKS, -1, -1)]
    s = rk.standing(levels, market, [*earlier, *path])
    place = s.score.rank(axis=1, ascending=False, method="min")
    n = s.score.notna().sum(axis=1)
    share = (100.0 * (s.score.sub(1.0)).div(n - 1.0, axis=0)).iloc[2:]
    rows = []
    for c in load_sectors():
        if np.isnan(place[c.id].iloc[-1]):
            continue
        rows.append({
            "id": c.id, "name": c.name, "loose": c.experimental,
            "place": int(place[c.id].iloc[-1]),
            "tied": int((place.iloc[-1] == place[c.id].iloc[-1]).sum()) > 1,
            "before": [None if np.isnan(v) else int(v) for v in place[c.id].iloc[:2]],
            "volatility": float(s.volatility[c.id].iloc[-1]) * rk.DAYS**0.5,
            "below": 1.0 - float(np.exp(-s.drawdown[c.id].iloc[-1])),
            "path": [None if np.isnan(v) else round(float(v), 1) for v in share[c.id]],
        })  # fmt: skip
    rows.sort(key=lambda r: (r["place"], r["name"]))
    return {"as_of": f"{now:%Y-%m-%d}", "last_day": f"{s.last_day.iloc[-1]:%Y-%m-%d}",
            "sectors": rows}  # fmt: skip


def build_all(
    db: str, out: Path, specs: Mapping[str, IndicatorSpec], cfg: ScoresConfig,
    table: CategoryTable, as_of: date, now: datetime, code: str, workers: int,
) -> dict[str, object]:  # fmt: skip
    """Bring the app's files in `out` up to `as_of` and return what `meta.json` says."""
    window = holdout(as_of)
    grid = bl.grid(window)
    names = sorted({i for s in OWN_SCORES for i in members_of(specs, cfg, s)})
    features, computed = update_features(db, specs, names, grid, out / FEATURES, workers)
    con = connect(Path(db))
    try:
        labels = score_labels(con, window)
        prices = pd.DataFrame({
            k: asof(con, f"yahoo:{t}:close", as_of)["value"]
            for k, t in (("spx", "^GSPC"), ("ndx", "^IXIC"))
        })  # fmt: skip
        usrec = asof(con, "fred:USREC", as_of)["value"]
        prices.index = pd.DatetimeIndex(prices.index).as_unit("s")
        vol_history = volatility_history(con, prices["spx"].dropna(), as_of)
        snapshot = con.execute("SELECT max(ingested_at) FROM observations").fetchone()
    finally:
        con.close()
    usrec.index = pd.DatetimeIndex(usrec.index).as_unit("s")
    closes = prices["spx"].dropna()
    labels.index = pd.DatetimeIndex(labels.index).as_unit("s")
    vol = features[[f"value:{v}" for v in VOL]].set_axis(list(VOL), axis=1)
    inp = rr.Inputs(labels, closes, vol)
    tops = ro.market_tops(closes)
    runs: dict[str, Run] = {s: score_run(features, specs, cfg, table, s) for s in OWN_SCORES}
    for s, r in runs.items():
        ro.save_outputs(r, out / "scores" / f"{s}.parquet")
    for name in rr.SCORES:
        r = runs[rr.OWN_RUN.get(name, name)]
        table_ = rr.score_readouts(name, r, inp, tops, specs, table, cfg)
        write_frame(table_, out / "readouts" / f"{name}.parquet")
    normal = read_frame(out / "readouts" / "recession_risk.parquet")["normal_level"]
    curve = features[f"value:{recession.CURVE}"]
    write_frame(recession.shown(curve, labels["recession_risk"], normal), out / RECESSION)
    level = read_frame(out / "readouts" / "correction_risk.parquet")["level"]
    week = pd.Timestamp(level.index[level.notna()][-1])  # the last week the app shows
    write_json(
        analog_record(
            read_score_cache(out / "scores"),
            week,
            closes,
            usrec,
            load_tags(build_episodes("spx", closes, usrec)),
        ),
        out / ANALOGS,
    )
    members = {
        s: [
            {"id": m.id, "name": specs[m.id].name, "category": m.category, "sign": m.sign}
            for m in r.members
        ]
        for s, r in runs.items()
    }
    (out / MEMBERS).write_text(json.dumps(members, indent=1), encoding="utf-8")
    write_frame(prices, out / "prices.parquet")
    write_frame(vol_history, out / VOLATILITY)
    write_frame(usrec.to_frame("usrec"), out / "usrec.parquet")
    meta: dict[str, object] = {
        "as_of": as_of.isoformat(), "week": grid[-1].isoformat(), "built_at": now.isoformat(),
        "code": code, "snapshot": str(snapshot[0]) if snapshot else "", "weeks_computed": computed,
    }  # fmt: skip
    write_json(meta, out / META)
    return meta
