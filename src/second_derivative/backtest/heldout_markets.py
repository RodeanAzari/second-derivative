"""Held-out markets on the holdout (phase 4 step 2, part 8; spec/decisions.md 2026-12-22).

The 5 international versions of `config/international.yaml` scored on each held-out market's
whole history (Correction Risk, monthly OECD data). The markets' FRED series are fetched
inside the guard (or, in the dry run, read from the discovery markets' raw pages on disk),
stamped as the daily ingest stamps ALFRED downloads with a 101-day lag applied as a floor, and
loaded into an in-memory store, so the opening writes nothing to the main store or config.
Everything after loading goes through the same paths as the discovery pool (`weekly_feature`,
`market_label`, `scorecard.pooled_p`).
"""

import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import requests
import yaml

from second_derivative.backtest import controls
from second_derivative.backtest.features import weekly_feature
from second_derivative.backtest.labels import market_label, market_threshold
from second_derivative.backtest.window import Window
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.normalize import expanding_percentile
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.ingest import fred
from second_derivative.ingest.raw import Download
from second_derivative.ingest.stamping import alfred_rows, published_at
from second_derivative.store.asof import asof, write_observations
from second_derivative.store.schema import connect
from second_derivative.validation import bootstrap as bs
from second_derivative.validation import scorecard as sc
from second_derivative.validation.international import PLACEHOLDER, IntlIndicator, market_version
from second_derivative.validation.markets import MarketsConfig
from second_derivative.validation.montecarlo import random_walk
from second_derivative.validation.pooled_study import _spells, label_corr, pooled_auc

HELDOUT_SEED = 20261222
LAG_FLOOR_DAYS = 101  # the longest discovery OECD MEI lag after the 2026-12-19 p90 rule
MARKET_LABELS = Path("config/market_labels.yaml")
VOL_START, VOL_END = "1970-01-01", "1999-12-31"
GRID_START = date(1950, 1, 1)
NEGATIVE_DRAWS = 10
RW_MIN_MONTHS = 60  # random-walk control: percentile after 5 years, as the indicators
MIN_BLOCK_MONTHS = 12.0  # calendar-block bootstrap: never below the label horizon
NOISE_SD = controls.NOISE_SD

Floats = np.ndarray


@dataclass(frozen=True)
class Fetched:
    """One FRED series as downloaded: its vintage dates and observation pages, and the raw
    files that hold them (path, sha256)."""

    fred_id: str
    vintages: list[str]
    pages: list[bytes]
    files: list[tuple[str, str]] = field(default_factory=list)


Source = Callable[[str], Fetched | None]  # FRED id -> its download, None if FRED has no such


def fred_source(
    session: requests.Session, api_key: str, keep: Callable[[Download], tuple[str, str]]
) -> Source:
    """Return a source that downloads each series as the daily ingest does (vintage dates,
    then every real-time page) and keeps every file through `keep` (-> path, sha256). FRED's
    "series does not exist" gives None; any other failure raises."""

    def get(fred_id: str) -> Fetched | None:
        try:
            vintages = fred.vintage_dates(session, fred_id, api_key)
        except DataError as exc:
            if "does not exist" in str(exc):
                return None
            raise
        files = [keep(Download("fred", f"{fred_id}_vintage_dates.json",
                               f"{fred.VINTAGE_DATES_URL}?series_id={fred_id}",
                               json.dumps(vintages).encode()))]  # fmt: skip
        pages = fred.fetch(session, fred_id, api_key, vintages=vintages)
        files += [keep(p) for p in pages]
        return Fetched(fred_id, vintages, [p.content for p in pages], files)

    return get


def stored_source(con: duckdb.DuckDBPyConnection, data_dir: Path) -> Source:
    """Return a source that reads each series' newest raw files already on disk (the dry
    run's discovery markets): the vintage dates, then the pages in order until the count."""

    def newest(name: str) -> tuple[str, bytes] | None:
        row = con.execute(
            "SELECT path FROM raw_downloads WHERE source = 'fred' AND name = ? "
            "ORDER BY downloaded_at DESC LIMIT 1",
            [name],
        ).fetchone()
        return None if row is None else (str(row[0]), (data_dir / str(row[0])).read_bytes())

    def get(fred_id: str) -> Fetched | None:
        found = newest(f"{fred_id}_vintage_dates.json")
        if found is None:
            return None
        vintages = list(json.loads(found[1]))
        files = [found[0]]
        windows = fred.vintage_windows(vintages)
        pages: list[bytes] = []
        for w in range(len(windows)):
            offset = 0
            for page in range(fred._MAX_PAGES):
                name = (
                    f"{fred_id}_p{page}.json"
                    if len(windows) == 1
                    else f"{fred_id}_w{w}_p{page}.json"
                )
                got = newest(name)
                if got is None:
                    raise DataError(f"fred:{fred_id}: raw page {name} not on disk")
                files.append(got[0])
                pages.append(got[1])
                payload = json.loads(got[1])
                offset += len(payload["observations"])
                if offset >= int(payload["count"]) or not payload["observations"]:
                    break
        return Fetched(fred_id, vintages, pages, [(f, "") for f in files])

    return get


def floor_rows(rows: pd.DataFrame, floor_days: int) -> pd.DataFrame:
    """Return ALFRED store rows with the lag floor written in, giving under plain `asof` what
    `asof` gives for a dataset with `lag_floor`: a row dated by lag (no vintage) counts from no
    earlier than 18:00 New York on period date + `floor_days`, and is dropped when a row with a
    vintage for the same period counts by then (that revision would be the value read)."""
    if rows.empty:
        return rows
    out = rows.copy()
    keep = np.ones(len(out), dtype=bool)
    for i, (period, avail, vintage) in enumerate(
        zip(out["period_date"], out["available_at"], out["vintage"], strict=True)
    ):
        if not pd.isna(vintage):
            continue
        floor_at = pd.Timestamp(
            published_at((pd.Timestamp(period) + timedelta(days=floor_days)).date())
        )
        floored = max(pd.Timestamp(avail), floor_at)
        same = (out["period_date"] == period) & out["vintage"].notna()
        if (pd.to_datetime(out.loc[same, "available_at"]) <= floored).any():
            keep[i] = False
        else:
            out.loc[out.index[i], "available_at"] = floored
    return out[keep].reset_index(drop=True)


def load(fetched: Sequence[Fetched], loaded_at: datetime) -> duckdb.DuckDBPyConnection:
    """Return an in-memory store holding the downloads, stamped by `alfred_rows` with the
    101-day lag as a floor (series ids `fred:<FRED id>`)."""
    mem = connect(":memory:")
    for f in fetched:
        coverage = date.fromisoformat(f.vintages[0]) if f.vintages else None
        rows = alfred_rows(f"fred:{f.fred_id}", fred.parse(f.pages), LAG_FLOOR_DAYS,
                           coverage_start=coverage)  # fmt: skip
        write_observations(mem, floor_rows(rows, LAG_FLOOR_DAYS), loaded_at)
    return mem


def version_series(intl: IntlIndicator, cc: str) -> list[str]:
    """Return the FRED ids an indicator's version needs for market `cc`."""
    templates = [intl.source, *([intl.minus] if intl.minus else []), *intl.others]
    return [t.replace(PLACEHOLDER, cc) for t in templates]


def heldout_version(us: IndicatorSpec, intl: IntlIndicator, cc: str) -> IndicatorSpec:
    """Return `us` built for market `cc` exactly as `market_version` builds it for a discovery
    market (the pre-registered list names discovery markets only)."""
    return market_version(us, intl.model_copy(update={"markets": [cc]}), cc)


def frozen_vol_us(path: Path = MARKET_LABELS) -> float:
    """Return the frozen US volatility the discovery thresholds used."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not raw.get("frozen"):
        raise DataError(f"{path}: thresholds are not frozen")
    return float(raw["vol_us"])


@dataclass(frozen=True)
class MarketLabel:
    """A market's label inputs: the volatility behind T_m and the monthly label."""

    code: str
    first_month: str
    vol: float
    threshold: float
    label: pd.Series  # by month start; NaN while open


def market_labels(
    mem: duckdb.DuckDBPyConnection,
    markets: MarketsConfig,
    codes: Sequence[str],
    label_as_of: date,
    vol_us: float,
) -> dict[str, MarketLabel]:
    """Return each market's T_m (frozen rule, 1970-1999 volatility of its index) and label,
    from its share-price index as known on `label_as_of`."""
    out: dict[str, MarketLabel] = {}
    for cc in codes:
        levels = asof(mem, f"fred:{markets.markets[cc].share.id}", label_as_of)["value"]
        levels.index = pd.DatetimeIndex(levels.index)
        if levels.empty:
            raise DataError(f"{cc}: no share prices as known on {label_as_of}")
        r = np.log(levels[VOL_START:VOL_END]).diff().dropna()
        vol = float(r.std() * np.sqrt(12))
        t = market_threshold(vol, vol_us)
        out[cc] = MarketLabel(cc, f"{levels.index[0]:%Y-%m}", vol, t, market_label(levels, t))
    return out


def month_ends(window: Window) -> list[date]:
    """Return the last weekly grid date of each month, 1950 to the window's last week."""
    g = weekly_grid(GRID_START, window.grid_end)
    return [d for d, nxt in zip(g, [*g[1:], None], strict=True)
            if nxt is None or (nxt.year, nxt.month) != (d.year, d.month)]  # fmt: skip


def build_pool(
    mem: duckdb.DuckDBPyConnection,
    us: IndicatorSpec,
    intl: IntlIndicator,
    codes: Sequence[str],
    labels: Mapping[str, MarketLabel],
    ends: list[date],
) -> sc.Pool:
    """Return one indicator's held-out samples on the monthly calendar: each market's oriented
    expanding percentile at month ends and its label; masks = both known (whole history)."""
    sign = us.feeds["correction_risk"]
    months = pd.DatetimeIndex(ends).to_period("M").to_timestamp()
    xs, ys, ms = [], [], []
    for cc in codes:
        f = weekly_feature(mem, heldout_version(us, intl, cc), ends)
        x = f.tested.to_numpy(dtype="float64")
        x = x if sign == 1 else 100.0 - x
        y = labels[cc].label.reindex(months).to_numpy(dtype="float64")
        xs.append(x)
        ys.append(y)
        ms.append(~np.isnan(x) & ~np.isnan(y))
    return sc.Pool(tuple(codes), months, np.column_stack(xs), np.column_stack(ys),
                   np.column_stack(ms))  # fmt: skip


@dataclass
class Result:
    """One pooled test over the held-out markets (an indicator or a control)."""

    name: str
    kind: str  # "indicator", "positive" or "negative"
    markets: dict[str, tuple[int, float, float]] = field(default_factory=dict)  # events, AUC, p
    too_few: list[str] = field(default_factory=list)
    auc: float = float("nan")
    p: float = float("nan")
    ci: tuple[float, float] = (float("nan"), float("nan"))
    events: int = 0
    rho: float = float("nan")
    n_eff: float = float("nan")
    status: str = "tested"


def run_test(
    name: str,
    kind: str,
    pool: sc.Pool,
    settings: sc.Settings,
    seed: np.random.SeedSequence,
    per_market: bool = True,
) -> Result:
    """Return the pooled test (and with `per_market`, each market's M3) on the markets with at
    least `MIN_EVENTS` spells; the others are listed."""
    rng = np.random.default_rng(seed)
    res = Result(name, kind)
    keep: list[int] = []
    for j, cc in enumerate(pool.codes):
        n = _spells(pool.y[pool.masks[:, j], j])
        if n < sc.MIN_EVENTS:
            res.too_few.append(cc)
            continue
        keep.append(j)
        if per_market:
            xs, ys = sc._run(pool.x[:, j], pool.y[:, j], pool.masks[:, j])
            a, p = sc._m3(xs, ys, settings.surrogates, rng, settings.iaaft_iter)
            res.markets[cc] = (n, a, p)
    if not keep:
        res.status = "not enough events in any market"
        return res
    sub = sc.Pool(tuple(pool.codes[j] for j in keep), pool.months, pool.x[:, keep],
                  pool.y[:, keep], pool.masks[:, keep])  # fmt: skip
    res.auc, res.p = sc.pooled_p(sub, sub.masks, settings, rng)
    filled = np.column_stack([sc._mirror_fill(sub.x[:, j]) for j in range(sub.x.shape[1])])
    block = bs.block_length(filled, MIN_BLOCK_MONTHS)

    def stat(idx: np.ndarray) -> float:
        return pooled_auc(sub.x[idx], sub.y[idx], sub.masks[idx])

    draws = bs.stationary_bootstrap(stat, len(sub.months), block, settings.boot_reps, rng)
    res.ci = bs.interval(draws, 0.95)
    res.events = sum(_spells(sub.y[sub.masks[:, j], j]) for j in range(len(keep)))
    res.rho = label_corr(sub.y, sub.masks)
    m = len(keep)
    res.n_eff = (
        res.events / (1 + (m - 1) * res.rho)
        if m > 1 and not np.isnan(res.rho)
        else float(res.events)
    )
    return res


def positive_pool(base: sc.Pool, rng: np.random.Generator) -> sc.Pool:
    """Return the positive control: a noisy copy of each market's label as the feature."""
    x = np.column_stack(
        [controls.noisy_outcome(base.y[:, j], NOISE_SD, rng) for j in range(base.y.shape[1])]
    )
    masks = ~np.isnan(x) & ~np.isnan(base.y)
    return sc.Pool(base.codes, base.months, x, base.y, masks)


def negative_pool(base: sc.Pool, rng: np.random.Generator) -> sc.Pool:
    """Return a negative control: an independent random walk per market, as its expanding
    percentile after `RW_MIN_MONTHS` months, on the months with a label."""
    cols = []
    for _ in base.codes:
        walk = pd.Series(random_walk(len(base.months), rng), index=base.months)
        cols.append(expanding_percentile(walk, RW_MIN_MONTHS).to_numpy(dtype="float64"))
    x = np.column_stack(cols)
    masks = ~np.isnan(x) & ~np.isnan(base.y)
    return sc.Pool(base.codes, base.months, x, base.y, masks)


def label_pool(labels: Mapping[str, MarketLabel], ends: list[date]) -> sc.Pool:
    """Return every market's label on the monthly calendar (the controls' outcome)."""
    months = pd.DatetimeIndex(ends).to_period("M").to_timestamp()
    codes = tuple(labels)
    y = np.column_stack([labels[c].label.reindex(months).to_numpy(dtype="float64") for c in codes])
    return sc.Pool(codes, months, np.full(y.shape, np.nan), y, ~np.isnan(y))


Job = tuple[str, str, sc.Pool, sc.Settings, np.random.SeedSequence, bool]


def _run_job(job: Job) -> Result:
    name, kind, pool, settings, seed, per_market = job
    try:
        return run_test(name, kind, pool, settings, seed, per_market)
    except DataError as exc:
        return Result(name, kind, status=f"could not be scored: {exc}")


@dataclass(frozen=True)
class HeldoutMarkets:
    """What the component computed."""

    window: Window
    codes: tuple[str, ...]
    stand_in: bool  # the dry run's discovery markets
    labels: dict[str, MarketLabel]
    results: list[Result]
    no_series: dict[str, list[str]]  # indicator -> markets FRED has no series for
    files: list[tuple[str, str]]  # raw files read or kept (path, sha256)
    surrogates: int
    boot_reps: int


def run(
    source: Source,
    us_specs: Mapping[str, IndicatorSpec],
    intl: Mapping[str, IntlIndicator],
    markets: MarketsConfig,
    codes: Sequence[str],
    window: Window,
    settings: sc.Settings,
    loaded_at: datetime,
    workers: int,
    stand_in: bool,
    seed: int = HELDOUT_SEED,
) -> HeldoutMarkets:
    """Fetch, load and score the held-out markets (spec/decisions.md 2026-12-22, part 8)."""
    shares = {markets.markets[cc].share.id for cc in codes}
    inputs = {s for e in intl.values() for cc in codes for s in version_series(e, cc)}
    wanted = sorted(shares | inputs)
    got: dict[str, Fetched] = {}
    for fred_id in wanted:
        f = source(fred_id)
        if f is not None:
            got[fred_id] = f
    missing_share = [cc for cc in codes if markets.markets[cc].share.id not in got]
    if missing_share:
        raise DataError(f"no share-price series for {missing_share}")
    mem = load(list(got.values()), loaded_at)
    labels = market_labels(mem, markets, codes, window.label_as_of, frozen_vol_us())
    ends = month_ends(window)
    children = iter(np.random.SeedSequence(seed).spawn(len(intl) + 1 + NEGATIVE_DRAWS))
    jobs: list[Job] = []
    no_series: dict[str, list[str]] = {}
    for ind_id in sorted(intl):
        child = next(children)
        have = [cc for cc in codes if all(s in got for s in version_series(intl[ind_id], cc))]
        no_series[ind_id] = [cc for cc in codes if cc not in have]
        if not have:
            continue
        pool = build_pool(mem, us_specs[ind_id], intl[ind_id], have, labels, ends)
        jobs.append((ind_id, "indicator", pool, settings, child, True))
    base = label_pool(labels, ends)
    make, test = next(children).spawn(2)  # the control's draw and its test: separate streams
    pos = positive_pool(base, np.random.default_rng(make))
    jobs.append(("control_noisy_outcome", "positive", pos, settings, test, True))
    for k in range(NEGATIVE_DRAWS):
        make, test = next(children).spawn(2)
        neg = negative_pool(base, np.random.default_rng(make))
        jobs.append((f"control_random_walk_{k + 1}", "negative", neg, settings, test, False))
    mem.close()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_run_job, jobs, chunksize=1))
    files = [pair for f in got.values() for pair in f.files]
    return HeldoutMarkets(window, tuple(codes), stand_in, labels, results, no_series, files,
                          settings.surrogates, settings.boot_reps)  # fmt: skip


def frozen_settings() -> sc.Settings:
    """Return the settings of the tests: tier A's frozen surrogate count (all 5 versions are
    tier A) and the frozen bootstrap draws."""
    from second_derivative.backtest.scorecards import frozen_settings as scorecard_settings

    settings, by_tier = scorecard_settings()
    return replace(settings, surrogates=by_tier["A"])


def r_s(res: Result) -> tuple[int, int, int]:
    """Return (markets with p < 0.05 and AUC > 0.5, markets with AUC > 0.5, markets tested)."""
    vals = list(res.markets.values())
    r = sum(1 for _, a, p in vals if p < 0.05 and a > 0.5)
    return r, sum(1 for _, a, _ in vals if a > 0.5), len(vals)
