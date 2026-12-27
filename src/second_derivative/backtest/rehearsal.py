"""Holdout rehearsal: a scratch store with real dates and made-up values from 2000 on
(spec/decisions.md 2026-12-25), so the opening's own code can be run on the holdout window
without reading the holdout. No stored value of a period from 2000 on is read, here or later.
"""

import json
import zlib
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from second_derivative.backtest.heldout_markets import Fetched, Source
from second_derivative.backtest.scorecards import frozen_settings
from second_derivative.errors import DataError
from second_derivative.store.schema import connect
from second_derivative.validation import scorecard as sc

FROM = "2000-01-01"
WINDOW_NAME = "rehearsal (made-up values, not results)"
# Enough draws to run every line, too few for a result.
DRAWS = 99
SETTINGS = sc.Settings(surrogates=DRAWS, boot_reps=50, noise_reps=5, noise_rep_surrogates=DRAWS,
                       alarm_reps=DRAWS)  # fmt: skip
GROWTH = 0.5  # an always-positive series whose level moved by more than this share is a level
# The parameters of one fitted yield curve mean nothing apart: never reversed as levels.
CURVE = "fed_gsw:"
REVISION = 0.001  # size of a later vintage's difference from the first
# While levels run backwards, a day's high comes from the lows and its low from the highs.
_PARTNER = {"open": "open", "high": "low", "low": "high"}

Floats = NDArray[np.float64]


def counts() -> tuple[sc.Settings, dict[str, int]]:
    """Return the rehearsal's Monte Carlo settings and draws per tier."""
    return SETTINGS, dict.fromkeys(frozen_settings()[1], DRAWS)


def _backwards(n: int, m: int) -> NDArray[np.int64]:
    """Return m positions in a history of n: the last to the first, then forwards again, and so
    on."""
    k = np.arange(m) % (2 * n)
    return np.where(k < n, n - 1 - k, k - n)


def is_level(past: Floats, m: int) -> bool:
    """Return whether a series (its periods before 2000) is reversed in its log changes: always
    positive, and its level moved by more than `GROWTH` over the last m periods."""
    used = past[-m:]
    return bool(len(past) > 1 and (past > 0).all() and abs(used[-1] / used[0] - 1.0) > GROWTH)


def _levels(past: Floats, m: int) -> Floats:
    changes = np.diff(np.log(past))
    return np.asarray(past[-1] * np.exp(np.cumsum(changes[_backwards(len(changes), m)])))


def _values(series_id: str, past: Floats, m: int, rng: np.random.Generator) -> Floats:
    """Return m made-up values that follow `past`."""
    if len(past) < 2:  # a positive walk around 1 that returns to its mean
        x = np.zeros(m)
        for t in range(1, m):
            x[t] = 0.98 * x[t - 1] + 0.05 * rng.standard_normal()
        return np.asarray(np.exp(x))
    level = is_level(past, m) and not series_id.startswith(CURVE)
    return _levels(past, m) if level else np.asarray(past[_backwards(len(past), m)])


def _with_revisions(
    first: Floats, periods: NDArray[np.datetime64], past: Floats, rng: np.random.Generator
) -> Floats:
    """Return one value per row (rows ordered by period, then publication): the period's value,
    moved a little in every vintage after the first unless the series is only 0 and 1."""
    new = np.r_[True, periods[1:] != periods[:-1]]
    out: Floats = first[np.cumsum(new) - 1]
    if len(past) < 2 or not np.isin(past, (0.0, 1.0)).all():
        noise = 1.0 + REVISION * rng.standard_normal(len(out))
        out = np.where(new, out, out * noise)
    return out


def _rng(series_id: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(series_id.encode()))


def _made_up(series_id: str, periods: NDArray[np.datetime64], past: dict[str, Floats]) -> Floats:
    """Return the values of one series' rows from 2000 on. `past`: every series' periods before
    2000, newest vintage."""
    rng = _rng(series_id)
    own = past.get(series_id, np.empty(0))
    m = len(np.unique(periods))
    stem, _, field = series_id.rpartition(":")
    close = past.get(f"{stem}:close")
    if field in _PARTNER and close is not None and is_level(close, m):
        # From the close's last level, so that every made-up day keeps low <= close <= high.
        source = past[f"{stem}:{_PARTNER[field]}"].copy()
        if len(source) != len(close) or not (source > 0).all():
            raise DataError(f"{series_id}: prices do not line up with the close before 2000")
        source[-1] = close[-1]
        first = _levels(source, m)
    else:
        first = _values(series_id, own, m, rng)
    return _with_revisions(first, periods, own, rng)


def build_store(source: Path, target: Path) -> int:
    """Write the scratch store `target` (replaced if it exists) from the store `source`: periods
    before 2000 copied, later ones with their real dates and vintages and made-up values. Return
    how many values were made up."""
    if source.resolve() == target.resolve():
        raise DataError("the rehearsal store must not be the real one")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    con = connect(target)
    try:
        con.execute(f"ATTACH '{str(source).replace(chr(39), chr(39) * 2)}' AS real (READ_ONLY)")
        con.execute(
            "INSERT INTO observations SELECT * FROM real.observations WHERE period_date < ?", [FROM]
        )
        old = con.execute(
            "SELECT series_id, arg_max(value, available_at) AS value FROM observations "
            "GROUP BY series_id, period_date ORDER BY series_id, period_date"
        ).df()
        past = {str(k): g.to_numpy(dtype="float64") for k, g in old.groupby("series_id")["value"]}
        # The value column is left out on purpose: it is the holdout.
        rows = con.execute(
            "SELECT series_id, period_date, available_at, vintage, source, ingested_at "
            "FROM real.observations WHERE period_date >= ? "
            "ORDER BY series_id, period_date, available_at",
            [FROM],
        ).df()
        con.execute("DETACH real")
        value = np.empty(len(rows))
        periods = rows["period_date"].to_numpy(dtype="datetime64[D]")
        for series_id, at in rows.groupby("series_id").indices.items():
            value[at] = _made_up(str(series_id), periods[at], past)
        rows["value"] = value
        con.register("made", rows)
        con.execute(
            "INSERT INTO observations SELECT series_id, period_date, available_at, value, "
            "vintage, source, ingested_at FROM made"
        )
        con.unregister("made")
    finally:
        con.close()
    return len(rows)


def made_up_source(source: Source) -> Source:
    """Return `source` with the value of every period from 2000 on made up as in `build_store`,
    before anything is computed from it. Missing values stay missing."""

    def get(fred_id: str) -> Fetched | None:
        got = source(fred_id)
        if got is None:
            return None
        payloads = [json.loads(p) for p in got.pages]
        before: dict[str, tuple[str, float]] = {}
        later: dict[str, list[tuple[str, dict[str, str]]]] = defaultdict(list)
        for o in (o for p in payloads for o in p["observations"] if o["value"] != "."):
            day, published = str(o["date"]), str(o["realtime_start"])
            if day >= FROM:
                later[day].append((published, o))
            elif day not in before or published > before[day][0]:
                before[day] = (published, float(o["value"]))
        rows = [(day, o) for day in sorted(later)
                for _, o in sorted(later[day], key=lambda r: r[0])]  # fmt: skip
        if rows:
            past = np.array([before[d][1] for d in sorted(before)])
            periods = np.array([d for d, _ in rows], dtype="datetime64[D]")
            series_id = f"fred:{fred_id}"
            values = _made_up(series_id, periods, {series_id: past})
            for (_, o), v in zip(rows, values, strict=True):
                o["value"] = repr(float(v))
        return replace(got, pages=[json.dumps(p).encode() for p in payloads])

    return get
