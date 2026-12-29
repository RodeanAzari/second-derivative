"""Held-out markets component (phase 4 step 2, part 8; spec/decisions.md 2026-12-22)."""

import json
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import heldout_markets as hm
from second_derivative.backtest import holdout as ho
from second_derivative.backtest import holdout_run as hr
from second_derivative.backtest.labels import market_threshold
from second_derivative.backtest.window import DRY_RUN
from second_derivative.cli import HOLDOUT_BUILT
from second_derivative.errors import DataError
from second_derivative.indicators.registry import load_indicators
from second_derivative.ingest import fred
from second_derivative.ingest.raw import Download, save_raw
from second_derivative.ingest.stamping import alfred_rows
from second_derivative.store import asof as asof_mod
from second_derivative.store.asof import asof, write_observations
from second_derivative.store.schema import connect
from second_derivative.validation import bootstrap as bs
from second_derivative.validation import scorecard as sc
from second_derivative.validation.international import load_international, market_version
from second_derivative.validation.markets import load_markets
from second_derivative.validation.pooled_study import _spells, label_corr

NOW = datetime(2026, 12, 22, 12, tzinfo=UTC)
FAST = replace(sc.Settings(), surrogates=49, boot_reps=30, iaaft_iter=10)


def _page(series: pd.Series, realtime: str = "2005-01-01") -> bytes:
    """One FRED observations page: every period first published at `realtime`."""
    obs = [
        {"date": f"{d:%Y-%m-%d}", "realtime_start": realtime, "realtime_end": "9999-12-31",
         "value": "." if np.isnan(v) else f"{v:.6f}"}
        for d, v in series.items()
    ]  # fmt: skip
    return json.dumps({"count": len(obs), "observations": obs}).encode()


def _fetched(fred_id: str, series: pd.Series) -> hm.Fetched:
    return hm.Fetched(fred_id, ["2005-01-01"], [_page(series)])


# --- the lag floor ---------------------------------------------------------------------------


def _alfred() -> pd.DataFrame:
    """Three periods: history only; history revised 20 days after the period (before the
    floor); history revised 300 days after it (after the floor)."""
    rows = [
        ("1990-01-01", "1990-02-10", 1.0),  # first vintage of the series: history
        ("1990-02-01", "1990-02-10", 2.0),
        ("1990-02-01", "1990-02-21", 2.5),  # revision before period + 101 days
        ("1990-03-01", "1990-02-10", 3.0),
        ("1990-03-01", "1990-12-26", 3.5),  # revision after period + 101 days
    ]
    return pd.DataFrame(
        {
            "date": pd.to_datetime([r[0] for r in rows]).astype("datetime64[us]"),
            "realtime_start": pd.to_datetime([r[1] for r in rows]).astype("datetime64[us]"),
            "value": [r[2] for r in rows],
        }
    )


def test_floor_rows_reads_as_the_read_time_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Writing the floor in must give, under plain asof, exactly what asof's `lag_floor` gives
    on the unfloored rows, on every day (a floored history value never overrides a revision)."""
    rows = alfred_rows("fred:X", _alfred(), hm.LAG_FLOOR_DAYS)
    written = connect(":memory:")
    write_observations(written, hm.floor_rows(rows, hm.LAG_FLOOR_DAYS), NOW)
    floored_at_read = connect(":memory:")
    write_observations(floored_at_read, rows, NOW)
    days = pd.date_range("1990-01-15", "1991-03-01", freq="D")
    plain = {d: asof(written, "fred:X", d.date()) for d in days}
    monkeypatch.setattr(asof_mod, "lag_floor_days", lambda _sid: hm.LAG_FLOOR_DAYS)
    for d in days:
        expected = asof(floored_at_read, "fred:X", d.date())
        got = plain[d]
        assert list(got.index) == list(expected.index), d
        assert got["value"].tolist() == expected["value"].tolist(), d
        assert got["first_available_at"].tolist() == expected["first_available_at"].tolist(), d
    # and the floor bites: January 1990 is not known before period + 101 days
    assert pd.Timestamp("1990-01-01") not in plain[pd.Timestamp("1990-04-10")].index
    assert pd.Timestamp("1990-01-01") in plain[pd.Timestamp("1990-04-12")].index


# --- sources ---------------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status_code, self.content, self.text = status, body, body.decode()


class _FakeSession:
    """FRED as a dict: series id -> (vintages, page) or missing (HTTP 400 does not exist)."""

    def __init__(self, data: dict[str, pd.Series], broken: str = "") -> None:
        self.data, self.broken, self.calls = data, broken, 0

    def get(self, url: str, params: dict[str, str], timeout: float) -> _FakeResponse:
        self.calls += 1
        sid = params["series_id"]
        if sid == self.broken:
            return _FakeResponse(500, b"server error")
        if sid not in self.data:
            return _FakeResponse(
                400, b'{"error_message": "Bad Request.  The series does not exist."}'
            )
        if url == fred.VINTAGE_DATES_URL:
            return _FakeResponse(
                200, json.dumps({"count": 1, "vintage_dates": ["2005-01-01"]}).encode()
            )
        return _FakeResponse(200, _page(self.data[sid]))


def _series(n: int = 24, start: str = "1990-01-01") -> pd.Series:
    return pd.Series(np.arange(1.0, n + 1), index=pd.date_range(start, periods=n, freq="MS"))


def test_fred_source_keeps_every_file_and_names_missing_series() -> None:
    kept: list[Download] = []

    def keep(d: Download) -> tuple[str, str]:
        kept.append(d)
        return d.name, "sha"

    session = _FakeSession({"A": _series()}, broken="B")
    get = hm.fred_source(session, "secret", keep)  # type: ignore[arg-type]  # a test double
    got = get("A")
    assert got is not None
    assert got.vintages == ["2005-01-01"]
    assert len(got.pages) == 1
    assert [d.name for d in kept] == ["A_vintage_dates.json", "A_p0.json"]
    assert all("secret" not in d.url for d in kept)
    assert got.files == [("A_vintage_dates.json", "sha"), ("A_p0.json", "sha")]
    assert get("NOPE") is None  # FRED: the series does not exist
    with pytest.raises(DataError, match="HTTP 500"):  # any other failure is loud
        get("B")


def test_stored_source_reads_back_the_newest_raw_pages(tmp_path: Path) -> None:
    con = connect(":memory:")
    old, new = _series(12), _series(24)
    for at, s in ((datetime(2026, 11, 1, tzinfo=UTC), old), (NOW, new)):
        save_raw(con, tmp_path, Download("fred", "A_vintage_dates.json", "u",
                                         json.dumps(["2005-01-01"]).encode()), at)  # fmt: skip
        save_raw(con, tmp_path, Download("fred", "A_p0.json", "u", _page(s)), at)
    got = hm.stored_source(con, tmp_path)("A")
    assert got is not None
    assert got.pages == [_page(new)]  # the newest download, not the older one
    assert hm.stored_source(con, tmp_path)("MISSING") is None
    save_raw(con, tmp_path, Download("fred", "C_vintage_dates.json", "u",
                                     json.dumps(["2005-01-01"]).encode()), NOW)  # fmt: skip
    with pytest.raises(DataError, match="not on disk"):
        hm.stored_source(con, tmp_path)("C")


# --- versions and labels ---------------------------------------------------------------------


def test_heldout_version_is_the_discovery_build_for_another_market() -> None:
    specs, intl = load_indicators(), load_international().indicators
    entry = intl["curve_10y3m"]
    disc = market_version(specs["curve_10y3m"], entry, "DE")
    held = hm.heldout_version(specs["curve_10y3m"], entry, "CA")
    assert held.source.series == "IRLTLT01CAM156N"
    assert held.source.minus is not None
    assert held.source.minus.series == "IR3TIB01CAM156N"
    assert held.feeds == disc.feeds
    assert held.transform == disc.transform
    assert held.max_staleness_days == disc.max_staleness_days
    assert hm.version_series(entry, "CA") == ["IRLTLT01CAM156N", "IR3TIB01CAM156N"]


def _share(seed: int, start: str = "1960-01-01", end: str = "2026-09-01") -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="MS")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.005, 0.05, len(idx)))), index=idx)


def test_market_labels_use_1970_1999_volatility_and_data_known_at_the_label_date() -> None:
    markets = load_markets()
    share_id = markets.markets["CA"].share.id
    s = _share(1)
    mem = hm.load([_fetched(share_id, s)], NOW)
    lab = hm.market_labels(mem, markets, ["CA"], date(1999, 12, 31), 0.12326)["CA"]
    # the index as known on 1999-12-31 ends in September 1999 (the 101-day floor)
    r = np.log(s["1970-01-01":"1999-09-01"]).diff().dropna()
    vol = float(r.std() * np.sqrt(12))
    assert lab.vol == pytest.approx(vol)
    assert lab.threshold == market_threshold(vol, 0.12326)
    # nothing after the label date's knowledge: the newest index month known on 1999-12-31 is
    # the one at least 101 days old, and no label reaches past it
    assert lab.label.index.max() <= pd.Timestamp("1999-09-21")
    assert lab.label.loc["1999-01-01":].isna().all()  # its 12 months are still open


# --- the tests -------------------------------------------------------------------------------


def _pool(signal: float, seed: int, n_markets: int = 3, months: int = 360) -> sc.Pool:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1970-01-01", periods=months, freq="MS")
    ys, xs = [], []
    for _ in range(n_markets):
        y = (np.sin(np.arange(months) / 9.0 + rng.uniform(0, 6)) > 0.6).astype(float)
        x = signal * y + rng.normal(0, 1, months)
        x = pd.Series(x).rolling(3, min_periods=1).mean().to_numpy()
        ys.append(y)
        xs.append(x)
    y, x = np.column_stack(ys), np.column_stack(xs)
    return sc.Pool(tuple(f"M{j}" for j in range(n_markets)), idx, x, y, np.ones_like(y, dtype=bool))


def test_a_signal_is_found_and_a_null_is_not() -> None:
    hit = hm.run_test("s", "indicator", _pool(1.5, 1), FAST, np.random.SeedSequence(1))
    null = hm.run_test("n", "indicator", _pool(0.0, 2), FAST, np.random.SeedSequence(2))
    assert hit.p < 0.05
    assert hit.auc > 0.6
    assert hit.ci[0] > 0.5
    assert null.p > 0.05
    assert null.ci[0] < 0.5 < null.ci[1]
    assert set(hit.markets) == {"M0", "M1", "M2"}
    assert hm.r_s(hit)[0] >= 2


def test_markets_with_few_events_are_left_out_and_n_eff_follows_the_label_correlation() -> None:
    p = _pool(1.0, 3)
    y = p.y.copy()
    y[:, 2] = 0.0
    y[100:110, 2] = 1.0  # one spell only
    few = sc.Pool(p.codes, p.months, p.x, y, p.masks)
    res = hm.run_test("s", "indicator", few, FAST, np.random.SeedSequence(3))
    assert res.too_few == ["M2"]
    assert set(res.markets) == {"M0", "M1"}
    sub_y = y[:, :2]
    events = sum(_spells(sub_y[:, j]) for j in range(2))
    assert res.events == events
    rho = label_corr(sub_y, np.ones_like(sub_y, dtype=bool))
    assert res.n_eff == pytest.approx(events / (1 + rho))


def test_the_block_length_is_measured_on_the_filled_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _pool(1.5, 1)
    pool.x[:120, 1] = np.nan
    pool.masks[:120, 1] = False
    seen = []
    block_length = bs.block_length

    def watched(x: np.ndarray, least: float) -> float:
        seen.append(x)
        return block_length(x, least)

    monkeypatch.setattr(bs, "block_length", watched)
    hm.run_test("s", "indicator", pool, FAST, np.random.SeedSequence(1), per_market=False)
    np.testing.assert_array_equal(seen[0], sc.fill_columns(pool.x))


def test_no_market_with_events_is_reported_not_scored() -> None:
    p = _pool(1.0, 4)
    flat = sc.Pool(p.codes, p.months, p.x, np.zeros_like(p.y), p.masks)
    res = hm.run_test("s", "indicator", flat, FAST, np.random.SeedSequence(4))
    assert res.status == "not enough events in any market"
    assert np.isnan(res.p)


def test_controls() -> None:
    base = _pool(0.0, 5)
    labels = sc.Pool(base.codes, base.months, np.full(base.y.shape, np.nan), base.y, base.masks)
    pos = hm.positive_pool(labels, np.random.default_rng(1))
    assert hm.run_test("pos", "positive", pos, FAST, np.random.SeedSequence(1)).p < 0.05
    neg = hm.negative_pool(labels, np.random.default_rng(2))
    assert np.isnan(neg.x[: hm.RW_MIN_MONTHS - 1]).all()  # percentile only after 60 months
    assert not neg.masks[: hm.RW_MIN_MONTHS - 1].any()


# --- end to end ------------------------------------------------------------------------------


def _world() -> dict[str, hm.Fetched]:
    """CA and CH with a share index and a 10-year yield whose rise leads the drops; FR with a
    share index only (FRED has no yield for it)."""
    markets = load_markets()
    out: dict[str, hm.Fetched] = {}
    for k, cc in enumerate(("CA", "CH", "FR")):
        s = _share(10 + k)
        out[markets.markets[cc].share.id] = _fetched(markets.markets[cc].share.id, s)
        if cc != "FR":
            fwd = np.log(s).shift(-12) - np.log(s)
            y10 = 5 - 20 * fwd.fillna(0).rolling(3, min_periods=1).mean()
            out[f"IRLTLT01{cc}M156N"] = _fetched(f"IRLTLT01{cc}M156N", y10)
    return out


def test_run_end_to_end_is_deterministic_and_lists_missing_series() -> None:
    world = _world()
    intl = {"ust10_rise": load_international().indicators["ust10_rise"]}
    args = (load_indicators(), intl, load_markets(), ["CA", "CH", "FR"], DRY_RUN, FAST, NOW, 2)
    a = hm.run(world.get, *args, stand_in=False)
    b = hm.run(world.get, *args, stand_in=False)
    assert a.no_series == {"ust10_rise": ["FR"]}
    names = [r.name for r in a.results]
    assert names[:2] == ["ust10_rise", "control_noisy_outcome"]
    assert len(names) == 2 + hm.NEGATIVE_DRAWS
    assert [(r.auc, r.p) for r in a.results] == [(r.auc, r.p) for r in b.results]
    ind = a.results[0]
    assert set(ind.markets) <= {"CA", "CH"}
    assert ind.auc > 0.5
    text = hr.heldout_markets_report(a, NOW, "snap", "cmd")
    parts = ("# Held-out markets on the dry run window", "2026-12-22, part 8",
             "FRED has no series for FR", "## Thresholds", "Not investment advice")  # fmt: skip
    for part in parts:
        assert part in text


def test_a_market_without_share_prices_stops_the_run() -> None:
    world = _world()
    del world[load_markets().markets["CH"].share.id]
    intl = {"ust10_rise": load_international().indicators["ust10_rise"]}
    with pytest.raises(DataError, match="no share-price series"):
        hm.run(world.get, load_indicators(), intl, load_markets(), ["CA", "CH"], DRY_RUN, FAST,
               NOW, 1, stand_in=False)  # fmt: skip


def test_component_is_built_and_guarded() -> None:
    assert "heldout_markets" in HOLDOUT_BUILT
    assert "heldout_markets" in ho.COMPONENTS
