"""Holdout rehearsal: the scratch store and its made-up values (spec/decisions.md 2026-12-25)."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative import cli
from second_derivative.backtest import rehearsal as rh
from second_derivative.backtest.heldout_markets import Fetched
from second_derivative.errors import DataError
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect

NOW = datetime(2026, 12, 25, 12, tzinfo=UTC)
OLD = pd.bdate_range("1999-10-01", "1999-12-31")
NEW = pd.bdate_range("2000-01-03", "2000-05-31")  # longer than the history: turns round

MONTHS = pd.date_range("1999-07-01", "2000-03-01", freq="MS")


def _rows(series: str, days: pd.DatetimeIndex, values: np.ndarray, lag: int = 0) -> pd.DataFrame:
    return pd.DataFrame({
        "series_id": series, "period_date": days,
        "available_at": (days + pd.Timedelta(days=lag, hours=18)).tz_localize("America/New_York"),
        "value": values, "vintage": pd.NaT if lag == 0 else days + pd.Timedelta(days=lag),
        "source": "test",
    })  # fmt: skip


def _history() -> dict[str, np.ndarray]:
    """Prices that double, the same days' returns, a rate, a recession flag."""
    rng = np.random.default_rng(3)
    r = 0.011 + 0.02 * rng.standard_normal(len(OLD))
    close = 100.0 * np.exp(np.cumsum(r))
    span = 0.01 * rng.random((2, len(OLD)))
    return {
        "x:P:close": close, "x:P:open": close, "x:P:high": close * (1 + span[0]),
        "x:P:low": close * (1 - span[1]), "x:R": r, "x:RATE": 5.0 + 0.1 * rng.random(len(OLD)),
        "fed_gsw:c:TAU1": np.linspace(1.0, 9.0, len(OLD)),
        "x:REC": (np.arange(len(OLD)) > 40).astype(float),
    }  # fmt: skip


def _source(path: Path, scale: float) -> Path:
    """A store whose values from 2000 on are `scale` times something no made-up value equals."""
    con = connect(path)
    for series, values in _history().items():
        write_observations(con, _rows(series, OLD, values), NOW)
        write_observations(con, _rows(series, NEW, np.full(len(NEW), scale)), NOW)
        write_observations(con, _rows(series, NEW, np.full(len(NEW), 2 * scale), lag=30), NOW)
    write_observations(con, _rows("x:NEW", NEW, np.full(len(NEW), scale)), NOW)
    # A monthly series: a period on 2000-01-01 itself, and history revised after publication.
    old, new = MONTHS[:6], MONTHS[6:]
    write_observations(con, _rows("x:M", old, np.arange(6.0) + 10), NOW)
    write_observations(con, _rows("x:M", old, np.arange(6.0) + 12, lag=400), NOW)
    write_observations(con, _rows("x:M", new, np.full(len(new), scale)), NOW)
    con.close()
    return path


def _read(path: Path) -> pd.DataFrame:
    con = duckdb.connect(str(path), read_only=True)
    try:
        return con.execute(
            "SELECT * FROM observations ORDER BY series_id, period_date, available_at"
        ).df()
    finally:
        con.close()


@pytest.fixture
def made(tmp_path: Path) -> pd.DataFrame:
    rh.build_store(_source(tmp_path / "real.duckdb", 7777.0), tmp_path / "s" / "scratch.duckdb")
    return _read(tmp_path / "s" / "scratch.duckdb")


def _first(made: pd.DataFrame, series: str) -> np.ndarray:
    """The first-published values from 2000 on."""
    rows = made[(made["series_id"] == series) & (made["period_date"] >= rh.FROM)]
    return rows.drop_duplicates("period_date")["value"].to_numpy()


def test_no_value_from_2000_on_reaches_the_scratch_store(
    made: pd.DataFrame, tmp_path: Path
) -> None:
    other = _source(tmp_path / "other.duckdb", -1234.5)
    n = rh.build_store(other, tmp_path / "scratch2.duckdb")
    again = _read(tmp_path / "scratch2.duckdb")
    pd.testing.assert_frame_equal(made, again)
    assert n == int((made["period_date"] >= rh.FROM).sum())


def test_dates_vintages_and_everything_before_2000_are_the_real_ones(
    made: pd.DataFrame, tmp_path: Path
) -> None:
    real = _read(tmp_path / "real.duckdb")
    pd.testing.assert_frame_equal(made.drop(columns="value"), real.drop(columns="value"))
    old = real["period_date"] < rh.FROM
    pd.testing.assert_frame_equal(made[old], real[old])


def test_history_runs_backwards_and_prices_stay_in_step_with_returns(made: pd.DataFrame) -> None:
    h = _history()
    n = len(OLD)
    np.testing.assert_array_equal(_first(made, "x:RATE")[:n], h["x:RATE"][::-1])
    np.testing.assert_array_equal(_first(made, "x:RATE")[n : n + 5], h["x:RATE"][:5])  # turned
    np.testing.assert_array_equal(_first(made, "x:REC")[:n], h["x:REC"][::-1])
    # The price's return on a made-up day is that day's return in the separate return series.
    level = np.r_[h["x:P:close"][-1], _first(made, "x:P:close")]
    np.testing.assert_allclose(np.diff(np.log(level))[: n - 1], _first(made, "x:R")[: n - 1])
    assert level[-1] > level[0]  # keeps growing instead of running down to where it began


def test_the_newest_vintage_is_reversed_and_starts_on_the_first_day_of_2000(
    made: pd.DataFrame,
) -> None:
    np.testing.assert_array_equal(_first(made, "x:M"), [17.0, 16.0, 15.0])


def test_yield_curve_parameters_are_reversed_by_value_even_when_they_look_like_prices(
    made: pd.DataFrame,
) -> None:
    tau = _history()["fed_gsw:c:TAU1"]
    assert rh.is_level(tau, len(NEW))
    np.testing.assert_array_equal(_first(made, "fed_gsw:c:TAU1")[: len(OLD)], tau[::-1])


def test_a_made_up_day_keeps_its_prices_in_order(made: pd.DataFrame) -> None:
    n = len(OLD) - 1
    o, hi, lo, c = (_first(made, f"x:P:{k}")[:n] for k in ("open", "high", "low", "close"))
    tiny = 1e-9 * c
    assert (hi >= np.maximum(o, c) - tiny).all()
    assert (lo <= np.minimum(o, c) + tiny).all()
    assert (hi > lo).all()


def test_later_vintages_differ_a_little_except_for_flags(made: pd.DataFrame) -> None:
    new = made[made["period_date"] >= rh.FROM]
    pairs = new.groupby(["series_id", "period_date"])["value"].agg(["first", "last"])
    rate = pairs.loc["x:RATE"]
    change = (rate["last"] / rate["first"] - 1.0).abs()
    assert 0.0003 < change.mean() < 0.003
    assert (pairs.loc["x:REC"]["first"] == pairs.loc["x:REC"]["last"]).all()
    assert set(new.loc[new["series_id"] == "x:REC", "value"]) == {0.0, 1.0}


def test_a_series_without_history_gets_a_positive_walk_around_one(made: pd.DataFrame) -> None:
    v = _first(made, "x:NEW")
    assert (v > 0).all()
    assert 0.3 < v.mean() < 3.0
    assert len(np.unique(v)) > 50


def test_the_real_store_is_never_the_target_nor_changed(tmp_path: Path) -> None:
    real = _source(tmp_path / "real.duckdb", 1.0)
    before = _read(real)
    with pytest.raises(DataError, match="must not be the real one"):
        rh.build_store(real, tmp_path / "." / "real.duckdb")
    rh.build_store(real, tmp_path / "scratch.duckdb")
    pd.testing.assert_frame_equal(_read(real), before)


def _fetched(scale: float) -> Fetched:
    obs = [{"date": f"{y}-{m:02d}-01", "realtime_start": f"{y}-{m:02d}-20",
            "value": str(float(y - 1990 + m) if y < 2000 else scale)}
           for y in range(1995, 2003) for m in range(1, 13)]  # fmt: skip
    obs.append({"date": "1999-12-01", "realtime_start": "2004-01-01", "value": "50"})
    obs.append({"date": "2001-05-01", "realtime_start": "2004-01-01", "value": str(3 * scale)})
    obs[-3]["value"] = "."  # December 2002
    half = len(obs) // 2
    pages = [json.dumps({"count": len(obs), "observations": o}).encode()
             for o in (obs[:half], obs[half:])]  # fmt: skip
    return Fetched("ABC", ["1995-01-20"], pages)


def test_the_standing_in_markets_get_made_up_values_from_2000_on() -> None:
    a = rh.made_up_source(lambda _: _fetched(777.0))("ABC")
    b = rh.made_up_source(lambda _: _fetched(-3.0))("ABC")
    assert a is not None
    assert b is not None
    assert a.pages == b.pages
    out = [o for p in a.pages for o in json.loads(p)["observations"]]
    real = [o for p in _fetched(777.0).pages for o in json.loads(p)["observations"]]
    assert [(o["date"], o["realtime_start"]) for o in out] == [
        (o["date"], o["realtime_start"]) for o in real
    ]
    assert [o for o in out if o["date"] < rh.FROM] == [o for o in real if o["date"] < rh.FROM]
    assert [o["date"] for o in out if o["value"] == "."] == ["2002-12-01"]
    # A level: January 2000's change is December 1999's, from its newest vintage (50).
    jan = next(o for o in out if o["date"] == "2000-01-01")
    assert float(jan["value"]) == pytest.approx(50.0 * 50.0 / 20.0)
    assert rh.made_up_source(lambda _: None)("ABC") is None


def test_the_rehearsal_opens_nothing_and_goes_on_after_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "data").mkdir()
    _source(tmp_path / "data" / "second_derivative.duckdb", 1.0)
    seen = []

    def fake(component: str, window: object, workers: int, command: str, dry_run: bool,
             scratch: Path) -> str:  # fmt: skip
        seen.append((component, window.name, window.first_test_year, dry_run, scratch))  # type: ignore[attr-defined]
        if component == "volatility":
            raise ValueError("boom")
        return "# fake\n"

    monkeypatch.setattr(cli, "_holdout_component", fake)
    monkeypatch.setattr(
        "second_derivative.backtest.holdout.open_holdout", lambda *a, **k: pytest.fail("opened")
    )
    assert cli.main(["holdout-run", "--rehearse"]) == 1  # one component failed
    out = tmp_path / "data" / "holdout_rehearsal"
    scratch = out / "second_derivative.duckdb"
    assert seen == [(c, rh.WINDOW_NAME, 2000, False, scratch) for c in cli.HOLDOUT_BUILT]
    assert "ValueError: boom" in (out / "volatility.md").read_text()
    assert (out / "heldout_markets.md").read_text() == "# fake\n"
    assert not (tmp_path / "reports").exists()
    monkeypatch.setattr(cli, "_holdout_component", lambda *a: "# fake\n")
    assert cli.main(["holdout-run", "--rehearse", "--component", "portfolio"]) == 0


def test_an_empty_or_short_history_is_reversed_without_error() -> None:
    days = pd.bdate_range("2000-01-03", periods=7).to_numpy(dtype="datetime64[D]")
    for past in ([], [2.0], [2.0, 4.0], [0.0, 0.0], [-1.0, 5.0]):
        v = rh._made_up("s", days, {"s": np.array(past, dtype=float)})
        assert v.shape == (7,)
        assert np.isfinite(v).all()
    assert rh.is_level(np.array([2.0, 4.0]), 7)
    assert not rh.is_level(np.array([2.0, 2.5]), 7)
    assert date.fromisoformat(rh.FROM) == date(2000, 1, 1)
