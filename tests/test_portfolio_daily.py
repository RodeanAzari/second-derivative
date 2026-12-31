"""The model portfolios' live reading (CLAUDE.md §2 rules 1 and 7; spec/decisions.md 2026-12-26):
logged once, only for the newest closed day, never without its accuracy, never from later data."""

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from second_derivative import cli, livelog
from second_derivative.backtest import portfolio_gate as pg
from second_derivative.backtest import sector_ranking
from second_derivative.conventions.calendar import NEW_YORK, trading_days
from second_derivative.errors import DataError
from second_derivative.portfolio import daily
from second_derivative.portfolio import engine as en
from second_derivative.portfolio import margin as mg
from second_derivative.portfolio import returns as pr
from second_derivative.portfolio.config import load_model_portfolios
from second_derivative.store.asof import asof, write_observations
from second_derivative.store.schema import connect
from second_derivative.web import build

FAST = en.EngineSettings(paths=200, min_history_days=250)
SHOWN = ("us_6040", "us_equity", "growth_heavy", "us_equity_150")
DAYS = trading_days(date(2023, 1, 3), date(2026, 12, 24))
CFG = load_model_portfolios()
INGESTED = datetime(2026, 12, 27, tzinfo=UTC)
SATURDAY = datetime(2026, 12, 26, 10, 0, tzinfo=NEW_YORK)  # Friday was Christmas Day


def closes() -> pd.Series:
    """Return closes that wobble, fall 25% over days 300 to 340 and are back at day 420."""
    i = np.arange(len(DAYS))
    trend = np.interp(i, [0, 300, 340, 420, len(DAYS)], [100, 120, 90, 125, 160])
    return pd.Series(trend * (1 + 0.004 * np.sin(i * 1.7)), index=pd.DatetimeIndex(DAYS))


def rows(series: str, values: pd.Series, late_days: int = 0) -> pd.DataFrame:
    at = [pd.Timestamp(d, tz=NEW_YORK) + pd.Timedelta(days=late_days, hours=17)
          for d in values.index]  # fmt: skip
    return pd.DataFrame({
        "series_id": series, "period_date": values.index, "available_at": at,
        "value": values.to_numpy(), "vintage": pd.NaT, "source": "test",
    })  # fmt: skip


def fill(con: duckdb.DuckDBPyConnection, close: pd.Series) -> None:
    def put(frame: pd.DataFrame) -> None:
        write_observations(con, frame, INGESTED)

    months = pd.date_range("2022-10-01", close.index[-1], freq="MS")
    put(rows(pr.SP500, close))
    put(rows(pr.SP500_LOW, close * 0.99))
    put(rows(pr.NASDAQ, close * 3))
    put(rows(pr.DIVIDEND, pd.Series(2.0, index=months)))
    put(rows(pr.BILL, pd.Series(4.0, index=months)))
    curve = {"BETA0": 4 + 0.3 * np.sin(np.arange(len(close)) / 9), "BETA1": 0.0, "BETA2": 0.0,
             "BETA3": 0.0, "TAU1": 1.0, "TAU2": 1.0}  # fmt: skip
    for name, v in curve.items():
        put(rows(f"{pr.GSW}:{name}", pd.Series(v, index=close.index), 10))


def gate(ids: tuple[str, ...] = SHOWN) -> pd.DataFrame:
    """Return gate rows in which 3 of 20 one-year outcomes beat the 1-in-10 figure of 10%."""
    out = []
    for s in ids:
        for h in en.HORIZONS:
            y = np.where(np.arange(20) % 7 == 0, 0.2, 0.05)
            out.append(pd.DataFrame({
                "series": s, "variant": pg.ENGINE, "horizon": h, "realised": y, "q10": 0.01,
                "q50": 0.03, "q90": 0.1, "q95": 0.15, "pinball": 0.01,
                "origin": pd.date_range("1979-12-31", periods=20, freq="YE"),
            }))  # fmt: skip
    return pd.concat(out)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    con = connect(tmp_path / "s.duckdb")
    fill(con, closes())
    yield con
    con.close()


def run(
    con: duckdb.DuckDBPyConnection, where: Path, now: datetime, rows_: pd.DataFrame | None = None
) -> tuple[dict[str, object], bool]:
    csv = where / "gate.csv"
    (gate() if rows_ is None else rows_).to_csv(csv, index=False)
    return daily.update(con, now, where / "log.jsonl", csv, CFG, "abc", FAST)


@pytest.mark.parametrize(
    ("now", "want"),
    [
        (datetime(2026, 12, 21, 17, 59, tzinfo=NEW_YORK), date(2026, 12, 18)),
        (datetime(2026, 12, 21, 18, 0, tzinfo=NEW_YORK), date(2026, 12, 21)),
        (datetime(2026, 12, 21, 22, 59, tzinfo=UTC), date(2026, 12, 18)),
        (datetime(2026, 12, 22, 0, 30, tzinfo=UTC), date(2026, 12, 21)),  # still Monday there
        (SATURDAY, date(2026, 12, 24)),
    ],
)
def test_the_day_is_the_newest_one_whose_cutoff_has_passed(now: datetime, want: date) -> None:
    assert daily.reading_day(now) == want


def test_a_day_is_logged_once_and_never_rewritten(
    store: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    beside, logged = run(store, tmp_path, SATURDAY)
    assert logged
    before = (tmp_path / "log.jsonl").read_bytes()
    entry = livelog.read(tmp_path / "log.jsonl")[0]
    assert (entry["kind"], entry["as_of"], entry["code"]) == ("portfolio", "2026-12-24", "abc")
    assert datetime.fromisoformat(str(entry["logged_at"])) == SATURDAY
    again, logged = run(store, tmp_path, SATURDAY.replace(hour=15))
    assert not logged
    assert again == beside
    assert (tmp_path / "log.jsonl").read_bytes() == before


def test_the_logged_figures_are_the_engines_with_the_loan_at_bill_plus_spread(
    store: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    run(store, tmp_path, SATURDAY)
    payload = livelog.read(tmp_path / "log.jsonl")[0]["payload"]
    assert isinstance(payload, dict)
    assert payload["bill_pct"] == 4.0
    listed = {p["id"]: p for p in payload["portfolios"]}  # type: ignore[index, union-attr, call-overload]
    assert tuple(listed) == SHOWN
    day = date(2026, 12, 24)
    assets = pr.asset_returns(store, day)
    close, low = (asof(store, s, day)["value"] for s in (pr.SP500, pr.SP500_LOW))
    pool = mg.excursions(close, low, day, FAST.ewma_lambda)
    for p in CFG.shown():
        want = en.outlook(assets, p, 5.5 if p.leverage > 1 else 0.0, day, FAST, excursion_pool=pool)
        got = listed[p.id]["horizons"]  # type: ignore[index, call-overload]
        for h, x in want.horizons.items():
            assert got[h]["drawdown_quantiles"] == {  # type: ignore[index, call-overload]
                str(k): v for k, v in x.drawdown_quantiles.items()
            }
    assert listed["us_equity_150"]["margin"] is not None  # type: ignore[index, call-overload]
    assert listed["us_equity"]["margin"] is None  # type: ignore[index, call-overload]


def test_later_data_change_neither_the_reading_nor_the_replays(tmp_path: Path) -> None:
    now = datetime(2026, 11, 10, 19, 0, tzinfo=NEW_YORK)
    out = []
    for name, crash in (("a", 1.0), ("b", 0.5)):
        (tmp_path / name).mkdir()
        con = connect(tmp_path / name / "s.duckdb")
        c = closes()
        fill(con, c.where(c.index <= "2026-11-10", c * crash) if name == "b" else c[:"2026-11-10"])
        beside, logged = run(con, tmp_path / name, now)
        con.close()
        assert logged
        out.append((beside, livelog.read(tmp_path / name / "log.jsonl")[0]["payload"]))
    assert out[0] == out[1]


def test_a_day_whose_close_is_missing_is_not_logged(tmp_path: Path) -> None:
    con = connect(tmp_path / "s.duckdb")
    fill(con, closes().iloc[:-1])
    _, logged = run(con, tmp_path, SATURDAY)
    con.close()
    assert not logged
    assert not (tmp_path / "log.jsonl").exists()


def test_the_accuracy_and_the_replays_stand_beside_every_portfolio(
    store: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    beside, _ = run(store, tmp_path, SATURDAY)
    items = {b["id"]: b for b in beside["portfolios"]}  # type: ignore[attr-defined]
    assert tuple(items) == SHOWN
    c = closes()
    fall = 1 - c.iloc[300:421].min() / c.iloc[280:321].max()
    for b in items.values():
        assert b["exceeded"] == {h: [3, 20] for h in en.HORIZONS}
        assert "1y 15% of 20" in b["note"]
        assert len(b["replays"]) == 1
        assert b["replays"][0]["index"] == pytest.approx(fall)
    # The index's fall less the dividends of its few weeks (2 on about 105 a year).
    own = items["us_equity"]["replays"][0]["worst"]
    assert 0 < fall - own < 0.005
    assert items["us_equity_150"]["replays"][0]["sold_out"] == {"0.25": None, "0.4": None}
    assert (beside["tests"], beside["rejected"]) == (32, 0)


def test_no_forecast_without_its_accuracy(store: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    with pytest.raises(DataError, match="missing"):
        daily.update(store, SATURDAY, log, tmp_path / "none.csv", CFG, "abc", FAST)
    with pytest.raises(DataError, match="us_equity_150"):
        run(store, tmp_path, SATURDAY, gate(SHOWN[:3]))
    short = gate()
    with pytest.raises(DataError, match="us_equity:"):
        run(store, tmp_path, SATURDAY,
            short[(short["series"] != "us_equity") | (short["horizon"] != "1y")])  # fmt: skip
    assert not log.exists()


@pytest.mark.parametrize("as_of", [None, date(2020, 1, 3)])
def test_the_command_logs_nothing_for_a_past_date(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, as_of: date | None
) -> None:
    calls = []

    @contextmanager
    def copy(db: Path, where: Path) -> Iterator[Path]:
        yield tmp_path / "copy.duckdb"

    def update(con: object, now: datetime, log: Path, *rest: object) -> tuple[object, bool]:
        calls.append((now.tzinfo, log.name))
        assert not (tmp_path / build.EVIDENCE).exists()  # a fault there must not stop the log
        return {"as_of": "2026-12-24"}, True

    monkeypatch.setattr(build, "folder", lambda *_: tmp_path)
    monkeypatch.setattr(build, "store_copy", copy)
    monkeypatch.setattr(build, "build_all", lambda *_: {"week": "x", "weeks_computed": 0})
    monkeypatch.setattr(daily, "update", update)
    asked = []

    def levels(con: object, day: date) -> tuple[str, str]:
        # A fault in the sectors must stop nothing else.
        assert calls
        assert (tmp_path / build.PORTFOLIOS).exists()
        assert (tmp_path / build.EVIDENCE).exists()
        asked.append(day)
        return "levels", "market"

    monkeypatch.setattr(sector_ranking, "levels_on", levels)
    monkeypatch.setattr(build, "sector_record", lambda *a: {"made from": [str(x) for x in a]})
    assert cli._ui_data(argparse.Namespace(as_of=as_of, workers=1)) == 0
    assert calls == ([(NEW_YORK, livelog.FILE_NAME)] if as_of is None else [])
    assert (tmp_path / build.PORTFOLIOS).exists() == (as_of is None)
    assert (tmp_path / build.SECTORS).exists() == (as_of is None)
    if as_of is None:
        made = json.loads((tmp_path / build.SECTORS).read_text(encoding="utf-8"))
        assert made == {"made from": ["levels", "market", str(asked[0])]}
    assert (tmp_path / build.EVIDENCE).exists()
