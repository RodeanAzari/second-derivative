"""Personal drawdown outlook (phase 3c-ii step 5).

What must hold (docs/buildplan.md §13 step 5, spec/09c): a holding with beta 1 to the S&P 500
and no residual reproduces the engine's index outlook; currency conversion matches a hand
calculation; the risk shares (Euler contributions to the worst-5% average drawdown) sum to
1 and go to the holding that falls; a stock held in two accounts moves the same way in both;
the idiosyncratic draws have the holding's residual volatility; positions not modelled are
reported, never silently dropped; and the command logs no ticker. Tickers are made up.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from second_derivative import cli
from second_derivative.errors import DataError
from second_derivative.ingest import files
from second_derivative.ingest.raw import Download
from second_derivative.portfolio import engine
from second_derivative.portfolio import returns as pr
from second_derivative.positions import history, vault
from second_derivative.positions import outlook as po
from second_derivative.positions.model import Account, Cash, Position, Snapshot
from second_derivative.store.asof import lag_floor_days, write_observations
from second_derivative.store.schema import connect

SECRET = vault.new_key()
SMALL = engine.EngineSettings(paths=2000, min_history_days=100)
AS_OF = date(2030, 1, 1)


def frame(n: int = 300, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n)
    sp = rng.normal(0.0003, 0.012, n)
    return pd.DataFrame({"sp500": sp, "XLK": sp + rng.normal(0, 0.006, n),
                         po.FX: rng.normal(0, 0.004, n) - 0.2 * sp}, index=days)  # fmt: skip


def exposure(
    key: str,
    beta: float = 1.0,
    idio: float = 0.0,
    currency: str = "USD",
    sector: str | None = None,
    beta_sector: float | None = None,
) -> po.Exposure:
    return po.Exposure(key, currency, "sp500", sector, beta, beta_sector, idio)


def test_a_beta_1_holding_without_residual_reproduces_the_index_outlook() -> None:
    f = frame()[["sp500"]]
    (got,) = po.outlook([po.Book("a", "USD", {"IDXQ": 1000.0})], [exposure("IDXQ")], f, {},
                        AS_OF, SMALL, seed=7)  # fmt: skip
    seeds = np.random.SeedSequence(7).spawn(2)
    paths = engine.simulate(f.to_numpy(), 252, SMALL, np.random.default_rng(seeds[0]))[0]
    want = engine.summarise(paths[:, :, 0], engine.HORIZONS)
    for name in engine.HORIZONS:
        assert got.horizons[name].drawdown_quantiles == pytest.approx(
            want[name].drawdown_quantiles, abs=1e-12)  # fmt: skip
        assert got.horizons[name].worst_5pct_average_drawdown == pytest.approx(
            want[name].worst_5pct_average_drawdown, abs=1e-12)  # fmt: skip
    assert got.risk_share["1y"] == pytest.approx({"IDXQ": 1.0})


def test_currency_conversion_matches_a_hand_calculation() -> None:
    r, fx = np.array([[0.10]]), np.array([[0.05]])
    assert po._convert(r, "USD", "CAD", fx) == pytest.approx(1.10 * 1.05 - 1.0)  # 15.5%
    assert po._convert(r, "CAD", "USD", fx) == pytest.approx(1.10 / 1.05 - 1.0)
    assert po._convert(r, "CAD", "CAD", None) == pytest.approx(0.10)
    with pytest.raises(DataError, match="USD/CAD"):
        po._convert(r, "USD", "CAD", None)
    paths = np.array([[[0.02, 0.01], [-0.01, -0.02]]])  # one path, two days: sp500, fx
    cols = {"sp500": 0, po.FX: 1}
    usd = po.unit_path(exposure("Q"), paths, cols, "CAD", np.random.default_rng(0))
    assert usd[0] == pytest.approx([1.02 * 1.01, 1.02 * 1.01 * 0.99 * 0.98])
    cash = po.cash_path("USD", "CAD", paths, cols)
    assert cash[0] == pytest.approx([1.01, 1.01 * 0.98])


def test_risk_shares_sum_to_one_and_go_to_the_holding_that_falls() -> None:
    f = frame()
    book = po.Book("a", "CAD", {"HIQ": 500.0, "ZEROQ": 500.0}, {"USD": 100.0, "CAD": 50.0})
    exps = [exposure("HIQ", 2.0, 0.2), exposure("ZEROQ", 0.0, 0.0, currency="CAD")]
    (got,) = po.outlook([book], exps, f, {("USD", "CAD"): 1.4}, AS_OF, SMALL)
    for name in engine.HORIZONS:
        assert sum(got.risk_share[name].values()) == pytest.approx(1.0)
    assert got.risk_share["1y"]["ZEROQ"] == pytest.approx(0.0)  # never moves
    assert got.risk_share["1y"]["HIQ"] > 0.9
    assert got.start_value == pytest.approx(500 + 500 + 100 * 1.4 + 50)
    equal = po.outlook(
        [po.Book("b", "USD", {"AQ": 300.0, "BQ": 300.0})],
        [exposure("AQ"), exposure("BQ")],
        f[["sp500"]],
        {},
        AS_OF,
        SMALL,
    )[0]
    assert equal.risk_share["1y"] == pytest.approx({"AQ": 0.5, "BQ": 0.5})


def test_a_stock_held_in_two_accounts_moves_the_same_way_in_both() -> None:
    f = frame()
    exps = [exposure("SAMEQ", 1.3, 0.4)]
    a, b = po.outlook(
        [po.Book("a", "USD", {"SAMEQ": 100.0}), po.Book("b", "USD", {"SAMEQ": 9000.0})],
        exps,
        f,
        {},
        AS_OF,
        SMALL,
    )
    for name in engine.HORIZONS:
        assert a.horizons[name].drawdown_quantiles == pytest.approx(
            b.horizons[name].drawdown_quantiles, abs=1e-12)  # fmt: skip


def test_idiosyncratic_draws_have_the_holdings_residual_volatility() -> None:
    paths = np.zeros((4000, 252, 1))
    u = po.unit_path(exposure("Q", 0.0, 0.32), paths, {"sp500": 0}, "USD",
                     np.random.default_rng(3))  # fmt: skip
    daily = np.diff(np.log(np.concatenate([np.ones((4000, 1)), u], axis=1)), axis=1)
    assert np.exp(daily).std() == pytest.approx(0.32 / np.sqrt(252), rel=0.03)


def test_sector_leg_uses_the_sectors_return_over_the_market() -> None:
    paths = np.array([[[0.01, 0.03]]])  # sp500 +1%, XLK +3%
    e = exposure("Q", 1.0, 0.0, sector="XLK", beta_sector=1.5)
    u = po.unit_path(e, paths, {"sp500": 0, "XLK": 1}, "USD", np.random.default_rng(0))
    assert u[0, 0] == pytest.approx(1.0 + 0.01 + 1.5 * 0.02)


def test_peak_and_trough_by_hand() -> None:
    value = np.array([[1.1, 0.9, 1.2, 0.6]])
    dd, peak, trough = po.peak_trough(value, 1.0, 4)
    assert (dd[0], peak[0], trough[0]) == (pytest.approx(0.5), 3, 4)
    dd, peak, trough = po.peak_trough(value, 1.0, 2)
    assert (dd[0], peak[0], trough[0]) == (pytest.approx(1 - 0.9 / 1.1), 1, 2)
    dd, peak, trough = po.peak_trough(np.array([[1.2, 0.6, 1.5]]), 1.0, 3)
    assert (dd[0], peak[0], trough[0]) == (pytest.approx(0.5), 1, 2)  # the later high is not it
    dd, peak, trough = po.peak_trough(np.array([[0.8, 0.9]]), 1.0, 2)
    assert (dd[0], peak[0], trough[0]) == (pytest.approx(0.2), 0, 1)  # the start is a high


def test_concentration() -> None:
    assert po.concentration({"a": 50.0, "b": 30.0, "c": -20.0}) == pytest.approx((1.0, 0.38))
    assert po.concentration({str(i): 1.0 for i in range(6)}) == pytest.approx((5 / 6, 1 / 6))


def test_on_days_recuts_returns_onto_trading_days() -> None:
    own = pd.Series([0.10] * 4, index=pd.DatetimeIndex(
        ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]))  # fmt: skip
    days = pd.DatetimeIndex(["2026-01-02", "2026-01-05", "2026-01-07", "2026-01-08",
                             "2026-01-09", "2026-01-30"])  # fmt: skip
    got = po.on_days(own, days).tolist()
    assert np.isnan(got[0])  # before the series starts
    assert np.isnan(got[1])  # no level on the trading day before
    assert got[2:5] == pytest.approx([1.1**2 - 1.0, 0.10, 0.0])  # 01-06 compounded; 01-09 shut
    assert np.isnan(got[5])  # the latest level is 22 days old


def snapshot() -> Snapshot:
    pos = [
        Position("cad1", "USAQ", "STK", None, "NASDAQ", "USD", 10, 1, 10, 100.0, 1.4),
        Position("cad1", "OPTQ", "OPT", None, "CBOE", "USD", 1, 100, 2, 200.0, 1.4),
        Position("usd1", "USAQ", "STK", None, "NASDAQ", "USD", 5, 1, 10, 50.0, 1.0),
        Position("usd1", "NEWQ", "STK", None, "NYSE", "USD", 5, 1, 4, 20.0, 1.0),
    ]
    cash = [Cash("cad1", "CAD", 30.0), Cash("cad1", "USD", -10.0), Cash("usd1", "EUR", 5.0)]
    accounts = (Account("cad1", "CAD", "TFSA", None), Account("usd1", "USD", "Margin", None))
    return Snapshot(date(2026, 12, 15), datetime(2026, 12, 16), accounts, tuple(pos), tuple(cash))


def test_books_model_measured_stocks_and_report_the_rest() -> None:
    cad, usd, both = po.books_from(snapshot(), {("USAQ", "NASDAQ"): "USAQ"}, usdcad=1.4)
    assert cad.values == pytest.approx({"USAQ": 140.0})
    assert cad.left_out == pytest.approx(280.0)  # the option
    assert cad.cash == {"CAD": 30.0, "USD": -10.0}
    assert usd.values == pytest.approx({"USAQ": 50.0})
    assert usd.left_out == pytest.approx(20.0)  # not measured
    assert usd.other_cash == ("EUR",)
    assert (both.name, both.base) == ("combined", "CAD")
    assert both.values == pytest.approx({"USAQ": 140.0 + 50.0 * 1.4})
    assert both.left_out == pytest.approx(280.0 + 20.0 * 1.4)
    assert both.cash == {"CAD": 30.0, "USD": -10.0}
    one = Snapshot(date(2026, 12, 15), datetime(2026, 12, 16), snapshot().accounts[:1],
                   snapshot().positions[:2], ())  # fmt: skip
    assert [b.name for b in po.books_from(one, {}, 1.4)] == ["cad1"]  # no "combined" for one


def test_bad_starts_fail_loudly() -> None:
    f = frame()[["sp500"]]
    with pytest.raises(DataError, match="not positive"):
        po.outlook([po.Book("a", "USD", {"Q": 100.0}, {"USD": -150.0})], [exposure("Q")], f,
                   {}, AS_OF, SMALL)  # fmt: skip
    with pytest.raises(DataError, match="after the as-of date"):
        po.outlook([po.Book("a", "USD", {"Q": 100.0})], [exposure("Q")], f, {},
                   date(2020, 2, 1), SMALL)  # fmt: skip
    bad = Snapshot(date(2026, 12, 15), datetime(2026, 12, 16),
                   (Account("x", "EUR", None, None),), (), ())  # fmt: skip
    with pytest.raises(DataError, match="EUR"):
        po.books_from(bad, {}, 1.4)


def test_needed_factors() -> None:
    exps = [exposure("A", sector="XLK", beta_sector=1.0),
            po.Exposure("B", "CAD", history.TSX, None, 1.0, None, 0.1)]  # fmt: skip
    assert po.needed_factors(exps, [po.Book("a", "USD", {"A": 1.0})]) == ["sp500", history.TSX,
                                                                          "XLK"]  # fmt: skip
    assert po.FX in po.needed_factors(exps, [po.Book("a", "CAD", {"A": 1.0})])
    assert po.FX not in po.needed_factors([exposure("A")], [po.Book("a", "USD", {"A": 1.0})])
    assert po.FX in po.needed_factors(
        [exposure("A")], [po.Book("a", "USD", {"A": 1.0}, {"CAD": 5.0})]
    )  # foreign cash alone


def yahoo_csv(daily: pd.Series) -> bytes:
    close = (1.0 + daily).cumprod() * 50.0
    rows = [f"{d:%Y-%m-%d},{c},{c},{c},{c},{c},1000,0.0,0.0\n" for d, c in close.items()]
    return ("Date,Open,High,Low,Close,Adj Close,Volume,Dividends,Stock Splits\n"
            + "".join(rows)).encode()  # fmt: skip


def test_cli_outlook_prints_each_account_and_logs_no_ticker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lag_floor_days("fred:DGS10")  # caches config/ (a relative path) before the chdir
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("POSITIONS_KEY", SECRET)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    vault.save(snapshot(), data, SECRET)
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2022-01-03", periods=900)
    m = pd.Series(rng.normal(0.0003, 0.01, 900), index=days)
    prices = {
        "USAQ": yahoo_csv(1.2 * m + rng.normal(0, 0.01, 900)),
        "NEWQ": yahoo_csv(m.iloc[-50:]),
    }  # 10 weeks: not measured
    monkeypatch.setattr(files, "fetch_yahoo", lambda t, actions=False: Download(
        "yahoo", f"{t}.csv", f"https://example.test/{t}", prices.get(t, yahoo_csv(m))))  # fmt: skip
    monkeypatch.setattr(history, "lookup_sector", lambda y: "XLK")
    assert cli.main(["positions", "factors", "--update"]) == 0
    con = history.connect(data, SECRET)
    write_observations(con, pd.DataFrame({
        "series_id": history.USDCAD, "period_date": days, "available_at": pd.Timestamp(
            "2022-01-01", tz="UTC"), "value": 1.35 * np.cumprod(1.0 + rng.normal(0, 0.004, 900)),
        "vintage": pd.NaT, "source": "fred"}), datetime(2026, 12, 16, tzinfo=UTC))  # fmt: skip
    con.close()
    market = connect(data / "second_derivative.duckdb")
    close = (1.0 + m).cumprod() * 100.0
    write_observations(market, pd.DataFrame({
        "series_id": pr.SP500, "period_date": days, "available_at": pd.Timestamp(
            "2022-01-01", tz="UTC"), "value": close.to_numpy(),
        "vintage": pd.NaT, "source": "yahoo"}), datetime(2026, 12, 16, tzinfo=UTC))  # fmt: skip
    market.close()
    monkeypatch.setattr(pr, "asset_returns", lambda con, d: pd.DataFrame({"sp500": m}))
    capsys.readouterr()
    assert cli.main(["positions", "outlook", "--as-of", "2026-12-15"]) == 0
    out = capsys.readouterr().out
    assert "Account cad1 (CAD)" in out
    assert "Account usd1 (USD)" in out
    assert "All accounts combined (CAD)" in out
    assert "cash in EUR not modelled" in out
    assert "left out, not measured: NEWQ" in out
    assert "warning: the factor history ends 2025-06-13" in out  # the fixture stops in 2025
    assert out.count("    1y:") == 3
    assert "USAQ 100%" in out
    assert "not a reliable forecast" in out
    logs = [ln for ln in out.splitlines() if ln.startswith("{")]
    rec = json.loads(next(ln for ln in logs if "positions outlook" in ln))
    assert (rec["books"], rec["holdings"], rec["not_measured"]) == (3, 1, 1)
    for ln in logs:
        for private in ("USAQ", "NEWQ", "OPTQ", "cad1", "usd1"):
            assert private not in ln
