"""Margin on the owner's margin accounts (phase 3c-ii step 6).

What must hold (docs/buildplan.md §13 step 6, spec/09c "Leverage and liquidation"): a reading
pairs only with the Flex report of the close it reflects, never one taken while the market
was open; the scale is fitted on the first pair and every later close tests it (gate part 1:
within 10%, at least 5 checks); a long-only account's falls to the warning and to liquidation
match the 3c-i closed form (`margin.fall_to`), and a short's rise matches a hand solution;
market shocks reach Canadian holdings through the TSX's beta to the S&P 500; the chance of
liquidation counts intraday lows and the loan's interest; the stress replay uses a holding's own
history when it has one and labels factor proxies; and the command logs no account or ticker.
Accounts and tickers are made up.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from second_derivative import cli
from second_derivative.ingest import files
from second_derivative.ingest.raw import Download
from second_derivative.portfolio import margin as mg
from second_derivative.portfolio import returns as pr
from second_derivative.portfolio.config import load_model_portfolios
from second_derivative.positions import history, vault
from second_derivative.positions import margin_risk as mr
from second_derivative.positions import outlook as po
from second_derivative.positions.model import (
    Account,
    AccountMargin,
    Cash,
    MarginReading,
    Position,
    Snapshot,
)
from second_derivative.store.asof import lag_floor_days, write_observations
from second_derivative.store.schema import connect

SECRET = vault.new_key()


def test_finra_minimums() -> None:
    assert (mr.rate(100.0), mr.rate(-100.0)) == (0.25, 0.30)


@pytest.mark.parametrize(
    ("read_at", "expected"),
    [
        (datetime(2026, 12, 16, 17, 0), date(2026, 12, 16)),  # Wednesday evening
        (datetime(2026, 12, 16, 16, 0), date(2026, 12, 16)),  # at the close
        (datetime(2026, 12, 16, 12, 0), None),  # market open
        (datetime(2026, 12, 16, 9, 30), None),
        (datetime(2026, 12, 16, 8, 0), date(2026, 12, 15)),  # before the open: yesterday
        (datetime(2026, 12, 19, 10, 0), date(2026, 12, 18)),  # Saturday: Friday's close
        (datetime(2026, 12, 21, 8, 0), date(2026, 12, 18)),  # Monday early: Friday's close
        (datetime(2026, 12, 25, 12, 0), date(2026, 12, 24)),  # Christmas: market shut
    ],
)
def test_a_reading_pairs_with_the_close_it_reflects(read_at: datetime,
                                                     expected: date | None) -> None:  # fmt: skip
    assert mr.pair_date(read_at) == expected


def snap(day: date, long_value: float, short_value: float = 0.0, nlv: float = 1000.0,
         ) -> Snapshot:  # fmt: skip
    positions = [Position("m1", "LONGQ", "STK", None, "NASDAQ", "USD", 1, 1, 1, long_value, 1.0)]
    if short_value:
        positions.append(Position("m1", "SHRTQ", "STK", None, "NYSE", "USD", -1, 1, 1,
                                  short_value, 1.0))  # fmt: skip
    positions.append(Position("m1", "OPTQ", "OPT", None, "CBOE", "USD", 1, 100, 1, 50.0, 1.0))
    positions.append(Position("r1", "LONGQ", "STK", None, "NASDAQ", "USD", 1, 1, 1, 70.0, 1.0))
    accounts = (Account("m1", "USD", "Margin", nlv), Account("r1", "USD", "TFSA", 70.0))
    return Snapshot(day, datetime(2026, 12, 17), accounts, tuple(positions), ())


def reading(at: datetime, req: float) -> MarginReading:
    return MarginReading(at, (AccountMargin("m1", "USD", 1000.0, req, 1000.0 - req),
                              AccountMargin("r1", "USD", 70.0, 0.0, 70.0)))  # fmt: skip


def test_scale_is_fitted_on_the_first_pair_and_later_closes_test_it() -> None:
    d1, d2, d3 = date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)
    snaps = [snap(d1, 1000.0), snap(d2, 1200.0), snap(d3, 1200.0, short_value=-100.0)]
    reads = [reading(datetime(2026, 12, 14, 18, 0), 300.0),
             reading(datetime(2026, 12, 15, 11, 0), 999.0),  # market open: not paired
             reading(datetime(2026, 12, 16, 19, 0), 380.0),
             reading(datetime(2026, 12, 17, 7, 0), 381.0)]  # the same close again  # fmt: skip
    found = mr.pairs(snaps, reads)
    assert [(p.report_date, p.account_key) for p in found] == [(d1, "m1"), (d3, "m1"),
                                                                (d3, "m1")]  # fmt: skip
    assert found[0].model_requirement == pytest.approx(250.0)  # the option is not modelled
    assert found[1].model_requirement == pytest.approx(0.25 * 1200 + 0.30 * 100)
    (c,) = mr.calibrate(found).values()
    assert c.scale == pytest.approx(300.0 / 250.0)
    assert c.calibrated_on == d1
    ((day, error),) = c.checks  # the repeated close counts once
    assert day == d3
    assert error == pytest.approx((1.2 * 330.0 - 380.0) / 380.0)
    assert c.gate == "pending"


def test_gate_part_1_needs_five_checks_all_within_10pct() -> None:
    ok = mr.Calibration("m1", 1.0, date(2026, 12, 1), tuple(
        (date(2026, 12, 2 + i), 0.099) for i in range(5)))  # fmt: skip
    assert ok.gate == "met"
    assert mr.Calibration("m1", 1.0, date(2026, 12, 1), ok.checks[:4]).gate == "pending"
    bad = mr.Calibration("m1", 1.0, date(2026, 12, 1), ((date(2026, 12, 2), -0.101),))
    assert bad.gate == "not met"


def exposure(key: str, market: str = "sp500") -> po.Exposure:
    return po.Exposure(key, "USD", market, None, 1.0, None, 0.0)


def long_account(long_value: float, equity: float, scale: float = 1.0) -> mr.Account:
    return mr.Account("m1", "USD", equity, (mr.Line("LQ", long_value, exposure("LQ"), 1.0),),
                      scale)  # fmt: skip


@pytest.mark.parametrize("leverage", [1.2, 1.5, 2.0, 3.0])
def test_long_only_falls_match_the_3c_i_closed_form(leverage: float) -> None:
    acct = long_account(100.0 * leverage, 100.0)
    market, alone = mr.shocks(acct, 1.0, 1.0)  # beta 1: the two shocks are the same
    assert (market.label, alone.label) == ("S&P 500 falls", "LQ falls")
    want = {
        "warning": mg.fall_to(leverage, 0.25, mg.WARNING_SHARE),
        "liquidation": mg.fall_to(leverage, 0.25),
        "warning_stress": mg.fall_to(leverage, 0.40, mg.WARNING_SHARE),
        "liquidation_stress": mg.fall_to(leverage, 0.40),
    }
    for name, value in want.items():
        for sh in (market, alone):
            got = getattr(sh, name)
            assert got is not None
            assert value - 1e-9 <= got <= value + mr.STEP  # the first grid point past it


def test_an_unlevered_long_account_is_never_called() -> None:
    assert all(sh.liquidation is None for sh in mr.shocks(long_account(100.0, 100.0), 1.0, 1.0))
    assert mr.move_to(long_account(100.0, 10.0), lambda x: np.full((len(x), 1), 100.0),
                      0.0) == 0.0  # already below: 0  # fmt: skip


def test_a_shorts_rise_to_liquidation_matches_a_hand_solution() -> None:
    # Cash 250, short 150: equity 100. A rise x: equity 100 - 150x, requirement 45 (1 + x).
    acct = mr.Account("m1", "USD", 100.0, (mr.Line("SQ", -150.0, exposure("SQ"), 1.0),), 1.0)
    moved = mr.holding_move(acct, 0)
    got = mr.move_to(acct, moved, 0.0, top=mr.MAX_SHORT_RISE)
    assert got is not None
    assert 55.0 / 195.0 - 1e-9 <= got <= 55.0 / 195.0 + mr.STEP
    labels = [s.label for s in mr.shocks(acct, 1.0, 1.0)]
    assert labels == ["S&P 500 falls", "SQ rises"]


def test_market_shocks_reach_canadian_holdings_through_the_tsx() -> None:
    lines = (mr.Line("USQ", 100.0, exposure("USQ"), 1.5),
             mr.Line("CAQ", 100.0, exposure("CAQ", history.TSX), 1.0))  # fmt: skip
    acct = mr.Account("m1", "CAD", 150.0, lines, 1.0)
    sp = mr.market_move(acct, "sp500", 0.8)(np.array([0.10]))
    assert sp[0] == pytest.approx([100 * (1 - 0.15), 100 * (1 - 0.08)])
    tsx = mr.market_move(acct, history.TSX, 0.6)(np.array([0.10]))
    assert tsx[0] == pytest.approx([100 * (1 - 0.09), 100 * (1 - 0.10)])
    assert [s.label for s in mr.shocks(acct, 0.8, 0.6)][:2] == ["S&P 500 falls", "TSX falls"]


def test_large_lines() -> None:
    lines = tuple(mr.Line(k, v, None) for k, v in (("A", 60.0), ("B", -30.0), ("C", 5.0),
                                                   ("D", 5.0)))  # fmt: skip
    assert mr.large_lines(mr.Account("m1", "USD", 50.0, lines, 1.0)) == [0, 1]


def simulation(daily_fall: float, vol: float = 0.0) -> po.Simulation:
    paths = np.zeros((2, 252, 1))
    paths[1, :, 0] = -daily_fall
    e = exposure("LQ")
    return po.Simulation(paths, np.full((2, 252, 1), vol), {"sp500": 0}, (e,),
                         tuple(np.random.SeedSequence(1).spawn(1)))  # fmt: skip


def test_chance_of_liquidation_by_hand() -> None:
    # Long 200 on equity 100: liquidation when 0.75 x 200 x 0.99^t <= 100, day 41.
    acct = long_account(200.0, 100.0)
    beta = np.array([1.0])
    ch = mr.chances(acct, simulation(0.01), 0.0, 0.0, np.zeros((2, 252)), beta)
    assert ch.liquidation == {"1m": 0.0, "3m": 0.5, "6m": 0.5, "1y": 0.5}
    # The intraday low: a 1% volatility times 100 excursions wipes the account on day 1.
    ch = mr.chances(acct, simulation(0.01, 0.01), 0.0, 0.0, np.full((2, 252), 100.0), beta)
    assert ch.liquidation["1m"] == 1.0
    # Interest: a loan of 100 at 100% a year reaches 150 (0.75 x 200) on day 148.
    ch = mr.chances(acct, simulation(0.01), -100.0, 100.0, np.zeros((2, 252)), beta)
    assert (ch.liquidation["6m"], ch.liquidation["1y"]) == (0.5, 1.0)
    # Warning when equity <= 1.1 x 0.25 x value (value <= 137.9); liquidation at 133.3: a
    # 1.82% daily fall crosses the first within a month (0.9818^21 = 0.680), not the second.
    ch = mr.chances(acct, simulation(0.0182), 0.0, 0.0, np.zeros((2, 252)), beta)
    assert (ch.warning["1m"], ch.liquidation["1m"]) == (0.5, 0.0)
    assert ch.liquidation_stress["1m"] >= ch.liquidation["1m"]


def crash() -> tuple[pd.Series, pd.Series]:
    """Daily S&P 500 returns with one 20% day, and its closes."""
    days = pd.bdate_range("2015-01-05", periods=200)
    r = pd.Series([0.01, -0.005] * 60 + [0.01, -0.20] + [0.01, -0.005] * 39, index=days)
    close = pd.concat([pd.Series([100.0], index=[days[0] - pd.offsets.BDay(1)]),
                       100.0 * (1.0 + r).cumprod()])  # fmt: skip
    return r, close


def test_replay_uses_own_history_or_a_labelled_proxy() -> None:
    r, close = crash()
    lines = (mr.Line("OLDQ", 100.0, exposure("OLDQ"), 1.0),
             mr.Line("NEWQ", 100.0, exposure("NEWQ"), 1.5))  # fmt: skip
    acct = mr.Account("m1", "USD", 100.0, lines, 1.0)
    own = {"OLDQ": 0.5 * r, "NEWQ": (1.5 * r).iloc[150:]}  # NEWQ starts after the crash
    (x,) = mr.replay(acct, own, {"sp500": r}, close, 1.0)
    assert x.market_depth == pytest.approx(0.20)
    assert x.proxies == 1
    assert x.equity_change == pytest.approx((100 * -0.10 + 100 * 1.5 * -0.20) / 100.0)
    # Equity 60, lines 90 and 70: requirement 0.25 x 160 = 40, excess 50% of it.
    assert x.excess_share == pytest.approx((60.0 - 40.0) / 40.0)
    assert x.excess_share_stress == pytest.approx((60.0 - 64.0) / 64.0)


def yahoo_csv(daily: pd.Series) -> bytes:
    close = (1.0 + daily).cumprod() * 50.0
    rows = [f"{d:%Y-%m-%d},{c},{c},{c},{c},{c},1000,0.0,0.0\n" for d, c in close.items()]
    return ("Date,Open,High,Low,Close,Adj Close,Volume,Dividends,Stock Splits\n"
            + "".join(rows)).encode()  # fmt: skip


def test_cli_margin_outlook_prints_the_check_and_logs_no_account_or_ticker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lag_floor_days("fred:DGS10")  # caches config/ (a relative path) before the chdir
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("POSITIONS_KEY", SECRET)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert cli.main(["positions", "margin-outlook", "--as-of", "2026-12-15"]) == 0
    assert "No margin read yet pairs" in capsys.readouterr().out
    d1, d2 = date(2026, 12, 14), date(2026, 12, 15)
    for d in (d1, d2):
        s = snap(d, 1500.0, nlv=1000.0)
        vault.save(Snapshot(s.report_date, s.generated_at, s.accounts, s.positions,
                            (Cash("m1", "USD", -500.0),)), data, SECRET)  # fmt: skip
    vault.save_margin(reading(datetime(2026, 12, 14, 18, 0), 450.0), data, SECRET)
    vault.save_margin(reading(datetime(2026, 12, 15, 18, 0), 460.0), data, SECRET)
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2022-01-03", periods=900)
    m = pd.Series(rng.normal(0.0003, 0.01, 900), index=days)
    prices = {"LONGQ": yahoo_csv(1.2 * m + rng.normal(0, 0.01, 900))}
    monkeypatch.setattr(files, "fetch_yahoo", lambda t, actions=False: Download(
        "yahoo", f"{t}.csv", f"https://example.test/{t}", prices.get(t, yahoo_csv(m))))  # fmt: skip
    monkeypatch.setattr(history, "lookup_sector", lambda y: "XLK")
    assert cli.main(["positions", "factors", "--update"]) == 0
    con = history.connect(data, SECRET)
    write_observations(con, pd.DataFrame({
        "series_id": history.USDCAD, "period_date": days, "available_at": pd.Timestamp(
            "2022-01-01", tz="UTC"), "value": 1.35 * np.cumprod(1 + rng.normal(0, 0.004, 900)),
        "vintage": pd.NaT, "source": "fred"}), datetime(2026, 12, 16, tzinfo=UTC))  # fmt: skip
    con.close()
    market = connect(data / "second_derivative.duckdb")
    close = (1.0 + m).cumprod() * 100.0
    write_observations(market, pd.DataFrame({
        "series_id": pr.SP500, "period_date": days, "available_at": pd.Timestamp(
            "2022-01-01", tz="UTC"), "value": close.to_numpy(),
        "vintage": pd.NaT, "source": "yahoo"}), datetime(2026, 12, 16, tzinfo=UTC))  # fmt: skip
    market.close()
    real_cfg = load_model_portfolios(Path(__file__).parents[1] / "config/model_portfolios.yaml")
    monkeypatch.setattr(pr, "asset_returns", lambda con, d: pd.DataFrame({"sp500": m}))
    monkeypatch.setattr(pr, "bill_rate_pct", lambda con, d: 4.0)
    monkeypatch.setattr(mg, "excursions", lambda *a: np.full(300, 0.5))
    monkeypatch.setattr("second_derivative.portfolio.config.load_model_portfolios",
                        lambda: real_cfg)  # fmt: skip
    capsys.readouterr()
    assert cli.main(["positions", "margin-outlook", "--as-of", "2026-12-15"]) == 0
    out = capsys.readouterr().out
    assert "Account m1 (USD): calibrated on 2026-12-14" in out
    assert "IBKR's requirement = 1.20 x the FINRA minimums" in out  # 450 / (0.25 x 1500)
    assert "2026-12-15 -2.2%" in out  # (1.2 x 375 - 460) / 460
    assert "gate part 1: pending (1 of 5)" in out
    assert "Account r1: no margin requirement paired yet" in out
    assert "S&P 500 falls:" in out
    assert "LONGQ falls:" in out
    assert "chance by horizon, normal (intraday lows)" in out
    assert "loan rate 5.50% a year" in out
    logs = [ln for ln in out.splitlines() if ln.startswith("{")]
    rec = json.loads(next(ln for ln in logs if "margin outlook" in ln))
    assert (rec["accounts"], rec["readings"]) == (1, 2)
    for ln in logs:
        for private in ("LONGQ", "OPTQ", "m1", "r1", "1.20"):
            assert private not in ln
