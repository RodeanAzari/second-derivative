"""Model portfolio return histories (phase 3c-i step 1, spec/19 §19.3, spec/09c).

Fixtures are hand-computed from the definitions: a par bond priced on an unchanged flat curve
grows at exactly the curve's continuous rate; a 60/40 portfolio is reset to 60/40 only at month
ends; a 1.5x portfolio owes half its equity at the bill rate plus the spread.
"""

from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import ConfigError, DataError
from second_derivative.portfolio import model as pm
from second_derivative.portfolio import returns as pr
from second_derivative.portfolio.config import ModelPortfolio, load_model_portfolios
from second_derivative.store.asof import asof, write_observations
from second_derivative.store.schema import connect

NY = "America/New_York"


def _row(
    series: str, period: pd.Timestamp, available: pd.Timestamp, value: float
) -> dict[str, object]:
    return {"series_id": series, "period_date": period, "available_at": available,
            "value": value, "vintage": pd.NaT, "source": "test"}  # fmt: skip


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=NY)


# --- known_on -------------------------------------------------------------------------------


def test_a_value_counts_from_its_first_publication_at_the_18_00_cutoff() -> None:
    observed = pd.DataFrame(
        {"value": [1.0, 2.0], "first_available_at": [_ts("2020-01-06 17:59"),
                                                      _ts("2020-01-07 18:01")]},
        index=pd.DatetimeIndex(["2019-12-01", "2020-01-01"]),
    )  # fmt: skip
    days = pd.DatetimeIndex(["2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"])
    got = pr.known_on(observed, days)
    # Published 17:59 counts that day; 18:01 counts only the next day.
    assert np.isnan(got.iloc[0])
    assert got.tolist()[1:] == [1.0, 1.0, 2.0]


def test_a_later_period_published_first_is_not_replaced_by_an_earlier_one() -> None:
    observed = pd.DataFrame(
        {"value": [1.0, 2.0], "first_available_at": [_ts("2020-01-09 09:00"),
                                                      _ts("2020-01-07 09:00")]},
        index=pd.DatetimeIndex(["2019-12-01", "2020-01-01"]),
    )  # fmt: skip
    got = pr.known_on(observed, pd.DatetimeIndex(["2020-01-08", "2020-01-10"]))
    assert got.tolist() == [2.0, 2.0]


# --- single-asset returns -------------------------------------------------------------------


def test_total_return_adds_the_known_dividend_accrued_over_calendar_days() -> None:
    days = pd.DatetimeIndex(["2020-01-03", "2020-01-06"])  # Friday to Monday: 3 days
    close = pd.Series([100.0, 101.0], index=days)
    dividend = pd.Series([3.6525, 3.6525], index=days)
    got = pr.price_total_return(close, dividend)
    assert np.isnan(got.iloc[0])
    assert got.iloc[1] == pytest.approx(0.01 + 3.6525 / 100.0 * 3 / 365.25, abs=1e-15)


def test_no_dividend_known_gives_no_total_return() -> None:
    days = pd.DatetimeIndex(["2020-01-03", "2020-01-06"])
    got = pr.price_total_return(pd.Series([100.0, 101.0], index=days),
                                pd.Series([np.nan, np.nan], index=days))  # fmt: skip
    assert got.isna().all()


def test_cash_earns_the_rate_known_at_the_previous_close() -> None:
    days = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
    got = pr.accrual_return(pd.Series([5.0, 9.0, 9.0], index=days))
    assert np.isnan(got.iloc[0])
    assert got.iloc[1] == pytest.approx(1.05 ** (1 / 365.25) - 1.0, abs=1e-15)
    assert got.iloc[2] == pytest.approx(1.09 ** (3 / 365.25) - 1.0, abs=1e-15)


def _flat(dates: list[str], zero_pct: list[float]) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame(
        {"BETA0": zero_pct, "BETA1": [0.0] * n, "BETA2": [0.0] * n, "BETA3": [0.0] * n,
         "TAU1": [1.0] * n, "TAU2": [np.nan] * n},
        index=pd.DatetimeIndex(dates),
    )  # fmt: skip


def _price(c: float, z: float, dt: float) -> float:
    """A 10-year semiannual bond with coupon c, `dt` years after issue, on a flat continuous z."""
    flows = sum(c / 2 * np.exp(-z * (k / 2 - dt)) for k in range(1, 21))
    return float(flows + np.exp(-z * (10 - dt)))


def test_par_coupon_on_a_flat_curve_is_the_semiannual_equivalent_rate() -> None:
    got = pr.par_coupon(_flat(["2020-01-02"], [5.0])).iloc[0]
    assert got == pytest.approx(2 * (np.exp(0.025) - 1), abs=1e-12)


def test_a_par_bond_on_an_unchanged_flat_curve_grows_at_the_curve_rate() -> None:
    got = pr.par_bond_returns(_flat(["2020-01-03", "2020-01-06"], [5.0, 5.0]))
    assert got.iloc[1] == pytest.approx(np.exp(0.05 * 3 / 365.25) - 1, abs=1e-12)


def test_a_rate_rise_loses_what_repricing_the_bond_by_hand_loses() -> None:
    got = pr.par_bond_returns(_flat(["2020-01-03", "2020-01-06"], [5.0, 6.0])).iloc[1]
    c = 2 * (np.exp(0.025) - 1)
    assert got == pytest.approx(_price(c, 0.06, 3 / 365.25) - 1.0, abs=1e-12)
    assert -0.08 < got < -0.07  # duration about 7.8 years


def test_bond_gaps_of_half_a_year_or_unordered_dates_are_rejected() -> None:
    with pytest.raises(DataError, match="half a year"):
        pr.par_bond_returns(_flat(["2020-01-03", "2020-08-03"], [5.0, 5.0]))
    with pytest.raises(DataError, match="maturity"):
        pr.par_coupon(_flat(["2020-01-03"], [5.0]), 10.2)


def test_returns_from_another_calendar_compound_into_the_next_trading_day() -> None:
    source = pd.Series([np.nan, 0.01, 0.02, 0.03],
                       index=pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-04",
                                               "2020-01-06"]))  # fmt: skip
    days = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    got = pr.returns_on_days(source, days)
    assert got.iloc[2] == pytest.approx(1.02 * 1.03 - 1, abs=1e-12)  # Saturday's return folded in
    assert np.isnan(got.iloc[3])  # after the last published curve: not known


# --- portfolios -----------------------------------------------------------------------------


def _portfolio(weights: dict[str, float], leverage: float = 1.0) -> ModelPortfolio:
    return ModelPortfolio(id="p", name="p", weights=weights, leverage=leverage, shown=True)


def test_a_6040_portfolio_drifts_within_the_month_and_resets_at_its_end() -> None:
    days = pd.DatetimeIndex(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04"])
    assets = pd.DataFrame({"sp500": [np.nan, 0.10, 0.10, 0.10],
                           "treasury_10y": [np.nan, 0.0, 0.0, 0.0]}, index=days)  # fmt: skip
    got = pm.portfolio_returns(assets, _portfolio({"sp500": 0.6, "treasury_10y": 0.4}), 1.5)
    # Set up at the close of 01-31 (the first complete day); reset there (a month end).
    assert got.index[0] == pd.Timestamp("2020-02-03")
    assert got.iloc[0] == pytest.approx(0.06, abs=1e-12)
    # 02-04: stocks are 0.66 of 1.06 after drifting; no reset inside the month.
    assert got.iloc[1] == pytest.approx(0.066 / 1.06, abs=1e-12)


def test_a_leveraged_portfolio_pays_the_bill_plus_spread_on_its_loan() -> None:
    days = pd.DatetimeIndex(["2020-01-31", "2020-02-03"])
    assets = pd.DataFrame({"sp500": [0.0, 0.02], "bill": [0.0, 0.001]}, index=days)
    got = pm.portfolio_returns(assets, _portfolio({"sp500": 1.0}, 1.5), 1.5)
    loan_growth = 1.001 * (1.015 ** (3 / 365.25)) - 1
    assert got.iloc[0] == pytest.approx(1.5 * 0.02 - 0.5 * loan_growth, abs=1e-12)


def test_equity_reaching_zero_and_gaps_raise() -> None:
    days = pd.DatetimeIndex(["2020-01-31", "2020-02-03", "2020-02-04"])
    crash = pd.DataFrame({"sp500": [0.0, -0.7, 0.0], "bill": [0.0, 0.0, 0.0]}, index=days)
    with pytest.raises(DataError, match="equity reached zero"):
        pm.portfolio_returns(crash, _portfolio({"sp500": 1.0}, 1.5), 0.0)
    gap = pd.DataFrame({"sp500": [0.01, np.nan, 0.01]}, index=days)
    got = pm.portfolio_returns(gap, _portfolio({"sp500": 1.0}), 0.0)
    assert list(got.index) == []  # the stretch after the gap is one day: set-up only
    with pytest.raises(DataError, match="no returns"):
        pm.portfolio_returns(gap, _portfolio({"nasdaq": 1.0}), 0.0)


def test_worst_drawdown_and_yearly_figures_by_hand() -> None:
    r = pd.Series([0.10, -0.20, 0.05, -0.10, 0.50],
                  index=pd.DatetimeIndex(["2019-12-30", "2019-12-31", "2020-01-02",
                                          "2020-01-03", "2020-01-06"]))  # fmt: skip
    dd = pm.worst_drawdown(r)
    assert dd.depth == pytest.approx(1 - 1.1 * 0.8 * 1.05 * 0.9 / 1.1, abs=1e-12)
    assert (dd.peak, dd.trough) == (pd.Timestamp("2019-12-30"), pd.Timestamp("2020-01-03"))
    y = pm.yearly(r)
    assert y.loc[2020, "return"] == pytest.approx(1.05 * 0.9 * 1.5 - 1, abs=1e-12)
    assert y.loc[2019, "worst_drawdown"] == pytest.approx(0.2, abs=1e-12)


# --- config ---------------------------------------------------------------------------------


def test_the_real_config_shows_four_portfolios_and_hides_two() -> None:
    cfg = load_model_portfolios()
    assert [p.id for p in cfg.shown()] == ["us_6040", "us_equity", "growth_heavy",
                                           "us_equity_150"]  # fmt: skip
    hidden = [p for p in cfg.portfolios if not p.shown]
    assert {p.id for p in hidden} == {"global_6040", "ca_balanced"}


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ({"weights": {"sp500": 0.5}}, "sum to 1"),
        ({"weights": {"world_equity": 1.0}}, "assets with history"),
        ({"weights": {"gold": 1.0}}, "unknown assets"),
        ({"shown": False}, "hidden_reason"),
        ({"leverage": 0.5}, "leverage"),
    ],
)
def test_bad_portfolio_entries_stop_the_load(
    tmp_path: Path, entry: dict[str, object], reason: str
) -> None:
    base: dict[str, object] = {"id": "x", "name": "x", "weights": {"sp500": 1.0},
                               "leverage": 1.0, "shown": True}  # fmt: skip
    import yaml

    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump({"financing": {"loan_spread_pct_points": 1.5},
                                    "portfolios": [base | entry]}))  # fmt: skip
    with pytest.raises(ConfigError, match=reason):
        load_model_portfolios(path)


# --- no look-ahead --------------------------------------------------------------------------


def _store(n_days: int, seed: int) -> duckdb.DuckDBPyConnection:
    """A store with every input on business days, each published with its real-world delay."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1990-01-01", periods=n_days)
    rows = []
    sp = 100 * np.cumprod(1 + rng.normal(0, 0.01, n_days))
    nq = 100 * np.cumprod(1 + rng.normal(0, 0.012, n_days))
    for d, s, q in zip(days, sp, nq, strict=True):
        close = d + pd.Timedelta(hours=16)
        rows.append(_row(pr.SP500, d, close.tz_localize(NY), float(s)))
        rows.append(_row(pr.NASDAQ, d, close.tz_localize(NY), float(q)))
        params = {"BETA0": 5 + rng.normal(0, 0.05), "BETA1": -1.0, "BETA2": 0.5, "BETA3": 0.0,
                  "TAU1": 2.0}  # fmt: skip
        pub = (d + pd.Timedelta(days=10, hours=9)).tz_localize(NY)
        rows += [_row(f"{pr.GSW}:{k}", d, pub, float(v)) for k, v in params.items()]
    for m in pd.date_range("1989-01-01", days[-1], freq="MS"):
        rows.append(_row(pr.DIVIDEND, m, (m + pd.Timedelta(days=153, hours=9)).tz_localize(NY),
                         float(3 + rng.normal(0, 0.1))))  # fmt: skip
        rows.append(_row(pr.BILL, m, (m + pd.Timedelta(days=35, hours=9)).tz_localize(NY),
                         float(5 + rng.normal(0, 0.2))))  # fmt: skip
    con = connect(":memory:")
    write_observations(con, pd.DataFrame(rows), datetime(2026, 1, 1, tzinfo=UTC))
    return con


@settings(max_examples=5, deadline=None)
@given(seed=st.integers(0, 100), cut=st.integers(40, 280))
def test_returns_known_on_a_day_never_change_when_later_data_arrive(seed: int, cut: int) -> None:
    con = _store(300, seed)
    days = asof(con, pr.SP500, date(2030, 1, 1)).index
    t1 = days[cut].date()
    early = pr.asset_returns(con, t1)
    late = pr.asset_returns(con, days[-1].date()).loc[early.index]
    # Days known as of t1 keep their value; days unknown then may since have been filled in.
    known = early.notna()
    assert np.allclose(early[known].fillna(0), late[known].fillna(0), rtol=0, atol=1e-15)
    last_bond = pd.Timestamp(str(early["treasury_10y"].last_valid_index()))
    assert last_bond < pd.Timestamp(t1)  # the curve is published 10 days late
    cfg = load_model_portfolios()
    for p in cfg.shown():
        a = pm.portfolio_returns(early, p, 1.5)
        b = pm.portfolio_returns(late, p, 1.5).reindex(a.index)
        assert np.allclose(a, b, rtol=0, atol=1e-12)
