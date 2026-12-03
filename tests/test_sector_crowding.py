"""Batch-4b sector series (dividend yield, net issuance, firm and value shares), the Relative
Opportunity labels and the batch split (phase 3b step 4b, spec/decisions.md 2026-12-02)."""

import math
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import sector_scorecards as ss
from second_derivative.errors import DataError
from second_derivative.sectors import inputs as si
from second_derivative.sectors.labels import opportunity_label
from second_derivative.sectors.registry import SectorConfig
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect

MONTHS = pd.date_range("1980-01-01", periods=26, freq="MS")
SECTOR = ("A",)


def _frame(a: float | np.ndarray, b: float | np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"A": a, "B": b}, index=MONTHS, dtype="float64")


def test_firm_and_value_shares_are_the_sectors_part_of_the_whole() -> None:
    firms = _frame(10.0, 30.0)
    size = _frame(2.0, 1.0)
    assert si.firm_share(firms, SECTOR).iloc[0] == pytest.approx(0.25)
    assert si.market_value_share(firms, size, SECTOR).iloc[0] == pytest.approx(20 / 50)


def test_dividend_yield_is_the_trailing_12_month_gap_minus_the_markets() -> None:
    price = _frame(1.0, 1.0)
    with_div = _frame(1.5, 1.1)  # gaps 0.5% and 0.1% a month
    out = si.dividend_yield_vs_market(with_div, price, _frame(10.0, 30.0), _frame(2.0, 1.0), SECTOR)
    assert out.index[0] == MONTHS[11]  # needs 12 months
    market = 12 * (20 * 0.005 + 30 * 0.001) / 50
    assert out.iloc[0] == pytest.approx(12 * 0.005 - market)


def test_net_issuance_counts_value_added_beyond_the_price_return() -> None:
    # Sector value doubles at the start of month 13 with no price move: issuance of log 2,
    # against the market's log(70 / 50).
    size_a = np.where(np.arange(len(MONTHS)) >= 13, 4.0, 2.0)
    out = si.net_issuance_vs_market(_frame(0.0, 0.0), _frame(10.0, 30.0), _frame(size_a, 1.0),
                                    SECTOR)  # fmt: skip
    assert out.loc[MONTHS[12]] == pytest.approx(math.log(2) - math.log(70 / 50))


def test_a_pure_price_move_is_not_issuance() -> None:
    r = 1.0  # % a month, every industry; size grows with the price
    size = _frame(2.0 * 1.01 ** np.arange(len(MONTHS)), 1.0 * 1.01 ** np.arange(len(MONTHS)))
    out = si.net_issuance_vs_market(_frame(r, r), _frame(10.0, 30.0), size, SECTOR)
    assert len(out) > 0
    assert np.allclose(out.to_numpy(), 0.0, atol=1e-12)


def test_an_industry_with_firms_but_no_size_is_an_error() -> None:
    size = _frame(2.0, 1.0)
    size.iloc[3, 0] = np.nan
    with pytest.raises(DataError, match="no average firm size for A"):
        si.market_value_share(_frame(10.0, 30.0), size, SECTOR)


def test_relative_opportunity_labels_mirror_relative_risk() -> None:
    days = pd.bdate_range("1980-01-01", "1986-12-31")
    market = pd.Series(1.0, index=days)
    years = (days - days[0]).days / 365.25

    def growing(rate: float) -> pd.Series:
        return pd.Series((1 + rate) ** years, index=days)

    # 7% a year: below 10 points in 12 months, above 20 (22.5) in 36 months.
    assert opportunity_label(growing(0.07), market, 12).dropna().eq(0.0).all()
    assert opportunity_label(growing(0.07), market, 36).dropna().eq(1.0).all()
    # 12% a year: above both bars; 5% a year: below both (15.8 points in 36 months).
    assert opportunity_label(growing(0.12), market, 12).dropna().eq(1.0).all()
    assert opportunity_label(growing(0.05), market, 36).dropna().eq(0.0).all()
    lr = opportunity_label(growing(0.12), market, 36)
    assert lr.loc["1984-02-01":].isna().all()  # open: 36 months not yet seen
    with pytest.raises(DataError):
        opportunity_label(market, market, 24)


def test_monthly_returns_are_never_read_with_the_proxy_lag() -> None:
    """A month's return is dated its first day: with the 1-day proxy lag the whole month would
    leak. The crowding series must count it only from its stamped publication."""
    months = pd.date_range("1980-01-01", periods=30, freq="MS")
    posted = pd.Timedelta(days=80)
    rows = []
    for ind in ("Oil", "Coal"):
        parts = ((f"{si.FIRMS}:{ind}", 10.0), (f"{si.SIZE}:{ind}", 5.0),
                 (f"{si.EX_DIV_MONTHLY}:{ind}", 1.0), (f"{si.VW_MONTHLY}:{ind}", 1.3))  # fmt: skip
        for sid, v in parts:
            rows.append(pd.DataFrame({
                "series_id": sid, "period_date": months,
                "available_at": (months + posted).tz_localize("UTC"), "value": v,
                "vintage": pd.NaT, "source": "synthetic",
            }))  # fmt: skip
    con = connect(":memory:")
    write_observations(con, pd.concat(rows, ignore_index=True), datetime(2026, 1, 1, tzinfo=UTC))
    cfg = SectorConfig(id="energy", name="Energy", industries=("Oil",), live="XLE",
                       experimental=False)  # fmt: skip
    as_of = date(1981, 9, 15)
    newest_public = max(m for m in months if (m + posted).date() < as_of)
    for name in ("dividend_yield", "net_issuance"):
        s = si.crowding_series(con, name, cfg, as_of)
        assert s.index.max() <= newest_public, name
    # Firm counts and sizes (start-of-month values) keep the proxy lag.
    assert si.crowding_series(con, "firm_share", cfg, as_of).index.max() == pd.Timestamp(
        "1981-09-01"
    )


def test_batch_two_is_the_new_indicators_and_every_opportunity_test() -> None:
    assert ss.in_batch("sg__net_issuance_12m", "sector_relative_risk", 2)
    assert ss.in_batch("sg__relative_strength_12m", "sector_long_run_opportunity", 2)
    assert not ss.in_batch("sg__relative_strength_12m", "sector_relative_risk", 2)
    assert ss.in_batch("sg__relative_strength_12m", "sector_relative_risk", 1)
    assert not ss.in_batch("sg__net_issuance_12m", "sector_correction_risk", 1)
    assert ss.BATCH_CONTROL_SCORES[2] == ss.NEW_SCORES
