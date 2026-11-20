"""Inputs to the training scorecards (phase 1 step 10, part 1): Firth's logit, the Bottoming and
Rebound labels, and the pre-registered international indicator versions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest.labels import (
    bottoming_label,
    drawdown_episodes,
    rebound_label,
)
from second_derivative.errors import ConfigError, DataError
from second_derivative.indicators import custom
from second_derivative.indicators.registry import load_indicators
from second_derivative.validation.international import (
    load_international,
    market_version,
)
from second_derivative.validation.mapping import fit_logit
from second_derivative.validation.markets import load_markets

# --- Firth -------------------------------------------------------------------------------------


def test_firth_on_a_separated_two_by_two_table_adds_half_to_each_cell() -> None:
    # For a binary x the Firth fit equals the ML fit on counts + 1/2 (Firth 1993): with all
    # x=0 rows 0 and all x=1 rows 1 (10 each), p0 = 0.5/11 and p1 = 10.5/11.
    x = np.r_[np.zeros(10), np.ones(10)]
    y = x.copy()
    with pytest.raises(DataError, match=r"separated|converge"):
        fit_logit(x, y)
    fit = fit_logit(x, y, firth=True)
    assert fit.intercept == pytest.approx(np.log(0.5 / 10.5), abs=1e-8)
    assert fit.slope == pytest.approx(2 * np.log(10.5 / 0.5), abs=1e-8)


def test_firth_unseparated_two_by_two_matches_half_counts() -> None:
    # x=0: 3 events of 20; x=1: 8 of 12. Firth = logit of (k + 1/2) / (n + 1) in each group.
    x = np.r_[np.zeros(20), np.ones(12)]
    y = np.r_[np.ones(3), np.zeros(17), np.ones(8), np.zeros(4)]
    fit = fit_logit(x, y, firth=True)
    p0, p1 = 3.5 / 21, 8.5 / 13
    assert fit.intercept == pytest.approx(np.log(p0 / (1 - p0)), abs=1e-8)
    assert fit.slope == pytest.approx(np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0)), abs=1e-8)
    # The plain ML fit is the raw shares: Firth shrinks the slope toward zero.
    ml = fit_logit(x, y)
    assert 0 < fit.slope < ml.slope


def test_firth_never_flips_the_sign_and_its_base_rate_is_shrunk() -> None:
    x = np.r_[np.zeros(20), np.ones(20)]
    y = np.r_[np.ones(10), np.zeros(10), np.ones(2), np.zeros(18)]  # higher x, fewer events
    fit = fit_logit(x, y, firth=True)
    assert fit.slope == 0.0
    assert 1 / (1 + np.exp(-fit.intercept)) == pytest.approx(12.5 / 41)


# --- Bottoming and Rebound ---------------------------------------------------------------------


def _closes(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("1990-01-01", periods=len(values)), dtype=float)


def _episode_path() -> pd.Series:
    # High 100 on day 0; falls 1 a day to 80 on day 20 (trough), back to 100 on day 40, then up.
    down = [100.0 - i for i in range(21)]
    up = [80.0 + i for i in range(1, 21)]
    return _closes(down + up + [100.0 + 0.1 * i for i in range(1, 400)])


def test_episode_starts_at_the_ten_percent_close_and_ends_at_the_recovery() -> None:
    (e,) = drawdown_episodes(_episode_path())
    assert (e.start, e.trough, e.end) == (10, 20, 40)  # 90 is exactly 10% below 100


def test_open_episodes_are_left_out() -> None:
    assert drawdown_episodes(_closes([100.0, 85.0, 80.0, 82.0])) == []


def test_episode_ends_a_year_after_the_low_without_recovery_by_then() -> None:
    # Low on day 2, still below the high a year later, recovered after 400 days.
    values = [100.0, 89.0, 70.0] + [75.0] * 400 + [101.0]
    closes = _closes(values)
    (e,) = drawdown_episodes(closes)
    year_after = closes.index.searchsorted(closes.index[2] + pd.DateOffset(months=12), "right") - 1
    assert (e.start, e.trough, e.end) == (1, 2, year_after)


def test_bottoming_marks_63_days_before_to_10_after_the_low_inside_episodes() -> None:
    down = [100.0] + [89.0 - 0.1 * i for i in range(100)]  # starts day 1, trough day 100
    up = [79.1 + 0.5 * i for i in range(1, 60)]  # back above 100 on day ~142
    closes = _closes(down + up + [110.0] * 300)
    (e,) = drawdown_episodes(closes)
    assert e.trough == 100
    lab = bottoming_label(closes)
    assert np.isnan(lab.iloc[0])  # before the episode
    assert lab.iloc[36] == 0.0  # 64 days before the low
    assert lab.iloc[37] == 1.0  # 63 days before
    assert lab.iloc[110] == 1.0  # 10 days after
    assert lab.iloc[111] == 0.0
    assert np.isnan(lab.iloc[e.end + 1])  # after the episode


def test_rebound_needs_the_low_behind_and_higher_prices_6_and_12_months_on() -> None:
    closes = _episode_path()
    lab = rebound_label(closes)
    assert lab.iloc[15] == 0.0  # before the low: a lower close is still ahead
    assert lab.iloc[20] == 1.0  # at the low: nothing lower ahead, higher 6 and 12 months on
    assert lab.iloc[30] == 1.0
    assert np.isnan(lab.iloc[5])  # outside the episode
    # A second, lower low within the year makes earlier days 0 even after a bounce.
    v = closes.to_numpy().copy()
    v[25] = 75.0
    lab2 = rebound_label(_closes(list(v)))
    assert lab2.iloc[20] == 0.0
    assert lab2.iloc[25] == 1.0


# --- International versions --------------------------------------------------------------------


def test_international_config_names_only_discovery_markets_and_ingested_series() -> None:
    from second_derivative.ingest.config import load_datasets

    cfg = load_international()
    markets = load_markets()
    ingested = {d.dataset for d in load_datasets() if d.source == "fred"}
    specs = load_indicators()
    for ind_id, intl in cfg.indicators.items():
        assert set(intl.markets) <= set(markets.discovery)
        for cc in intl.markets:
            s = market_version(specs[ind_id], intl, cc)
            refs = [s.source.series]
            refs += [s.source.minus.series] if s.source.minus else []
            refs += [r.series for r in getattr(s.transform, "others", [])]
            assert set(refs) <= ingested, (s.id, refs)


def test_market_version_keeps_the_us_sign_and_threshold() -> None:
    cfg = load_international()
    specs = load_indicators()
    us = specs["curve_10y3m"]
    de = market_version(us, cfg.indicators["curve_10y3m"], "DE")
    assert de.id == "curve_10y3m_de"
    assert de.feeds == {"correction_risk": -1}
    assert de.thresholds == us.thresholds
    assert de.source.series == "IRLTLT01DEM156N"
    assert de.source.minus is not None
    assert de.source.minus.series == "IR3TIB01DEM156N"
    assert de.primary_target.score == "correction_risk"
    with pytest.raises(ConfigError, match="no international version"):
        market_version(us, cfg.indicators["curve_10y3m"], "JP")


def test_heldout_market_in_the_international_config_is_refused(tmp_path: Path) -> None:
    held = load_markets().heldout[0]
    text = Path("config/international.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "international.yaml"
    bad.write_text(text.replace("[AU, BE, DE, ES, GB, JP, SE]", f"[AU, {held}]"), encoding="utf-8")
    with pytest.raises(ConfigError, match="not discovery markets"):
        load_international(bad)


def test_annualised_3m_from_growth_minus_yoy() -> None:
    idx = pd.date_range("2000-01-01", periods=6, freq="MS")
    mom = pd.Series([0.0, 1.0, 1.0, 1.0, 0.0, 0.5], index=idx)
    yoy = pd.Series([2.0] * 6, index=idx)
    out = custom.annualised_3m_from_growth_minus_yoy(mom, yoy)
    assert np.isnan(out.iloc[1])  # fewer than three months
    assert out.iloc[3] == pytest.approx(1.01**12 - 1 - 0.02)
    assert out.iloc[5] == pytest.approx((1.01 * 1.0 * 1.005) ** 4 - 1 - 0.02)
    # A missing month breaks the three-month run.
    gap = mom.drop(idx[2])
    out2 = custom.annualised_3m_from_growth_minus_yoy(gap, yoy)
    assert np.isnan(out2.loc[idx[3]])
    assert np.isnan(out2.loc[idx[4]])
    assert not np.isnan(out2.loc[idx[5]])


def test_rebound_needs_the_six_month_check_as_well_as_the_twelve() -> None:
    # Low 80 on day 20; day 30 closes at 90. Six months later the index is at 85 (below 90, above
    # the low); twelve months later at 120. Not a rebound week: 6 months on it was lower.
    idx = pd.bdate_range("1990-01-01", periods=400)
    v = np.r_[np.linspace(100, 80, 21), np.linspace(81, 90, 10), np.full(369, 88.0)]
    six = idx.searchsorted(idx[30] + pd.DateOffset(months=6), "right") - 1
    twelve = idx.searchsorted(idx[30] + pd.DateOffset(months=12), "right") - 1
    v[six] = 85.0
    v[twelve:] = 120.0
    lab = rebound_label(pd.Series(v, index=idx))
    assert lab.iloc[30] == 0.0
    v[six] = 95.0  # higher at both dates: a rebound week
    assert rebound_label(pd.Series(v, index=idx)).iloc[30] == 1.0
