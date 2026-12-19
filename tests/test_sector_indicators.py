"""Sector-generic indicators (spec/09b, phase 3b step 2): schema, loader, sector inputs read
with the 1-day proxy lag, the new transforms, and no look-ahead."""

import copy
import warnings
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydantic
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from statsmodels.tsa.stattools import adfuller

from second_derivative.errors import ConfigError, DataError
from second_derivative.indicators import custom as cu
from second_derivative.indicators.compute import history_as_of, weekly_values
from second_derivative.indicators.registry import SECTOR, load_indicators
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.sectors import history as hist
from second_derivative.sectors import inputs as si
from second_derivative.sectors.registry import FRENCH_49, SectorConfig, load_sectors
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect

BSADF_CV = 0.55  # the YAML threshold of sg__explosive_price_test_sector_price


def _daily(values: np.ndarray, start: str = "2000-01-03") -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype="float64")


# --- schema and loader -----------------------------------------------------------------------


def _raw(spec_id: str = "sg__sector_drawdown_52_week_high") -> dict[str, Any]:
    path = Path(f"config/indicators/{spec_id}.yaml")
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw


def test_real_sector_indicators_load_apart_from_the_market_ones() -> None:
    market = load_indicators()
    sector = load_indicators(scopes=SECTOR)
    generic = {k: v for k, v in sector.items() if v.scope == "sector_generic"}
    assert len(generic) == 16  # 11 of step 2 + 5 crowding and valuation of step 4b (2026-12-02)
    assert not set(market) & set(sector)
    assert all(s.scope == "market" for s in market.values())
    sector_ids = {c.id for c in load_sectors()}
    for spec in generic.values():
        assert set(spec.sector_feeds) == sector_ids
        # one hypothesis per indicator: the same signs for every sector
        assert len({tuple(sorted(f.items())) for f in spec.sector_feeds.values()}) == 1
        assert spec.source.provider == "sector"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"feeds": {"correction_risk": 1}}, "use sector_feeds"),
        ({"sector_feeds": {}}, "needs sector_feeds"),
        (
            {
                "primary_target": {
                    "score": "sector_rebound",
                    "horizon_months": 12,
                    "statistic": "auc",
                }
            },
            "no sign for sectors",
        ),
        (
            {
                "source": {
                    "provider": "sector",
                    "series": "close",
                    "frequency": "daily",
                    "vintages": False,
                    "publication_lag_days": 1,
                    "history_start": None,
                }
            },
            "sector series",
        ),
    ],
)
def test_schema_rejects_bad_sector_indicators(change: dict[str, Any], message: str) -> None:
    raw = _raw()
    raw.update(change)
    with pytest.raises(pydantic.ValidationError, match=message):
        IndicatorSpec.model_validate(raw)


def test_market_indicators_cannot_read_the_sector_provider() -> None:
    raw = yaml.safe_load(Path("config/indicators/spx_trend.yaml").read_text(encoding="utf-8"))
    raw["source"] = _raw()["source"]
    with pytest.raises(pydantic.ValidationError, match="only sector-scope"):
        IndicatorSpec.model_validate(raw)


def test_loader_needs_a_sign_for_exactly_every_sector(tmp_path: Path) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_text("id\nsg__sector_drawdown_52_week_high\n", encoding="utf-8")
    good = _raw()
    for feeds, ok in (
        (good["sector_feeds"], True),
        ({k: v for k, v in good["sector_feeds"].items() if k != "energy"}, False),
        ({**good["sector_feeds"], "shipping": {"sector_correction_risk": -1}}, False),
    ):
        raw = copy.deepcopy(good)
        raw["sector_feeds"] = feeds
        (tmp_path / "sg__sector_drawdown_52_week_high.yaml").write_text(
            yaml.safe_dump(raw), encoding="utf-8"
        )
        if ok:
            assert list(load_indicators(tmp_path, registry, scopes=SECTOR)) == [raw["id"]]
            assert load_indicators(tmp_path, registry) == {}  # market scope by default
        else:
            with pytest.raises(ConfigError, match="cover exactly"):
                load_indicators(tmp_path, registry, scopes=SECTOR)


# --- transforms: run-ups ---------------------------------------------------------------------


def _monthly(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2000-01-31", periods=len(values), freq="ME"))


def test_sector_runup_takes_the_smaller_of_raw_and_net() -> None:
    x = _monthly([100.0] + [100.0] * 11 + [110.0] + [110.0] * 11 + [200.0])
    flat = _monthly([1.0] * 25)
    up = _monthly([1.0] * 24 + [1.5])
    assert cu.sector_runup(x, flat, 2).iloc[:24].isna().all()
    assert cu.sector_runup(x, flat, 2).iloc[-1] == pytest.approx(1.0)
    assert cu.sector_runup(x, up, 2).iloc[-1] == pytest.approx(0.5)  # net 1.0 - 0.5
    down = _monthly([1.0] * 24 + [0.5])
    assert cu.sector_runup(x, down, 2).iloc[-1] == pytest.approx(1.0)  # raw is smaller


def test_sector_runup_accel_is_the_second_year_share_inside_a_runup() -> None:
    x = _monthly([100.0] + [100.0] * 11 + [110.0] + [110.0] * 11 + [200.0])
    flat = _monthly([1.0] * 25)
    out = cu.sector_runup_accel(x, flat, 2, runup_min=0.5)
    assert out.iloc[:24].isna().all()
    assert out.iloc[-1] == pytest.approx(1.0 - 0.1)  # 200/100 - 1 minus 110/100 - 1
    assert cu.sector_runup_accel(x, flat, 2, runup_min=1.01).iloc[-1] == 0.0
    # a run-up earned in the first year has no acceleration (floored at 0)
    early = _monthly([100.0] + [100.0] * 11 + [250.0] + [250.0] * 11 + [200.0])
    assert cu.sector_runup_accel(early, flat, 2, runup_min=0.5).iloc[-1] == 0.0


# --- transforms: leadership break ------------------------------------------------------------


def _leadership_reference(
    x: pd.Series, y: pd.Series, months: int, high_days: int, q: float, min_years: int
) -> pd.Series:
    """A plain loop over dates, written from the YAML's definition."""
    rs = cu.relative_return(x, y, months)
    dates = pd.DatetimeIndex(rs.index)
    start_known = dates[0] + pd.DateOffset(years=min_years)
    out = []
    for i, t in enumerate(dates):
        if t < start_known:
            out.append(np.nan)
            continue
        recent = [j for j in range(i + 1) if dates[j] > t - pd.Timedelta(days=high_days)]
        led = any(
            dates[j] >= start_known and rs.iloc[j] >= np.quantile(rs.iloc[: j + 1], q)
            for j in recent
        )
        high = max(rs.iloc[j] for j in recent)
        out.append(rs.iloc[i] - high if led else 0.0)
    return pd.Series(out, index=rs.index)


def test_leadership_break_matches_a_plain_loop() -> None:
    rng = np.random.default_rng(7)
    x = _daily(np.exp(np.cumsum(rng.normal(0.0, 0.02, 700))))
    y = _daily(np.exp(np.cumsum(rng.normal(0.0, 0.01, 700))))
    got = cu.leadership_break(x, y, months=1, high_days=60, quantile=0.9, min_years=1)
    ref = _leadership_reference(x, y, 1, 60, 0.9, 1)
    pd.testing.assert_series_equal(got, ref, check_names=False, atol=1e-12)
    values = got.dropna()
    assert (values <= 0).all()
    assert (values < 0).any()
    assert (values == 0).any()


def test_leadership_break_is_zero_while_rising_and_the_drop_after_leading() -> None:
    n = 400
    # log price convex in time: 1-month returns keep rising to new highs (top decile)
    rising = 100.0 * np.exp(2e-6 * np.arange(n) ** 2)
    x = _daily(np.r_[rising, np.full(30, rising[-1] * 0.8)])
    y = _daily(np.ones(n + 30))
    out = cu.leadership_break(x, y, months=1, high_days=60, quantile=0.9, min_years=1).dropna()
    rs = cu.relative_return(x, y, 1)
    # near its high throughout the rise (month lengths in business days make small wiggles)
    assert (out[out.index <= x.index[n - 1]].abs() < 0.01).all()
    last = out.index[-1]
    window = rs[rs.index > last - pd.Timedelta(days=60)]
    assert out.iloc[-1] == pytest.approx(rs.iloc[-1] - window.max())
    assert out[out.index > x.index[n - 1]].min() < -0.2  # the 20% drop, after leading


# --- transforms: explosive-price statistic ---------------------------------------------------


def test_bsadf_window_statistic_matches_statsmodels() -> None:
    rng = np.random.default_rng(1)
    z = np.cumsum(rng.normal(size=60))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        single = cu.bsadf_stats(z, 30, 30)
        for t in (30, 44, 59):
            ref = adfuller(z[t - 30 : t + 1], maxlag=0, regression="c", autolag=None)[0]
            assert single[t] == pytest.approx(ref, abs=1e-9)
        # the backward sup is the largest ADF over the window lengths ending at t
        sup = cu.bsadf_stats(z, 20, 40)
        refs = [adfuller(z[59 - n : 60], maxlag=0, regression="c", autolag=None)[0]
                for n in range(20, 41)]  # fmt: skip
    assert np.isnan(sup[:40]).all()
    assert sup[59] == pytest.approx(max(refs), abs=1e-9)


def test_bsadf_critical_value_has_its_size_and_flags_explosive_paths() -> None:
    rng = np.random.default_rng(99)  # not the seed the critical value was drawn with
    null = np.array([cu.bsadf_stats(np.cumsum(rng.normal(size=121)), 24, 120)[-1]
                     for _ in range(4000)])  # fmt: skip
    # 5% nominal; binomial 99.9% band for 4,000 draws is about 3.2% to 6.8%
    assert 0.032 < (null > BSADF_CV).mean() < 0.068
    # 3% a month for the last two years: explosive
    z = np.cumsum(rng.normal(0.0, 0.04, 121))
    z[-24:] += np.log(1.03) * np.arange(1, 25)
    assert cu.bsadf_stats(z, 24, 120)[-1] > BSADF_CV


def test_bsadf_samples_each_month_on_its_last_day_relative_to_the_market() -> None:
    dates = pd.bdate_range("1990-01-01", "2001-03-14")
    rng = np.random.default_rng(3)
    x = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, len(dates)))), index=dates)
    y = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, len(dates)))), index=dates)
    out = cu.bsadf(x, y, 24, 120)
    assert out.index[-1] == dates[-1]  # the current month counts from its latest day
    assert out.index[-2] == pd.Timestamp("2001-02-28")
    assert out.notna().sum() == len(out) - 120
    rel = pd.Series(np.log(x.to_numpy() / y.to_numpy()), index=x.index)
    monthly = rel[rel.index.isin(out.index)].to_numpy()
    np.testing.assert_allclose(out.to_numpy(), cu.bsadf_stats(monthly, 24, 120))
    # scaling both by the same market factor changes nothing
    pd.testing.assert_series_equal(cu.bsadf(x * 3.0, y * 3.0, 24, 120), out)


# --- causality of the new transforms ---------------------------------------------------------


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), cut=st.integers(300, 1500))
def test_new_transforms_use_only_the_past(seed: int, cut: int) -> None:
    rng = np.random.default_rng(seed)
    x = _daily(np.exp(np.cumsum(rng.normal(0.0005, 0.015, 1600))), "1995-01-02")
    y = _daily(np.exp(np.cumsum(rng.normal(0.0003, 0.01, 1600))), "1995-01-02")
    fns: list[Callable[[pd.Series, pd.Series], pd.Series]] = [
        lambda a, b: cu.leadership_break(a, b, 6, 365, 0.9, 1),
        lambda a, b: cu.sector_runup(a, b, 2),
        lambda a, b: cu.sector_runup_accel(a, b, 2, 0.1),
        lambda a, b: cu.bsadf(a, b, 6, 24),
    ]
    for fn in fns:
        full = fn(x, y)
        part = fn(x.iloc[:cut], y.iloc[:cut])
        # the truncated run's last point may be a month's partial point; compare the rest
        common = part.index[part.index < x.index[cut - 1]]
        if fn is fns[3]:
            common = common.intersection(full.index)
        pd.testing.assert_series_equal(part.loc[common], full.loc[common], check_names=False)


# --- sector inputs from the store, with the proxy lag ----------------------------------------

INDUSTRIES = ("Oil", "Coal")
CFG = SectorConfig(id="energy", name="Energy", industries=INDUSTRIES, live="XLE",
                   experimental=False)  # fmt: skip
DAYS = pd.bdate_range("1990-01-01", "1992-12-31")
MONTHS = pd.date_range("1990-01-01", "1992-12-01", freq="MS")
POSTED = pd.Timedelta(days=75)  # French's posting lag in the store


def _rows(series_id: str, values: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": series_id,
            "period_date": values.index,
            "available_at": (
                pd.DatetimeIndex(values.index) + (POSTED + pd.Timedelta(hours=23))
            ).tz_localize("UTC"),
            "value": values.to_numpy(),
            "vintage": pd.NaT,
            "source": "synthetic",
        }
    )


def _frames(seed: int = 0) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    out: dict[str, pd.Series] = {}
    for i, ind in enumerate(INDUSTRIES):
        out[f"{si.DAILY}:{ind}"] = pd.Series(rng.normal(0.03, 1.0, len(DAYS)), index=DAYS)
        out[f"{si.FIRMS}:{ind}"] = pd.Series(12.0 + i, index=MONTHS)
        out[f"{si.SIZE}:{ind}"] = pd.Series(rng.uniform(50, 150, len(MONTHS)), index=MONTHS)
    out[f"{si.FACTORS}:Mkt-RF"] = pd.Series(rng.normal(0.02, 0.8, len(DAYS)), index=DAYS)
    out[f"{si.FACTORS}:RF"] = pd.Series(0.01, index=DAYS)
    return out


def _store(frames: dict[str, pd.Series], before: pd.Timestamp | None = None) -> Any:
    con = connect(":memory:")
    rows = [_rows(k, v if before is None else v[v.index < before]) for k, v in frames.items()]
    write_observations(con, pd.concat(rows, ignore_index=True), datetime(2026, 1, 1, tzinfo=UTC))
    return con


def test_sector_level_sees_each_close_the_next_evening_not_after_french_posts() -> None:
    frames = _frames()
    con = _store(frames)
    as_of = date(1991, 6, 12)  # a Wednesday
    level = si.sector_level(con, CFG, as_of)
    assert level.index[-1] == pd.Timestamp("1991-06-11")  # not the 75-day posting lag
    daily = pd.DataFrame({i: frames[f"{si.DAILY}:{i}"] for i in INDUSTRIES})
    weights = hist.monthly_weights(
        pd.DataFrame({i: frames[f"{si.FIRMS}:{i}"] for i in INDUSTRIES}),
        pd.DataFrame({i: frames[f"{si.SIZE}:{i}"] for i in INDUSTRIES}),
    )
    full = hist.total_return_index(hist.sector_returns(daily, weights))
    pd.testing.assert_series_equal(
        level, full.loc[: level.index[-1]], check_names=False, check_freq=False
    )
    market = si.market_level(con, as_of)
    assert market.index[-1] == pd.Timestamp("1991-06-11")
    with pytest.raises(DataError, match="no daily industry returns"):
        si.sector_level(con, CFG, date(1989, 12, 1))


def test_sector_level_waits_for_the_weights_of_a_month_the_daily_file_runs_into() -> None:
    frames = _frames()
    for ind in INDUSTRIES:  # monthly files end in 1991-05; the daily file runs on
        for name in (si.FIRMS, si.SIZE):
            key = f"{name}:{ind}"
            frames[key] = frames[key].loc[:"1991-05-01"]
    con = _store(frames)
    level = si.sector_level(con, CFG, date(1991, 6, 12))
    assert level.index[-1] == pd.Timestamp("1991-05-31")  # June waits for June's weights


def test_sector_level_still_refuses_a_month_missing_before_the_last_weights() -> None:
    frames = _frames()
    for ind in INDUSTRIES:
        for name in (si.FIRMS, si.SIZE):
            key = f"{name}:{ind}"
            frames[key] = frames[key].drop(pd.Timestamp("1991-03-01"))
    con = _store(frames)
    with pytest.raises(DataError, match="no weights for month 1991-03"):
        si.sector_level(con, CFG, date(1991, 6, 12))


def _spec(spec_id: str) -> IndicatorSpec:
    return load_indicators(scopes=SECTOR)[spec_id]


def test_a_sector_indicator_needs_its_sector() -> None:
    con = _store(_frames())
    spec = _spec("sg__sector_drawdown_52_week_high")
    with pytest.raises(DataError, match="needs a sector"):
        history_as_of(con, spec, date(1991, 6, 12))
    with pytest.raises(DataError, match="needs a sector"):
        weekly_values(con, spec, [date(1991, 6, 14)])


@settings(max_examples=10, deadline=None)
@given(day=st.integers(0, 500), gap=st.integers(1, 120))
def test_truncating_data_after_the_as_of_date_changes_nothing(day: int, gap: int) -> None:
    frames = _frames(seed=day)
    # from 1991-01-07: past the first year, so the 52-week drawdown has a value
    t1 = (pd.Timestamp("1991-01-07") + pd.Timedelta(days=day)).date()
    t2 = t1 + timedelta(days=gap)
    full, cut = _store(frames), _store(frames, before=pd.Timestamp(t1))
    for spec_id in ("sg__sector_drawdown_52_week_high", "sg__relative_strength_s_p_500_3"):
        spec = _spec(spec_id)
        a = weekly_values(full, spec, [t1, t2], CFG)
        b = weekly_values(cut, spec, [t1], CFG)
        assert a.iloc[0] == b.iloc[0] or (np.isnan(a.iloc[0]) and np.isnan(b.iloc[0]))


def test_the_as_of_days_own_return_waits_for_the_next_evening() -> None:
    frames = _frames()
    t = pd.Timestamp("1991-06-12")
    shocked = dict(frames)
    for ind in INDUSTRIES:
        s = frames[f"{si.DAILY}:{ind}"].copy()
        s[s.index == t] = -30.0
        shocked[f"{si.DAILY}:{ind}"] = s
    spec = _spec("sg__sector_drawdown_52_week_high")
    base, hit = _store(frames), _store(shocked)
    same_day, next_day = t.date(), (t + pd.Timedelta(days=1)).date()
    assert history_as_of(base, spec, same_day, CFG).iloc[-1] == pytest.approx(
        history_as_of(hit, spec, same_day, CFG).iloc[-1]
    )
    assert history_as_of(hit, spec, next_day, CFG).iloc[-1] < -0.25


# --- sector-specific layer (phase 3b step 3) ---------------------------------------------------


def test_seasonal_gap_compares_with_the_same_week_of_past_years() -> None:
    dates = pd.date_range("2000-01-07", "2006-12-29", freq="W-FRI")
    years = dates.year.to_numpy()
    x = pd.Series(100.0 + (years - 2000) * 10.0, index=dates)  # flat within each year
    out = cu.seasonal_gap(x, 5)
    assert out[out.index < pd.Timestamp("2005-01-07")].isna().all()
    # 2005: 150 against the average of 2000-2004 (100..140) = 120
    assert out.loc["2005-06-03"] == pytest.approx(150.0 / 120.0 - 1.0)
    assert out.loc["2006-06-02"] == pytest.approx(160.0 / 130.0 - 1.0)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 10_000), cut=st.integers(260, 600))
def test_seasonal_gap_uses_only_the_past(seed: int, cut: int) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-05", periods=700, freq="W-FRI")
    x = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.02, 700))), index=dates)
    full, part = cu.seasonal_gap(x, 5), cu.seasonal_gap(x.iloc[:cut], 5)
    pd.testing.assert_series_equal(part, full.iloc[:cut])


def test_real_sector_specific_indicators_sign_only_their_own_sector() -> None:
    specs = [s for s in load_indicators(scopes=SECTOR).values() if s.scope == "sector_specific"]
    assert len(specs) == 39
    for spec in specs:
        assert len(spec.sectors) == 1
        assert set(spec.sector_feeds) == set(spec.sectors)


def test_loader_rejects_a_sector_specific_sign_for_another_sector(tmp_path: Path) -> None:
    spec_id = "homebuilders__new_home_months_supply"
    registry = tmp_path / "registry.csv"
    registry.write_text(f"id\n{spec_id}\n", encoding="utf-8")
    raw = _raw(spec_id)
    raw["sector_feeds"] = {**raw["sector_feeds"], "reits": {"sector_correction_risk": 1}}
    (tmp_path / f"{spec_id}.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="exactly its sectors"):
        load_indicators(tmp_path, registry, scopes=SECTOR)


# --- second batch (phase 3b step 3) ----------------------------------------------------------


def test_splice_rescales_an_index_and_joins_a_rate_as_is() -> None:
    old = _monthly([50.0, 55.0, 60.0, 66.0])
    new = pd.Series([120.0, 132.0], index=old.index[2:])
    from second_derivative.indicators import transforms as tf

    joined = tf.splice(new, old, ratio=True)
    # old scaled by 120 / 60 = 2 before the join; the change across the join is old's
    assert joined.tolist() == [100.0, 110.0, 120.0, 132.0]
    assert tf.splice(new, old, ratio=False).tolist() == [50.0, 55.0, 120.0, 132.0]
    assert tf.splice(new.iloc[:0], old, ratio=True).equals(old)  # before the new one starts
    with pytest.raises(DataError, match="positive old value"):
        tf.splice(new, old * -1.0, ratio=True)


def test_schema_splice_only_on_a_plain_series() -> None:
    raw = _raw("reits__cre_lending_standards")
    assert IndicatorSpec.model_validate(raw).source.splice is not None
    raw["source"]["minus"] = {"provider": "fred", "series": "DGS10"}
    with pytest.raises(pydantic.ValidationError, match="splice"):
        IndicatorSpec.model_validate(raw)


def _fred_rows(series_id: str, values: pd.Series, lag_days: int) -> pd.DataFrame:
    rows = _rows(series_id, values)
    rows["available_at"] = (
        # 20:00 UTC: before the 18:00 New York cutoff in summer and winter alike
        pd.DatetimeIndex(values.index) + pd.Timedelta(days=lag_days, hours=20)
    ).tz_localize("UTC")
    return rows


def test_a_spliced_indicator_reads_the_old_series_until_the_new_one_starts() -> None:
    days = pd.bdate_range("1995-01-02", "2008-12-31")
    rng = np.random.default_rng(5)
    old = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.003, len(days)))), index=days)
    old = old[old.index < pd.Timestamp("2007-06-01")]  # discontinued
    new = (old * 1.3)[old.index >= pd.Timestamp("2006-01-02")]
    new = pd.concat([new, pd.Series(new.iloc[-1], index=days[days >= pd.Timestamp("2007-06-01")])])
    con = connect(":memory:")
    rows = [_fred_rows("fred:DTWEXM", old, 8), _fred_rows("fred:DTWEXBGS", new, 8)]
    write_observations(con, pd.concat(rows, ignore_index=True), datetime(2026, 1, 1, tzinfo=UTC))
    spec = _spec("big_tech__broad_dollar")
    grid = [date(1999, 6, 25), date(2006, 6, 30), date(2008, 6, 27)]
    values = weekly_values(con, spec, grid)
    assert values.notna().all()  # before 2006 from the old series; 2008 from the new one alone
    for d, got in zip(grid[:2], values.iloc[:2], strict=True):
        t = pd.Timestamp(d) - pd.Timedelta(days=8)
        s = old[old.index <= t]
        back = s[s.index <= s.index[-1] - pd.Timedelta(days=182)].iloc[-1]
        assert got == pytest.approx(s.iloc[-1] / back - 1.0)  # rescaling leaves changes as they are


def test_crack_spread_change_in_dollars_a_barrel() -> None:
    dates = pd.bdate_range("2000-01-03", periods=300)
    gas = pd.Series(1.0, index=dates)
    gas.iloc[-1] = 1.5
    ho = pd.Series(1.2, index=dates)
    oil = pd.Series(30.0, index=dates)
    out = cu.crack_321_change(gas, ho, oil, 365)
    assert out.iloc[:260].isna().all()
    # (2 x 1.5 + 1.2) / 3 x 42 - 30 against (2 x 1.0 + 1.2) / 3 x 42 - 30: 2 x 0.5 / 3 x 42 = 14
    assert out.iloc[-1] == pytest.approx(14.0)
    assert out.iloc[-2] == pytest.approx(0.0)
    ho.iloc[-1] = np.nan  # a missing price that day: no spread that day, not a stale one
    assert cu.crack_321_change(gas, ho, oil, 365).index[-1] == dates[-2]


def test_growth_turn_is_the_change_in_yearly_growth_of_the_average() -> None:
    x = _monthly([100.0] * 12 + [110.0] * 12 + [121.0] * 6 + [115.0] * 6)
    out = cu.growth_turn(x, avg_months=3, change_months=6)
    # month 30 (index 29): average 121 vs a year earlier 110 -> 10%; six months earlier
    # (index 23): 110 vs 100 -> 10%; no turn
    assert out.iloc[29] == pytest.approx(0.0)
    # index 35: average 115 vs 110 -> 4.5%; index 29 growth 10% -> turn of -5.45 points
    assert out.iloc[35] == pytest.approx(115 / 110 - 1 - 0.1)
    assert out.iloc[:20].isna().all()


def test_price_to_book_against_the_market() -> None:
    years = pd.DatetimeIndex(["1990-01-01", "1991-01-01"])
    cols = ["Food", "Oil", "Chips"]
    firms = pd.DataFrame(10.0, index=years, columns=cols)
    size = pd.DataFrame(
        {"Food": [10.0, 10.0], "Oil": [30.0, 30.0], "Chips": [60.0, 60.0]}, index=years
    )
    be_me = pd.DataFrame(
        {"Food": [0.5, 0.5], "Oil": [1.0, np.nan], "Chips": [0.25, 0.25]}, index=years
    )
    out = cu_ptb(firms, size, be_me, ("Food",))
    # 1990: ME 100/300/600, BE 50/300/150: market B/M 500/1000 = 0.5; Food 0.5 -> 1.0
    # 1991: Oil missing: market BE 50+150 over ME 700 = 2/7; Food 0.5 -> (2/7)/0.5
    assert out.tolist() == pytest.approx([1.0, (2 / 7) / 0.5])
    assert cu_ptb(firms, size, be_me, ("Chips",)).iloc[0] == pytest.approx(0.5 / 0.25)


def cu_ptb(*args: Any) -> pd.Series:
    return si.price_to_book_vs_market(*args)


def test_book_to_market_waits_for_july_while_prices_use_the_next_evening() -> None:
    frames: dict[str, pd.Series] = {}
    months = pd.date_range("1988-01-01", "1992-12-01", freq="MS")
    years = pd.date_range("1989-01-01", "1992-01-01", freq="YS")
    for i, ind in enumerate(FRENCH_49):
        frames[f"{si.FIRMS}:{ind}"] = pd.Series(10.0, index=months)
        frames[f"{si.SIZE}:{ind}"] = pd.Series(100.0 + i, index=months)
        frames[f"{si.BE_ME}:{ind}"] = pd.Series(0.5, index=years)
    frames[f"{si.BE_ME}:Food"] = pd.Series([0.5, 0.25, 0.25, 0.25], index=years)
    rows = []
    for k, v in frames.items():
        lag = 181 if k.startswith(si.BE_ME) else 75
        rows.append(_fred_rows(k, v, lag))
    con = connect(":memory:")
    write_observations(con, pd.concat(rows, ignore_index=True), datetime(2026, 1, 1, tzinfo=UTC))
    cfg = SectorConfig(id="staples", name="Staples", industries=("Food",), live="XLP",
                       experimental=False)  # fmt: skip
    june, july = (
        si.relative_value(con, cfg, date(1990, 6, 29)),
        si.relative_value(con, cfg, date(1990, 7, 2)),
    )
    assert june.index[-1] == pd.Timestamp("1989-01-01")  # 1990's BE/ME not public yet
    assert july.index[-1] == pd.Timestamp("1990-01-01")
    assert july.iloc[-1] > june.iloc[-1]  # Food's book halved: a premium to the market
