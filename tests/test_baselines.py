"""§10 baselines (phase 1 step 9): Diebold-Mariano, week-by-week values, walk-forward, cards."""

from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from second_derivative.backtest import baselines as bl
from second_derivative.backtest.baselines_report import build_report
from second_derivative.backtest.window import DRY_RUN, TRAINING, Window
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.compute import history_as_of, weekly_values
from second_derivative.indicators.registry import load_indicator, load_indicators, registry_ids
from second_derivative.indicators.schema import Custom, Level
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.validation.tests import diebold_mariano

# --- Diebold-Mariano ---------------------------------------------------------------------------


def test_dm_at_horizon_one_is_the_paired_t_test() -> None:
    # With h = 1 the HLN factor is sqrt((n - 1) / n), which turns the DM statistic (population
    # variance) into the one-sample t statistic of the loss differences (sample variance).
    rng = np.random.default_rng(0)
    a, b = rng.random(40), rng.random(40) + 0.1
    dm = diebold_mariano(a, b, 1)
    t = stats.ttest_1samp(a - b, 0.0)
    assert dm.stat == pytest.approx(t.statistic, rel=1e-12)
    assert dm.p_a_better == pytest.approx(stats.t.cdf(t.statistic, 39), rel=1e-12)
    assert dm.mean_diff == pytest.approx(np.mean(a - b))


def test_dm_hand_value_with_overlap() -> None:
    # h = 3: autocovariances to lag 2 with Bartlett weights 2/3 and 1/3, HLN factor
    # sqrt((n + 1 - 2h + h(h - 1)/n) / n), Student t with n - 1 degrees of freedom.
    a = np.array([0.2, 0.5, 0.1, 0.9, 0.4, 0.3, 0.8, 0.6, 0.7, 0.2])
    b = np.full(10, 0.6)
    d = a - b
    n, h = 10, 3
    e = d - d.mean()
    g = [sum(e[t] * e[t - k] for t in range(k, n)) / n for k in range(3)]
    var = g[0] + 2 * (2 / 3) * g[1] + 2 * (1 / 3) * g[2]
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm = diebold_mariano(a, b, h)
    assert dm.stat == pytest.approx(stat, rel=1e-12)
    assert dm.p_a_better == pytest.approx(stats.t.cdf(stat, n - 1), rel=1e-12)


def test_dm_is_antisymmetric_and_detects_a_better_forecast() -> None:
    rng = np.random.default_rng(1)
    noise = rng.normal(size=600)
    a = 0.5 + 0.1 * noise  # always 0.2 lower loss than b, plus shared noise and a little own
    b = a + 0.2 + 0.05 * rng.normal(size=600)
    ab, ba = diebold_mariano(a, b, 52), diebold_mariano(b, a, 52)
    assert ab.stat == pytest.approx(-ba.stat)
    assert ab.p_a_better + ba.p_a_better == pytest.approx(1.0)
    assert ab.p_a_better < 1e-6


def test_dm_rejects_bad_input() -> None:
    a = np.ones(20)
    with pytest.raises(DataError, match="equal length"):
        diebold_mariano(a, np.ones(19), 1)
    with pytest.raises(DataError, match="NaN"):
        diebold_mariano(np.r_[a[:-1], np.nan], a, 1)
    with pytest.raises(DataError, match="horizon"):
        diebold_mariano(a, a + 1, 0)
    with pytest.raises(DataError, match="too few"):
        diebold_mariano(a, a + 1, 10)
    with pytest.raises(DataError, match="does not vary"):
        diebold_mariano(a, a + 1, 1)


# --- Week-by-week values -----------------------------------------------------------------------


def _row(series: str, period: str, available: str, value: float) -> dict[str, object]:
    return {
        "series_id": series, "period_date": pd.Timestamp(period),
        "available_at": pd.Timestamp(available, tz="America/New_York"), "value": value,
        "vintage": pd.NaT, "source": "test",
    }  # fmt: skip


def _curve_store(extra: list[dict[str, object]] | None = None) -> duckdb.DuckDBPyConnection:
    con = connect(":memory:")
    rows = []
    for i, m in enumerate(pd.date_range("1990-01-01", periods=12, freq="MS")):
        pub = (m + pd.DateOffset(months=1, days=4)).strftime("%Y-%m-%d 09:00")
        rows.append(_row("fred:GS10", str(m.date()), pub, 8.0 + i))
        rows.append(_row("fred:TB3MS", str(m.date()), pub, 7.0))
    write_observations(con, pd.DataFrame(rows + (extra or [])), datetime(2026, 1, 1, tzinfo=UTC))
    return con


def test_weekly_values_use_only_what_was_published_that_week() -> None:
    spec = load_indicator(Path("config/indicators/curve_10y3m.yaml"), registry_ids())
    # June 1990 (spread 1 + 5 = 6) is first published 1990-07-05, then revised to 50 on
    # 1990-07-20.
    con = _curve_store([_row("fred:GS10", "1990-06-01", "1990-07-20 09:00", 57.0)])
    g = weekly_grid(date(1990, 1, 1), date(1991, 6, 30))
    w = weekly_values(con, spec, g)
    assert np.isnan(w.loc["1990-02-02"])  # January is published on 1990-02-05
    assert w.loc["1990-02-09"] == pytest.approx(1.0)
    assert w.loc["1990-07-13"] == pytest.approx(6.0)  # June as first published
    assert w.loc["1990-07-27"] == pytest.approx(50.0)  # the revision, once it is public
    # December is published 1991-01-05; 93 days of staleness allowed, then nothing.
    assert w.loc["1991-04-05"] == pytest.approx(12.0)
    assert np.isnan(w.loc["1991-04-12"])
    # Truncating the store after a date never changes a value up to that date.
    early = _curve_store()
    w2 = weekly_values(early, spec, g)
    pd.testing.assert_series_equal(w[:"1990-07-13"], w2[:"1990-07-13"])


def test_weekly_values_fail_loudly_when_nothing_is_ever_known() -> None:
    spec = load_indicator(Path("config/indicators/curve_10y3m.yaml"), registry_ids())
    with pytest.raises(DataError, match="no value on any grid date"):
        weekly_values(_curve_store(), spec, weekly_grid(date(1980, 1, 1), date(1980, 12, 31)))


def test_second_input_may_start_later_but_the_source_may_not() -> None:
    # vol_touch_prob uses realised volatility before VIX exists (1990): an empty VIX input is
    # allowed; an empty price history is not.
    spec = load_indicator(Path("config/indicators/vol_touch_prob.yaml"), registry_ids())
    con = connect(":memory:")
    days = pd.bdate_range("1980-01-01", periods=400)
    prices = 100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.01, 400)))
    rows = [
        _row("yahoo:^GSPC:close", str(d.date()), f"{d.date()} 17:00", float(v))
        for d, v in zip(days, prices, strict=True)
    ]
    write_observations(con, pd.DataFrame(rows), datetime(2026, 1, 1, tzinfo=UTC))
    h = history_as_of(con, spec, date(1981, 6, 30))
    assert 0.0 < h.iloc[-1] < 1.0
    with pytest.raises(DataError, match="no data as of"):
        history_as_of(con, spec, date(1979, 12, 31))


# --- Baseline definitions ----------------------------------------------------------------------


def test_feature_specs_derive_the_variants_without_touching_the_originals() -> None:
    specs = load_indicators()
    out = bl.feature_specs(specs)
    assert set(out) == {
        "vol_touch_prob", "vol_touch_prob_20", "spx_drawdown", "spx_trend", "curve_10y3m",
        "baa_spread_level",
    }  # fmt: skip
    t20, t10 = out["vol_touch_prob_20"].transform, specs["vol_touch_prob"].transform
    assert isinstance(t20, Custom)
    assert isinstance(t10, Custom)
    assert t20.params["depth"] == 0.20
    assert t10.params["depth"] == 0.10
    baa = out["baa_spread_level"]
    assert isinstance(baa.transform, Level)
    assert baa.source.minus is not None
    assert baa.source.minus.series == "GS10"
    assert specs["baa_spread"].transform.type == "change"
    # Every target has the base rate; volatility only exists for the drawdown targets.
    for t in bl.TARGETS:
        assert "base_rate" in [b.id for b in bl.BASELINES if t in b.features]


def test_model_input_forms_and_signs() -> None:
    b = {x.id: x for x in bl.BASELINES}
    raw = pd.Series([-0.06, -0.05, -0.049, np.nan])
    # Flag at the threshold counts (5% below the high is "5%+ below").
    np.testing.assert_array_equal(
        bl.model_input(b["drawdown_state"], raw, 4), [1.0, 1.0, 0.0, np.nan]
    )
    curve = pd.Series([2.0, -1.0])
    np.testing.assert_array_equal(bl.model_input(b["yield_curve"], curve, 2), [-2.0, 1.0])
    p = pd.Series([0.5, 0.8, 0.0])
    x = bl.model_input(b["vol_only"], p, 3)
    assert x[0] == pytest.approx(0.0)
    assert x[1] == pytest.approx(np.log(4.0))
    assert np.isfinite(x[2])  # clipped, not -inf
    np.testing.assert_array_equal(bl.model_input(b["base_rate"], None, 3), np.zeros(3))
    with pytest.raises(DataError, match="feature missing"):
        bl.model_input(b["vol_only"], None, 3)


# --- Walk-forward ------------------------------------------------------------------------------


def _weekly(start: str, end: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(weekly_grid(date.fromisoformat(start), date.fromisoformat(end)))


def test_walk_forward_never_trains_on_an_open_label_window() -> None:
    dates = _weekly("1955-01-01", "1980-12-31")
    rng = np.random.default_rng(3)
    x = rng.normal(size=len(dates))
    y = (x + rng.normal(size=len(dates)) > 0.5).astype(float)
    wf = bl.walk_forward(x, y, dates)
    assert np.isnan(wf.prob[dates.year < bl.FIRST_TEST_YEAR]).all()
    assert not np.isnan(wf.prob[dates.year >= bl.FIRST_TEST_YEAR]).any()
    assert wf.years == 11
    assert wf.years_with_slope == 11
    # Rewrite every label from 1971 on. The 1972 fit may only use weeks whose 12-month window
    # closed (plus a 4-week embargo) before 1972-01-01, so 1970-1972 must not move.
    y2 = y.copy()
    y2[dates >= pd.Timestamp("1971-01-01")] = 1.0 - y2[dates >= pd.Timestamp("1971-01-01")]
    wf2 = bl.walk_forward(x, y2, dates)
    keep = dates.year <= 1972
    np.testing.assert_array_equal(wf.prob[keep], wf2.prob[keep])
    assert not np.allclose(wf.prob[dates.year == 1973], wf2.prob[dates.year == 1973])


def test_walk_forward_falls_back_to_the_base_rate_on_the_wrong_sign() -> None:
    dates = _weekly("1955-01-01", "1975-12-31")
    rng = np.random.default_rng(4)
    x = rng.normal(size=len(dates))
    y = (-x + rng.normal(size=len(dates)) > 0.5).astype(float)
    wf = bl.walk_forward(x, y, dates)
    const = bl.walk_forward(np.zeros(len(dates)), y, dates)
    assert wf.years_with_slope == 0
    np.testing.assert_allclose(wf.prob, const.prob)


# --- Study and report --------------------------------------------------------------------------


def _synthetic_study(window: Window = TRAINING, gap: tuple[str, str] | None = None) -> bl.Study:
    dates = pd.DatetimeIndex(bl.grid())
    n = len(dates)
    rng = np.random.default_rng(5)

    def ar(phi: float) -> np.ndarray:
        e = rng.normal(size=n)
        out = np.empty(n)
        out[0] = e[0]
        for t in range(1, n):
            out[t] = phi * out[t - 1] + np.sqrt(1 - phi**2) * e[t]
        return out

    curve = ar(0.98)
    risk = ar(0.98)
    labels = pd.DataFrame(
        {
            "correction_risk": (risk + 0.8 * rng.normal(size=n) > 0.5).astype(float),
            "bear_risk": (risk + 0.8 * rng.normal(size=n) > 1.4).astype(float),
            "recession_risk": (-curve + 0.5 * rng.normal(size=n) > 1.2).astype(float),
        },
        index=dates,
    )
    # Volatility falls when risk rises (the sign-constrained fit must refuse it).
    vol = 1 / (1 + np.exp(risk))
    features = pd.DataFrame(
        {
            "vol_touch_prob": vol, "vol_touch_prob_20": vol / 3,
            "spx_drawdown": -0.05 * np.abs(ar(0.95)), "spx_trend": 0.05 * ar(0.95),
            "baa_spread_level": 1.5 + 0.5 * risk, "curve_10y3m": curve,
        },
        index=dates,
    )  # fmt: skip
    if gap is not None:
        features.loc[gap[0] : gap[1], "baa_spread_level"] = np.nan
    return bl.run_study(features, labels, np.random.default_rng(6), boot_reps=20, window=window)


def test_study_on_the_dry_run_window_scores_one_frozen_fit_on_its_own_sample() -> None:
    study = _synthetic_study(DRY_RUN)
    assert {c.sample for c in study.cards} == {"dry run 1975-1999"}
    dates = pd.DatetimeIndex(bl.grid())
    assert {c.weeks for c in study.cards} == {int((dates.year >= 1975).sum())}
    assert {c.years_with_slope for c in study.cards} <= {"", "0/1", "1/1"}
    fitted = [c for c in study.probs.columns if "_stated" not in c]  # stated: raw, not fitted
    assert study.probs.loc[dates.year < 1975, fitted].isna().all().all()


def test_study_scores_every_baseline_and_finds_the_known_signals() -> None:
    st = _synthetic_study()
    # Correction and Bear: 5 fitted baselines + volatility as stated; Recession: 2. x 3 samples.
    assert len(st.cards) == (6 + 6 + 2) * 3
    tr = {(c.baseline, c.target): c for c in st.cards if c.sample == "training 1970-1999"}
    curve = tr[("yield_curve", "recession_risk")]
    assert curve.dm_p_vs_base < 0.01
    assert curve.bss > 0.05
    assert curve.years_with_slope == "30/30"
    baa = tr[("baa_spread_level", "correction_risk")]
    assert baa.dm_p_vs_base < 0.05
    assert baa.dm_p_vs_vol < 0.05
    # The wrong-signed volatility feature is the base rate, so there is nothing to test.
    vol = tr[("vol_only", "correction_risk")]
    assert vol.years_with_slope == "0/30"
    assert vol.log_loss == pytest.approx(tr[("base_rate", "correction_risk")].log_loss)
    assert np.isnan(tr[("base_rate", "correction_risk")].dm_p_vs_vol)
    assert tr[("base_rate", "correction_risk")].bss == pytest.approx(0.0)
    # Flag baselines carry warning quality; others do not.
    assert 0 <= tr[("ma200_rule", "bear_risk")].hit_rate <= 1
    assert np.isnan(curve.hit_rate)
    for c in st.cards:
        assert c.auc_ci[0] <= c.auc_ci[1]
        assert c.weeks > 0


def test_the_baa_baseline_states_the_base_rate_on_weeks_without_a_yield() -> None:
    whole, st = _synthetic_study(DRY_RUN), _synthetic_study(DRY_RUN, ("1985-01-01", "1985-03-01"))
    weeks = st.probs.loc["1985-01-01":"1985-03-01"].index
    assert len(weeks) == 9
    assert whole.filled == {}
    for t in ("correction_risk", "bear_risk"):
        key = f"baa_spread_level:{t}"
        assert st.filled[key] == 9
        base = st.probs[f"base_rate:{t}"]
        np.testing.assert_array_equal(st.probs.loc[weeks, key], base.loc[weeks])
        assert not np.allclose(whole.probs.loc[weeks, key], base.loc[weeks])
    # Nothing else moves: the other weeks (one frozen fit, before the gap), the other forecasts.
    pd.testing.assert_frame_equal(whole.probs.drop(weeks), st.probs.drop(weeks))
    others = [c for c in map(str, st.probs.columns) if not c.startswith("baa")]
    pd.testing.assert_frame_equal(whole.probs[others], st.probs[others])
    # A gap before the scored years is not a forecast.
    early = _synthetic_study(DRY_RUN, ("1955-01-01", "1955-03-01"))
    assert early.filled == {}
    assert early.probs["baa_spread_level:bear_risk"].loc["1955"].isna().all()


def test_study_refuses_a_feature_missing_on_scored_weeks() -> None:
    dates = pd.DatetimeIndex(bl.grid())
    n = len(dates)
    rng = np.random.default_rng(7)
    labels = pd.DataFrame({t: (rng.random(n) < 0.3).astype(float) for t in bl.TARGETS}, index=dates)
    cols = ["vol_touch_prob", "vol_touch_prob_20", "spx_drawdown", "spx_trend",
            "baa_spread_level", "curve_10y3m"]  # fmt: skip
    features = pd.DataFrame({c: rng.random(n) for c in cols}, index=dates)
    features.loc["1985-01-01":"1985-03-01", "curve_10y3m"] = np.nan
    with pytest.raises(DataError, match="no probability"):
        bl.run_study(features, labels, rng, boot_reps=5)


def test_report_renders_every_section() -> None:
    text = build_report(_synthetic_study(), datetime(2026, 11, 20, tzinfo=UTC), "snap")
    for heading in ("## The bar to beat", "## Correction Risk", "## Bear Risk",
                    "## Recession Risk", "## Limits"):  # fmt: skip
        assert heading in text
    assert "nan" not in text.lower().replace("n/a", "")
    assert "Volatility only, as stated" in text
