"""M7 simulation study, probability mapping, indicator histories from the store, M7 report."""

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from second_derivative.errors import DataError
from second_derivative.indicators.compute import history_as_of, input_refs, load_input
from second_derivative.indicators.registry import load_indicator, registry_ids
from second_derivative.indicators.schema import SeriesRef
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.validation import m7_report as rep
from second_derivative.validation import simulation_study as sim
from second_derivative.validation.cv import Split
from second_derivative.validation.mapping import fit_logit, out_of_fold
from second_derivative.validation.metrics import auc

# --- World building ---------------------------------------------------------------------------


def test_drop_labels_hand_values() -> None:
    # Close path in logs: a 10% drop arrives 3 weeks after week 0, never after week 4.
    logp = np.log(np.r_[100.0, 101, 95, 89, 100, 120, np.full(60, 121.0)])
    y = sim.drop_labels(logp, 6)
    # Week 0 (100): 89 is 11% down -> 1. Week 1 (101): 89/101 = -11.9% -> 1. Week 2 (95):
    # 89/95 = -6.3% -> 0. Week 3 onwards: no later close 10% lower.
    np.testing.assert_array_equal(y, [1, 1, 0, 0, 0, 0])
    # Exactly 10% counts (within rounding).
    np.testing.assert_array_equal(
        sim.drop_labels(np.log(np.r_[100.0, 90, np.full(60, 95)]), 1), [1]
    )
    # The window is weeks t+1 .. t+52: a drop in week 52 counts, one in week 53 does not.
    at52 = np.log(np.r_[100.0, np.full(51, 100.0), 89, np.full(10, 100.0)])
    at53 = np.log(np.r_[100.0, np.full(52, 100.0), 89, np.full(10, 100.0)])
    assert sim.drop_labels(at52, 1)[0] == 1
    assert sim.drop_labels(at53, 1)[0] == 0
    with pytest.raises(DataError, match="horizon"):
        sim.drop_labels(logp[:10], 6)


def test_near_high_hand_values() -> None:
    closes = np.r_[100.0, 104, 99, 98.7, 120, 114, 113.9]
    m = sim.near_high(np.log(closes), 7)
    # Within 5% of the running 52-week high (104 then 120): 99/104 = -4.8%, 98.7/104 = -5.1%,
    # 114/120 = -5.0% exactly (kept), 113.9/120 = -5.1%.
    np.testing.assert_array_equal(m, [True, True, True, False, True, True, False])
    # The high is over weeks t-52 .. t: a high 52 weeks back still counts, 53 back does not.
    path = np.log(np.r_[120.0, np.full(60, 100.0)])
    m = sim.near_high(path, 61)
    assert not m[52]
    assert m[53]


def test_ar1_and_regime_null_have_the_requested_persistence() -> None:
    rng = np.random.default_rng(1)
    x = sim.ar1(200_000, 0.95, rng)
    assert x.var() == pytest.approx(1.0, rel=0.05)
    assert np.corrcoef(x[:-1], x[1:])[0, 1] == pytest.approx(0.95, abs=0.005)
    r = sim.regime_null(200_000, 0.97, rng)
    # Two levels 2 apart plus unit noise: variance 1 + 1 = 2; lag-1 autocorrelation 0.97.
    assert r.var() == pytest.approx(2.0, rel=0.05)
    assert np.corrcoef(r[:-1], r[1:])[0, 1] == pytest.approx(0.97, abs=0.005)


def test_market_calibration_and_signal() -> None:
    rng = np.random.default_rng(2)
    n = 30_000
    lp = sim.market(np.zeros(n + 52), 0.0, rng)
    r = np.diff(lp)
    # Unrelated market: drift about 7.5% a year, label base rate in the calibrated range.
    assert 52 * r.mean() == pytest.approx(0.073, abs=0.02)
    assert 0.25 < sim.drop_labels(lp, n).mean() < 0.38
    # A signal raises the chance of a drop when high: its true AUC is well above 0.5, and the
    # same indicator against an unrelated market is not.
    assert sim.true_auc(0.5, 0.97, 20_000, rng) > 0.60
    x = sim.ar1(n + 52, 0.97, rng)
    y = sim.drop_labels(sim.market(np.zeros(n + 52), 0.0, rng), n)
    assert abs(auc(y, x[:n]) - 0.5) < 0.05


def test_market_signal_scales_volatility_without_exploding() -> None:
    # A signal held at +3 scales volatility by exp(0.35 * 0.8 * 3) = 2.32 and lowers drift by
    # 0.006 a week. It must not feed back into the GARCH variance: with feedback, the variance
    # recursion's persistence is 0.10 * 2.32**2 + 0.85 > 1 and the world explodes.
    rng = np.random.default_rng(5)
    n = 20_000
    r = np.diff(sim.market(np.full(n, 3.0), 0.8, rng))
    assert np.isfinite(r).all()
    expected_sd = sim.VOL / np.sqrt(52) * np.exp(0.35 * 0.8 * 3)
    assert r[1:].std() == pytest.approx(expected_sd, rel=0.1)
    assert r[1:].mean() == pytest.approx(sim.DRIFT - 0.0025 * 0.8 * 3, abs=0.002)


def test_count_events_counts_ten_percent_legs_by_peak() -> None:
    # Up to 100, down to 85 (leg 1, peak week 2), up to 110, down to 95 (leg 2, peak week 6).
    closes = np.r_[90.0, 95, 100, 92, 85, 100, 110, 100, 95, 105, 120]
    lp = np.log(closes)
    assert sim.count_events(lp, 0, 11) == 2
    assert sim.count_events(lp, 0, 5) == 1
    assert sim.count_events(lp, 5, 11) == 1
    # Counted by peak (week 2), not trough (week 4).
    assert sim.count_events(lp, 0, 4) == 1
    assert sim.count_events(lp, 3, 5) == 0


SMALL = sim.Settings(n_disc=520, n_rep=260, surrogates=19, boot_reps=20, true_auc_weeks=2_000)


def test_simulate_run_is_seeded_and_complete() -> None:
    a = sim.simulate_run("signal", 0.97, 0.5, 7, SMALL)
    b = sim.simulate_run("signal", 0.97, 0.5, 7, SMALL)
    assert a == b
    assert a.true_auc > 0.5
    assert 0 < a.p_m3 <= 1
    assert 0 < a.p_m3_rep <= 1
    assert 0 <= a.raw_score <= 100
    assert a.auc_lo_block <= a.auc_hi_block
    assert a.auc_lo_ep <= a.auc_hi_ep
    null = sim.simulate_run("regime", 0.95, 0.0, 7, SMALL)
    assert null.true_auc == 0.5
    assert null.kind == "regime"


def test_plan_jobs_is_reproducible_and_draws_real_persistence() -> None:
    phis = [0.9, 0.95, 0.99]
    jobs = sim.plan_jobs(phis, 5, 3, (0.3, 0.8), 2, seed=11)
    assert [j.kind for j in jobs].count("ar1") == 5
    assert [j.kind for j in jobs].count("regime") == 3
    assert sorted(j.strength for j in jobs if j.kind == "signal") == [0.3, 0.3, 0.8, 0.8]
    assert {j.phi for j in jobs} <= set(phis)
    assert len({j.seed for j in jobs}) == len(jobs)
    assert jobs == sim.plan_jobs(phis, 5, 3, (0.3, 0.8), 2, seed=11)


def test_run_study_in_parallel_matches_serial() -> None:
    jobs = sim.plan_jobs([0.95], 2, 0, (0.5,), 1, seed=3)
    out = sim.run_study(jobs, SMALL, workers=2)
    assert len(out) == 3
    serial = sim.simulate_run(jobs[0].kind, jobs[0].phi, jobs[0].strength, jobs[0].seed, SMALL)
    assert out.iloc[0].p_m3 == serial.p_m3
    assert out.iloc[0].raw_score == serial.raw_score


# --- Baskets ------------------------------------------------------------------------------------


def _runs(n_null: int, n_sig: int, null_p: float, sig_p: float, null_raw: float) -> pd.DataFrame:
    rows = [{"kind": "ar1", "p_m3": null_p, "raw_score": null_raw}] * n_null
    rows += [{"kind": "signal", "p_m3": sig_p, "raw_score": 80.0}] * n_sig
    return pd.DataFrame(rows)


def test_baskets_hand_cases() -> None:
    rng = np.random.default_rng(0)
    tiers = {"A": 50, "C": 20}
    # Nulls never significant, signals always (p = 1e-6): no false discoveries, full power.
    clean = sim.compose_baskets(_runs(10, 10, 0.5, 1e-6, 10.0), tiers, 0.2, 30.0, 20, rng)
    assert (clean.fdr, clean.any_false, clean.power, clean.null_grade_c) == (0.0, 0.0, 1.0, 0.0)
    # Nulls as significant as signals: every basket has false discoveries, FDR = null share.
    dirty = sim.compose_baskets(_runs(10, 10, 1e-6, 1e-6, 40.0), tiers, 0.2, 30.0, 20, rng)
    assert dirty.fdr == pytest.approx(0.8)
    assert dirty.any_false == 1.0
    # ...and those nulls reach grade C (raw 40 >= 25 and >= noise line 30) unless the noise
    # line is above them.
    assert dirty.null_grade_c == 1.0
    high_noise = sim.compose_baskets(_runs(10, 10, 1e-6, 1e-6, 40.0), tiers, 0.2, 45.0, 5, rng)
    assert high_noise.null_grade_c == 0.0
    # p = 0.003 passes tier A's hurdle (0.0062) but not tier C's (0.00023).
    a_only = sim.compose_baskets(_runs(10, 10, 0.5, 0.003, 10.0), tiers, 0.2, 30.0, 5, rng)
    assert a_only.power == pytest.approx(10 / 14)  # 10 of A's signals, none of C's 4
    # Benjamini-Hochberg applies: one signal at p = 0.003 among 50 tests has q = 0.15 > 0.10,
    # so it fails tier A's hurdle although p alone would pass.
    lone = sim.compose_baskets(_runs(10, 10, 0.5, 0.003, 10.0), {"A": 50}, 0.02, 30.0, 5, rng)
    assert lone.power == 0.0


# --- Probability mapping -----------------------------------------------------------------------


def test_fit_logit_matches_statsmodels_and_never_flips_the_sign() -> None:
    import statsmodels.api as sm

    rng = np.random.default_rng(4)
    x = rng.normal(size=2_000)
    y = (rng.random(2_000) < 1 / (1 + np.exp(-(-0.5 + 0.8 * x)))).astype(float)
    ref = sm.Logit(y, sm.add_constant(x)).fit(disp=0).params
    fit = fit_logit(x, y)
    assert fit.intercept == pytest.approx(ref[0], rel=1e-6)
    assert fit.slope == pytest.approx(ref[1], rel=1e-6)
    # Wrong-way relationship: the slope stays at 0 and the forecast is the base rate.
    down = fit_logit(-x, y)
    assert down.slope == 0.0
    np.testing.assert_allclose(down.predict([-3.0, 3.0]), y.mean())
    with pytest.raises(DataError, match="both"):
        fit_logit(x, np.ones_like(x))
    with pytest.raises(DataError, match="separated"):
        fit_logit([0.0, 1, 2, 3], [0.0, 0, 1, 1])


def test_out_of_fold_uses_training_rows_only() -> None:
    x = np.array([0.0, 1, 2, 3, 4, 5, 6, 7])
    y = np.array([0.0, 1, 0, 0, 1, 0, 1, 1])
    splits = [
        Split("a", np.array([4, 5, 6, 7]), np.array([0, 1])),
        Split("b", np.array([0, 1, 2, 3]), np.array([6, 7])),
        Split("c", np.array([2, 3, 4, 5]), np.array([0])),
    ]
    oof = out_of_fold(x, y, splits)
    np.testing.assert_array_equal(oof.rows, [0, 1, 6, 7])
    # Row 0 is tested by splits a (training rate 3/4) and c (1/4); rows 6-7 by b (1/4).
    np.testing.assert_allclose(oof.base, [(0.75 + 0.25) / 2, 0.75, 0.25, 0.25])
    fa = fit_logit(x[4:], y[4:])
    fc = fit_logit(x[2:6], y[2:6])
    assert oof.prob[0] == pytest.approx((fa.predict([0.0])[0] + fc.predict([0.0])[0]) / 2)


# --- Indicator history from the store -----------------------------------------------------------


def _row(series: str, period: str, available: str, value: float) -> dict[str, object]:
    return {
        "series_id": series, "period_date": pd.Timestamp(period),
        "available_at": pd.Timestamp(available, tz="America/New_York"), "value": value,
        "vintage": pd.NaT, "source": "test",
    }  # fmt: skip


def test_history_as_of_reads_only_what_was_published() -> None:
    con = connect(":memory:")
    spec = load_indicator(Path("config/indicators/baa_spread.yaml"), registry_ids())
    assert [r.series for r in input_refs(spec)] == ["BAA", "GS10"]
    months = pd.date_range("1990-01-01", periods=14, freq="MS")
    rows = []
    for i, m in enumerate(months):
        pub = (m + pd.DateOffset(months=1)).strftime("%Y-%m-%d 09:00")
        rows.append(_row("fred:BAA", str(m.date()), pub, 10.0 + i))
        rows.append(_row("fred:GS10", str(m.date()), pub, 8.0))
    # A revision of 1990-07 BAA published in 1991.
    rows.append(_row("fred:BAA", "1990-07-01", "1991-03-01 09:00", 99.0))
    write_observations(con, pd.DataFrame(rows), datetime(2026, 1, 1, tzinfo=UTC))
    h = history_as_of(con, spec, date(1990, 12, 31))
    # Spread 2 + i. The 182-day change looks back to the last period on or before t - 182
    # days: 7 months for August (Aug 1 - 182 days = Jan 31), 6 after. Known on 1990-12-31:
    # periods to November, and the July value unrevised.
    assert h.index[-1] == pd.Timestamp("1990-11-01")
    np.testing.assert_allclose(h.to_numpy(), [7.0, 6.0, 6.0, 6.0])
    later = history_as_of(con, spec, date(1991, 12, 31))
    # January 1991 looks back to July 1990, now revised to 99.
    assert later.loc["1991-01-01"] == pytest.approx((10 + 12 - 8) - (99 - 8))
    assert h.loc["1990-11-01"] == later.loc["1990-11-01"]


def test_load_input_builds_panels_and_fails_loudly() -> None:
    con = connect(":memory:")
    rows = [
        _row("french:49_Industry_Portfolios:Agric", "1990-01-31", "1990-02-05 09:00", 1.0),
        _row("french:49_Industry_Portfolios:Food", "1990-01-31", "1990-02-05 09:00", 2.0),
    ]
    write_observations(con, pd.DataFrame(rows), datetime(2026, 1, 1, tzinfo=UTC))
    panel = load_input(
        con, SeriesRef(provider="french", series="49_Industry_Portfolios:*"), date(1990, 3, 1)
    )
    assert isinstance(panel, pd.DataFrame)
    assert list(panel.columns) == ["Agric", "Food"]
    with pytest.raises(DataError, match="no data"):
        load_input(con, SeriesRef(provider="fred", series="BAA"), date(1990, 3, 1))
    with pytest.raises(DataError, match="not ingested"):
        load_input(con, SeriesRef(provider="aaii", series="bearish"), date(1990, 3, 1))


# --- Report ---------------------------------------------------------------------------------------


def _fake_runs(null_p: float) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows: list[dict[str, object]] = []
    for kind, n in (("ar1", 400), ("regime", 100), ("signal", 100)):
        for _ in range(n):
            sig = kind == "signal"
            even = ((len(rows) % n) + 0.5) / n  # evenly spread p-values
            rows.append({
                "kind": kind, "phi": float(rng.uniform(0.85, 0.999)), "strength": 0.5 * sig,
                "true_auc": 0.7 if sig else 0.5, "n_events_disc": 15, "n_events_rep": 7,
                "base_rate_disc": 0.3, "auc_disc": 0.5,
                "p_m3": 1e-5 if sig else even if null_p < 0 else null_p,
                "p_m2": float(rng.random()), "auc_rep": 0.5, "p_m3_rep": 0.5, "auc10": 0.5,
                "bss10": 0.0, "j10": 0.0, "stability": 0.5, "auc_lo_block": 0.4,
                "auc_hi_block": 0.8, "auc_lo_ep": 0.45, "auc_hi_ep": 0.75,
                "raw_score": float(rng.uniform(0, 30)),
            })  # fmt: skip
    return pd.DataFrame(rows)


def test_verdict_flags_oversized_tests() -> None:
    good = _fake_runs(-1.0)  # uniform null p
    assert rep.verdict(good, []).size_ok
    bad = _fake_runs(0.001)  # every null "significant"
    assert not rep.verdict(bad, []).size_ok
    fdr_bad = sim.BasketResult(0.1, 0.2, 0.5, 0.8, 0.0)
    assert not rep.verdict(good, [fdr_bad]).fdr_ok
    assert not rep.verdict(good, [sim.BasketResult(0.0, 0.0, 0.0, float("nan"), 0.06)]).grade_c_ok


def test_report_renders_every_section() -> None:
    real = rep.RealInputs({"cape": 0.999, "vrp": 0.7}, {"vix_term": "no data"},
                          {"discovery": 18, "replication": 5},
                          {"discovery": 0.42, "replication": 0.15})  # fmt: skip
    runs = _fake_runs(-1.0)
    baskets = [sim.BasketResult(0.1, 0.03, 0.2, 0.6, 0.001)]
    text = rep.build_report(
        real, runs, 2, baskets, {"A": 10}, sim.Settings(), 1, datetime(2026, 11, 19)
    )
    for heading in ("## Verdict", "## Real inputs", "## Test size", "## Power",
                    "## Bootstrap coverage", "noise line", "## Baskets", "## Limits"):  # fmt: skip
        assert heading in text
    assert "| `cape` | 0.9990 |" in text
    assert "frozen as §10b.10" in text
    assert "2 dropped" in text


def test_small_study_holds_size_coverage_and_fdr() -> None:
    # spec/10 §10b.8: a small M7 run in CI checks that test size, bootstrap coverage and the
    # realised FDR stay within tolerance, so a change to the machinery that breaks them fails
    # here before anyone reruns the full study.
    settings = sim.Settings(n_disc=520, n_rep=260, surrogates=49, boot_reps=50,
                            true_auc_weeks=2_000)  # fmt: skip
    jobs = sim.plan_jobs([0.9, 0.97, 0.99], 60, 20, (0.8,), 20, seed=4)
    runs = sim.run_study(jobs, settings, workers=2)
    nulls = runs[runs.kind != "signal"]
    sigs = runs[runs.kind == "signal"]
    # Size: rejections at 10% no more than a 1% binomial test of the nominal rate allows.
    k = int(np.sum(nulls.p_m3 <= 0.10))
    assert k <= stats.binom.ppf(0.99, len(nulls), 0.10)
    # Coverage: the wider interval's lower bound stays at or below the true AUC (0.5).
    wide_is_block = (nulls.auc_hi_block - nulls.auc_lo_block) >= (nulls.auc_hi_ep - nulls.auc_lo_ep)
    lo = np.where(wide_is_block, nulls.auc_lo_block, nulls.auc_lo_ep)
    assert np.mean(lo <= 0.5) >= 0.90
    # Signals are detected more often than nulls, and the baskets keep the FDR and grade C.
    assert sigs.p_m3.median() < nulls.p_m3.median()
    rng = np.random.default_rng(0)
    baskets = [
        sim.compose_baskets(runs, {"A": 40, "C": 10}, share, 25.0, 200, rng) for share in (0.0, 0.2)
    ]
    assert rep.verdict(runs, baskets).fdr_ok
    assert rep.verdict(runs, baskets).grade_c_ok
