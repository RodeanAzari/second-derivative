"""International labels and the pooled-discovery M7 study (spec/10 §10c.3, §10c.5)."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from second_derivative.backtest.labels import market_label, market_threshold
from second_derivative.errors import DataError
from second_derivative.validation import m7_pooled_report as prep
from second_derivative.validation import pooled_study as ps
from second_derivative.validation import simulation_study as sim
from second_derivative.validation.metrics import auc

# --- International labels ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [
        (1.0, 0.10),  # as volatile as the US: the US threshold
        (1.5, 0.15),
        (1.24, 0.10),  # 12.4% rounds to 10%
        (1.25, 0.15),  # 12.5%: halves round up
        (0.5, 0.10),  # 5% would be below the floor
        (2.6, 0.25),
        (2.74, 0.25),
        (2.75, 0.30),
    ],
)
def test_market_threshold_rounds_to_five_points_with_a_floor(ratio: float, expected: float) -> None:
    assert market_threshold(0.12 * ratio, 0.12) == pytest.approx(expected)


def test_market_threshold_rejects_bad_volatility() -> None:
    with pytest.raises(DataError, match="positive"):
        market_threshold(0.0, 0.12)


def test_market_label_counts_drops_over_the_next_twelve_months() -> None:
    idx = pd.date_range("1990-01-01", periods=26, freq="MS")
    levels = pd.Series(100.0, index=idx)
    levels.iloc[3] = 90.0  # exactly 10% below 100: counts
    levels.iloc[20] = 85.0
    lab = market_label(levels, 0.10)
    # Month 0 sees month 3 (within 12 months); month 3 itself does not look back.
    assert lab.iloc[0] == 1.0
    assert lab.iloc[2] == 1.0
    assert lab.iloc[3] == 0.0  # from 90, the next year's lowest is 100
    # Month 7's window (8-19) misses month 20; month 8's (9-20) reaches it.
    assert lab.iloc[7] == 0.0
    assert lab.iloc[8] == 1.0
    # The last 12 months have an open window.
    assert lab.iloc[-12:].isna().all()
    assert lab.iloc[: 26 - 12].notna().all()
    # A 15% threshold misses the 10% drop.
    assert market_label(levels, 0.15).iloc[0] == 0.0
    with pytest.raises(DataError, match="fraction"):
        market_label(levels, 10.0)


# --- Synthetic pools ---------------------------------------------------------------------------


def test_indicators_have_the_persistence_and_cross_correlation_asked() -> None:
    rng = np.random.default_rng(0)
    x = ps.indicators("ar1", 100_000, 3, 0.9, 0.6, rng)
    for j in range(3):
        assert np.corrcoef(x[:-1, j], x[1:, j])[0, 1] == pytest.approx(0.9, abs=0.01)
        assert x[:, j].var() == pytest.approx(1.0, rel=0.05)
    assert np.corrcoef(x[:, 0], x[:, 1])[0, 1] == pytest.approx(0.6, abs=0.03)
    # Regime nulls add one shared 0/2 level: same persistence, more cross-correlation.
    r = ps.indicators("regime", 100_000, 2, 0.95, 0.3, rng)
    assert np.corrcoef(r[:-1, 0], r[1:, 0])[0, 1] == pytest.approx(0.95, abs=0.01)
    assert np.corrcoef(r[:, 0], r[:, 1])[0, 1] > 0.6


def test_markets_share_shocks_and_signals_move_only_their_own_market() -> None:
    rng = np.random.default_rng(1)
    n = 60_000
    vols = np.array([0.15, 0.30])
    lp = ps.markets(np.zeros((n, 2)), 0.0, vols, 0.65, rng)
    r = np.diff(lp, axis=0)
    assert np.corrcoef(r[:, 0], r[:, 1])[0, 1] == pytest.approx(0.65, abs=0.03)
    np.testing.assert_allclose(r.std(axis=0) * np.sqrt(52), vols, rtol=0.1)
    # Market 0's indicator held at +2 scales market 0's volatility by exp(0.35 * 0.8 * 2).
    x = np.zeros((n, 2))
    x[:, 0] = 2.0
    r2 = np.diff(ps.markets(x, 0.8, vols, 0.65, rng), axis=0)
    assert r2[:, 0].std() / r[:, 0].std() == pytest.approx(np.exp(0.56), rel=0.1)
    assert r2[:, 1].std() / r[:, 1].std() == pytest.approx(1.0, rel=0.1)


SPECS = (
    ps.MarketSpec("US", 0.18, 0.10, 0, 240, False),
    ps.MarketSpec("AA", 0.20, 0.15, 0, 360, True),
    ps.MarketSpec("BB", 0.17, 0.10, 180, 360, True),
)
SMALL = ps.PooledSettings(SPECS, 0.65, surrogates=19, boot_reps=10, true_months=600)


def test_world_follows_each_samples_span_and_label_rule() -> None:
    w = ps.build_world("ar1", 0.95, 0.0, 0.6, SMALL, ps.MONTHS, np.random.default_rng(2))
    assert w.feature.shape == w.labels.shape == w.masks.shape == (ps.MONTHS, 3)
    assert w.masks[:240, 0].all()
    assert not w.masks[240:, 0].any()
    assert not w.masks[:180, 2].any()
    assert w.masks[180:, 2].all()
    assert w.masks[:, 1].all()
    assert set(np.unique(w.labels[w.masks])) <= {0.0, 1.0}
    assert (w.feature >= 0).all()
    assert (w.feature <= 100).all()
    full = ps.build_world("ar1", 0.95, 0.0, 0.6, SMALL, ps.MONTHS, np.random.default_rng(2), True)
    assert full.masks.all()


def test_pooled_auc_weights_samples_by_their_events() -> None:
    # Sample 0: two spells, AUC 1. Sample 1: one spell, AUC 0. Sample 2: one class, ignored.
    y = np.array([[1, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=float)
    x = np.array([[9, 1, 5], [1, 9, 5], [9, 9, 5], [2, 8, 5], [3, 7, 5], [4, 6, 5]], dtype=float)
    masks = np.ones_like(y, dtype=bool)
    assert auc(y[:, 0], x[:, 0]) == 1.0
    assert auc(y[:, 1], x[:, 1]) == pytest.approx(0.0)
    assert ps.pooled_auc(x, y, masks) == pytest.approx((2 * 1.0 + 1 * 0.0) / 3)
    # Masking out sample 0's second spell halves its weight.
    m2 = masks.copy()
    m2[2:, 0] = False
    assert ps.pooled_auc(x, y, m2) == pytest.approx((1 * 1.0 + 1 * 0.0) / 2)
    with pytest.raises(DataError, match="both classes"):
        ps.pooled_auc(x, np.zeros_like(y), masks)


def test_label_corr_averages_pairs_on_shared_months() -> None:
    y = np.array([[1, 1, 0], [0, 0, 1], [1, 1, 0], [0, 0, 1]], dtype=float)
    masks = np.ones_like(y, dtype=bool)
    # Pairs: (0,1) = 1, (0,2) = -1, (1,2) = -1.
    assert ps.label_corr(y, masks) == pytest.approx(-1 / 3)
    masks[:, 2] = False
    assert ps.label_corr(y, masks) == pytest.approx(1.0)


def test_simulate_pooled_is_seeded_and_complete() -> None:
    a = ps.simulate_pooled("signal", 0.97, 0.8, 5, SMALL)
    assert a == ps.simulate_pooled("signal", 0.97, 0.8, 5, SMALL)
    assert a.ind_corr in ps.IND_CORRS
    assert 0.5 < a.true_auc < 1.0
    assert 0 < a.p_pooled <= 1
    assert 0 < a.p_us <= 1
    assert a.ci_lo < a.ci_hi
    null = ps.simulate_pooled("regime", 0.97, 0.0, 5, SMALL)
    assert null.true_auc == 0.5


def test_market_specs_use_the_real_spans_and_scaled_volatility() -> None:
    inputs = prep.PooledInputs(
        [
            prep.MarketInputs("US", "1970-01", 240, 0.12, 0.10, 16, 0.42),
            prep.MarketInputs("BE", "1985-04", 177, 0.18, 0.15, 4, 0.15),
        ],
        0.39,
        0.12,
    )
    us, be = prep.market_specs(inputs)
    assert (us.first_month, us.last_month, us.monthly_average) == (0, 240, False)
    assert be.first_month == 15 * 12 + 3
    assert be.last_month == ps.MONTHS
    assert be.vol == pytest.approx(prep.VOL_SCALE * sim.VOL * 1.5)
    assert be.threshold == 0.15


def test_pooled_verdict_flags_an_oversized_test() -> None:
    rng = np.random.default_rng(3)
    good = pd.DataFrame({"kind": ["ar1"] * 500 + ["regime"] * 500, "p_pooled": rng.random(1000)})
    ok_basket = [sim.BasketResult(0.1, 0.05, 0.1, 0.5, 0.0)]
    assert prep.verdict(good, ok_basket).size_ok
    bad = good.assign(p_pooled=good.p_pooled * 0.5)  # rejects twice as often as it should
    assert not prep.verdict(bad, ok_basket).size_ok
    assert not prep.verdict(good, [sim.BasketResult(0.1, 0.2, 0.3, 0.5, 0.0)]).fdr_ok


def test_small_pooled_study_holds_size_and_report_renders() -> None:
    # A small pooled run (CI): rejections at 10% within a 1% binomial bound, and the report
    # has every section.
    jobs = sim.plan_jobs([0.9, 0.97], 40, 10, (0.8,), 10, seed=8)
    runs = ps.run_pooled(jobs, SMALL, workers=2)
    nulls = runs[runs.kind != "signal"]
    k = int(np.sum(nulls.p_pooled <= 0.10))
    assert k <= stats.binom.ppf(0.99, len(nulls), 0.10)
    baskets = [
        sim.compose_baskets(prep.baskets_frame(runs), {"A": 30}, s, 25.0, 50,
                            np.random.default_rng(0))
        for s in (0.0, 0.2)
    ]  # fmt: skip
    inputs = prep.PooledInputs(
        [prep.MarketInputs(s.code, "1970-01", 240, 0.12, s.threshold, 10, 0.3) for s in SPECS],
        0.39,
        0.12,
    )
    text = prep.build_report(inputs, runs, len(jobs) - len(runs), baskets, {"A": 30}, SMALL,
                             8, datetime(2026, 11, 20, tzinfo=UTC))  # fmt: skip
    for heading in ("## Verdict", "## Real inputs", "## Test size", "## Power",
                    "## Calendar-block bootstrap coverage", "## Baskets", "## Limits"):  # fmt: skip
        assert heading in text


def test_markets_react_to_last_weeks_indicator_only() -> None:
    # No look-ahead inside the synthetic world: a spike in market 0's indicator in week 100
    # changes market 0's return in week 101 and nothing else (the GARCH variance runs on the
    # base shock, so it does not carry the spike forward).
    x = np.zeros((300, 2))
    base = np.diff(ps.markets(x, 0.8, np.array([0.2, 0.2]), 0.65, np.random.default_rng(4)), axis=0)
    x[100, 0] = 3.0
    hit = np.diff(ps.markets(x, 0.8, np.array([0.2, 0.2]), 0.65, np.random.default_rng(4)), axis=0)
    changed = np.argwhere(~np.isclose(hit, base, rtol=0, atol=1e-15))
    assert changed.tolist() == [[101, 0]]
