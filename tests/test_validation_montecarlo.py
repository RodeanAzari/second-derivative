"""Monte Carlo tests (M2-M6, M8) and IAAFT surrogates (M3): hand values, brute-force
references, size checks under the null, and the M6 controls on a synthetic market."""

import math
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from second_derivative.errors import DataError
from second_derivative.validation import montecarlo as mc
from second_derivative.validation import surrogates as sg
from second_derivative.validation.metrics import auc
from second_derivative.validation.pooled_study import pooled_auc

Floats = np.typing.NDArray[np.float64]


def ar1(n: int, phi: float, rng: np.random.Generator) -> Floats:
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0] / math.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def market(n: int, rng: np.random.Generator) -> tuple[Floats, Floats, Floats]:
    """Synthetic weekly closes with persistent volatility; return (closes, 12-month label
    'drop of 10% or more from today's close within 52 weeks', future max drawdown). The last 52
    weeks have no full label window and are cut by the caller."""
    vol = 0.022 * np.exp(0.35 * ar1(n, 0.98, rng) / 5)
    closes = 100 * np.exp(np.cumsum(0.0015 + vol * rng.standard_t(5, n) / math.sqrt(5 / 3)))
    fwd_min = np.array([closes[t + 1 : t + 53].min() / closes[t] - 1 for t in range(n - 52)])
    future_dd = -np.r_[fwd_min, np.full(52, np.nan)]
    label = (future_dd >= 0.10).astype(float)
    return closes, label, future_dd


# --- M8 and the p-value ------------------------------------------------------------------------


def test_mc_test_hand_values_and_ties_count_against() -> None:
    t = mc.mc_test(0.7, [0.5, 0.7, 0.8, 0.6])
    # Two of four draws reach 0.7 (the tie counts): (1 + 2) / (1 + 4).
    assert t.p == pytest.approx(0.6)
    assert t.se == pytest.approx(math.sqrt(0.6 * 0.4 / 4))
    assert mc.mc_test(0.9, [0.5, 0.6]).p == pytest.approx(1 / 3)
    # A tie that differs only by rounding still counts.
    assert mc.mc_test(0.1 + 0.2, [0.3]).p == 1.0
    with pytest.raises(DataError, match="NaN"):
        mc.mc_test(0.5, [0.1, np.nan])


# --- M2 -----------------------------------------------------------------------------------------


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(20, 80), min_shift=st.integers(1, 9))
def test_rotation_fft_matches_brute_force(seed: int, n: int, min_shift: int) -> None:
    rng = np.random.default_rng(seed)
    y = np.r_[0, 1, rng.integers(0, 2, n - 2)].astype(float)
    x = rng.integers(0, 5, n).astype(float)  # many ties
    got = mc.rotation_test(x, y, min_shift)
    shifts = range(min_shift, n - min_shift + 1)
    brute = np.array([auc(y, np.roll(x, k)) for k in shifts])
    np.testing.assert_allclose(got.null, brute, atol=1e-10)
    assert got.observed == pytest.approx(auc(y, x))
    # The loop path used with a mask gives the same answer when the mask keeps every row.
    via_loop = mc.rotation_test(x, y, min_shift, keep=np.r_[True, np.ones(n - 1, bool)])
    np.testing.assert_allclose(via_loop.null, brute, atol=1e-10)


def test_rotation_with_keep_mask_rotates_on_the_full_calendar() -> None:
    rng = np.random.default_rng(4)
    n = 60
    y = (rng.random(n) < 0.4).astype(float)
    x = rng.normal(size=n)
    keep = rng.random(n) < 0.7
    got = mc.rotation_test(x, y, 5, keep=keep)
    expected = [auc(y[keep], np.roll(x, k)[keep]) for k in range(5, n - 4)]
    np.testing.assert_allclose(got.null, expected)
    assert got.observed == pytest.approx(auc(y[keep], x[keep]))


def test_rotation_finds_an_aligned_signal_and_fails_without_room() -> None:
    rng = np.random.default_rng(8)
    _, y, dd = market(1100, rng)
    y, dd = y[:-52], dd[:-52]
    sig = mc.rotation_test(dd + rng.normal(0, dd.std(), len(dd)), y)
    assert sig.p < 0.01
    with pytest.raises(DataError, match="no shift"):
        mc.rotation_test(np.arange(100.0), np.r_[0.0, 1.0, np.zeros(98)], min_shift=60)


# --- M3: IAAFT ------------------------------------------------------------------------------------


def test_iaaft_keeps_values_and_spectrum_and_is_seeded() -> None:
    rng = np.random.default_rng(1)
    x = np.exp(ar1(800, 0.97, rng) / 3)  # skewed and persistent
    s = sg.iaaft(x, 30, np.random.default_rng(2))
    assert s.shape == (30, 800)
    # Exactly the original values.
    np.testing.assert_array_equal(np.sort(s, axis=1), np.broadcast_to(np.sort(x), s.shape))
    # Nearly the original power spectrum: a shuffle would lose almost all of it.
    amp = np.abs(np.fft.rfft(x))[1:]
    err = np.linalg.norm(np.abs(np.fft.rfft(s, axis=1))[:, 1:] - amp, axis=1) / np.linalg.norm(amp)
    shuffle_err = np.linalg.norm(np.abs(np.fft.rfft(rng.permutation(x)))[1:] - amp)
    # Typical mismatch is a few percent; the odd draw of a skewed series ends further off.
    assert np.median(err) < 0.06
    assert err.max() < 0.2
    assert shuffle_err / np.linalg.norm(amp) > 0.5
    # Different from the original and from each other; reproducible from the seed.
    assert not np.array_equal(s[0], x)
    assert not np.array_equal(s[0], s[1])
    np.testing.assert_array_equal(s, sg.iaaft(x, 30, np.random.default_rng(2)))


def test_iaaft_stops_when_the_rank_order_settles_and_not_before() -> None:
    """Against the algorithm written out plainly, one draw and one column at a time, on values
    with ties; some draws settle before the last round and some do not."""
    rng = np.random.default_rng(6)
    x = np.column_stack([np.round(ar1(60, 0.9, rng), 1) for _ in range(2)])
    spec = np.fft.rfft(x, axis=0)
    settled_early = 0
    for seed in range(12):
        got = sg.iaaft(x, 1, np.random.default_rng(seed), max_iter=25)[0]
        g = np.random.default_rng(seed)
        cur = np.column_stack([g.permutation(x[:, j]) for j in range(2)])
        for _ in range(25):
            f = np.fft.rfft(cur, axis=0)
            turn = np.angle((f * np.exp(-1j * np.angle(spec))).sum(axis=1))
            wave = np.fft.irfft(np.abs(spec) * np.exp(1j * (np.angle(spec) + turn[:, None])),
                                n=60, axis=0)  # fmt: skip
            new = np.empty_like(cur)
            for j in range(2):
                for place, row in enumerate(sorted(range(60), key=lambda i: (wave[i, j], i))):
                    new[row, j] = np.sort(x[:, j])[place]
            if np.array_equal(new, cur):
                settled_early += 1
                break
            cur = new
        np.testing.assert_array_equal(got, cur)
    assert 0 < settled_early < 12


def test_multivariate_iaaft_keeps_cross_correlation() -> None:
    rng = np.random.default_rng(3)
    a = ar1(600, 0.95, rng)
    x = np.column_stack([a, a + rng.normal(0, 2, 600), rng.normal(size=600)])
    s = sg.iaaft(x, 20, rng)
    assert s.shape == (20, 600, 3)
    target = np.asarray(np.corrcoef(x.T), dtype=float)
    for draw in s:
        np.testing.assert_allclose(np.corrcoef(draw.T), target, atol=0.08)
        for j in range(3):
            np.testing.assert_array_equal(np.sort(draw[:, j]), np.sort(x[:, j]))
    # Each column alone run through IAAFT loses the link between columns.
    alone = np.column_stack([sg.iaaft(x[:, j], 1, rng)[0] for j in range(2)])
    assert abs(np.corrcoef(alone.T)[0, 1]) < 0.5 * target[0, 1]


def test_multivariate_iaaft_is_not_pinned_by_a_constant_column() -> None:
    # A constant column (a sample known for one value only, mirror-filled to the pool's span)
    # has no spectrum outside frequency 0. In Schreiber & Schmitz (2000) each column's say in
    # the common phase turn is weighted by its Fourier amplitude, so it has none here. With
    # equal votes, two constant columns pinned the turn at 0 and every surrogate converged back
    # to the original series (sector batch 2: pre-1970 replication p of 0.998-1.000).
    rng = np.random.default_rng(8)
    live = np.column_stack([ar1(450, 0.98, rng) for _ in range(10)])
    x = np.column_stack([live, np.full(450, 3.0), np.full(450, 7.0)])
    s = sg.iaaft(x, 20, rng)
    np.testing.assert_array_equal(s[:, :, 10:], np.broadcast_to(x[:, 10:], (20, 450, 2)))
    corr = [np.corrcoef(d[:, j], x[:, j])[0, 1] for d in s for j in range(10)]
    # Persistent series keep some likeness to the original, far from a copy of it.
    assert np.median(corr) < 0.6
    assert not any(np.array_equal(d[:, :10], live) for d in s)
    # The same columns without the constant ones give surrogates just as unlike the original.
    s0 = sg.iaaft(live, 20, np.random.default_rng(8))
    corr0 = [np.corrcoef(d[:, j], live[:, j])[0, 1] for d in s0 for j in range(10)]
    assert abs(np.median(corr) - np.median(corr0)) < 0.15


def test_pooled_surrogate_test_holds_its_size_with_a_constant_sample() -> None:
    # Pooled M3 as the panels run it: four persistent, cross-correlated samples whose labels are
    # unrelated to the indicator, plus a sample with one known value (constant) and a few
    # labelled months. p must be about uniform: 60 runs of 99 surrogates, rejection at 10%
    # about 6 (99.9% binomial range 0-15). Before the amplitude-weighted vote every null
    # collapsed onto the observed AUC and p was 1 in every run.
    rng = np.random.default_rng(21)
    n = 360
    p_values = []
    for _ in range(60):
        common = ar1(n, 0.97, rng)
        x = np.column_stack([common + ar1(n, 0.97, rng) for _ in range(4)] + [np.full(n, 50.0)])
        y = np.column_stack([(ar1(n, 0.97, rng) > 0.8).astype(float) for _ in range(5)])
        masks = np.ones((n, 5), dtype=bool)
        masks[: n - 6, 4] = False
        null = np.array([pooled_auc(s, y, masks) for s in sg.iaaft(x, 99, rng, max_iter=50)])
        p_values.append(mc.mc_test(pooled_auc(x, y, masks), null).p)
    assert sum(p <= 0.10 for p in p_values) <= 15
    assert np.median(p_values) < 0.8


def test_iaaft_of_differences_rebuilds_a_trending_series() -> None:
    rng = np.random.default_rng(5)
    x = np.cumsum(0.1 + rng.normal(size=300))
    s = sg.iaaft(x, 5, rng, differences=True)
    assert s.shape == (5, 300)
    np.testing.assert_allclose(s[:, 0], x[0])
    # Same steps in another order: same start and end, same set of differences.
    np.testing.assert_allclose(s[:, -1], x[-1])
    np.testing.assert_allclose(np.sort(np.diff(s, axis=1), axis=1)[0], np.sort(np.diff(x)))


def test_surrogate_test_holds_its_size_under_the_null() -> None:
    # Indicator and labels both persistent but unrelated: p must be about uniform. 80 runs of 99
    # surrogates; rejection at 10% should be about 8 (99.9% binomial range 1-18).
    rng = np.random.default_rng(12)
    rejections = []
    for _ in range(80):
        y = (ar1(400, 0.97, rng) > 0.8).astype(float)
        x = ar1(400, 0.97, rng)
        null = np.array([auc(y, s) for s in sg.iaaft(x, 99, rng, max_iter=50)])
        rejections.append(mc.mc_test(auc(y, x), null).p <= 0.10)
    assert 1 <= sum(rejections) <= 18


# --- M3 tail p-values ---------------------------------------------------------------------------


def test_tail_p_extends_beyond_the_draws() -> None:
    rng = np.random.default_rng(6)
    null = rng.normal(size=10_000)
    # Plenty of draws reach 2.0: the ordinary p-value is returned.
    assert sg.tail_p(2.0, null) == mc.mc_test(2.0, null).p
    # Only a handful reach 3.6 (true p 1.6e-4) and none reach 4.5 (3.4e-6): the tail fit
    # resolves p below 1/(B+1), never below the truth (the normal tail is lighter than the
    # exponential fallback) and within a modest factor of it.
    for z in (3.6, 4.5):
        p = sg.tail_p(z, null)
        true = stats.norm.sf(z)
        assert true / 2 < p < true * 20
        assert p < 10 / 10_001
    # A heavy (Pareto) tail keeps its positive shape and its estimate.
    heavy = rng.pareto(3.0, 10_000)
    assert sg.tail_p(30.0, heavy) == pytest.approx(31.0**-3, rel=0.6)
    t = sg.surrogate_test(4.5, null)
    assert t.p < 1 / 10_001
    assert t.se == mc.mc_test(4.5, null).se


# --- M4 -----------------------------------------------------------------------------------------


def test_alarm_shape_hand_values() -> None:
    shape = mc.alarm_shape([1, 1, 0, 0, 1, 0, 1, 1, 1, 0])
    assert shape.time_in_alarm == pytest.approx(0.6)
    assert shape.mean_spell == pytest.approx(2.0)  # spells of 2, 1 and 3
    with pytest.raises(DataError, match="some of the time"):
        mc.alarm_shape([1, 1, 1])


def test_markov_alarms_match_the_requested_shape() -> None:
    shape = mc.AlarmShape(0.3, 12.0)
    sims = mc.markov_alarms(5_000, shape, 40, np.random.default_rng(7))
    assert sims.shape == (40, 5_000)
    assert sims.mean() == pytest.approx(0.3, rel=0.05)
    spells = [mc.alarm_shape(s).mean_spell for s in sims]
    assert np.mean(spells) == pytest.approx(12.0, rel=0.05)
    # Every row, including the first, is on about 30% of the time.
    assert sims[:, 0].mean() == pytest.approx(0.3, abs=0.12)
    many = mc.markov_alarms(3, shape, 20_000, np.random.default_rng(8))
    assert many[:, 0].mean() == pytest.approx(0.3, abs=0.02)
    with pytest.raises(DataError, match="impossible"):
        mc.markov_alarms(10, mc.AlarmShape(0.9, 1.0), 1, np.random.default_rng(0))


def test_matched_alarms_hold_size_and_reward_a_real_flag() -> None:
    rng = np.random.default_rng(9)
    _, y, dd = market(1100, rng)
    y, dd = y[:-52], dd[:-52]
    # A flag that is on most of the time catches most events, but random flags with its shape
    # do as well: J is unremarkable. The future-drawdown flag beats them.
    always = (rng.random(len(y)) < 0.9).astype(float)
    assert mc.matched_alarm_test(y, always, 999, rng).p > 0.05
    good = (dd > np.quantile(dd, 0.6)).astype(float)
    assert mc.matched_alarm_test(y, good, 999, rng).p < 0.01
    # Size: unrelated persistent flags pass at about the nominal rate (60 runs at 10%: about 6,
    # 99.9% binomial range 0-15).
    passes = 0
    for _ in range(60):
        flag = (ar1(len(y), 0.97, rng) > 0.5).astype(float)
        passes += mc.matched_alarm_test(y, flag, 199, rng).p <= 0.10
    assert passes <= 15


def test_matched_alarms_score_only_the_kept_rows() -> None:
    y = np.array([0, 1, 1, 0, 0, 1, 0, 0], float)
    flag = np.array([1, 1, 0, 0, 1, 1, 0, 0], float)
    keep = np.array([1, 1, 1, 1, 0, 1, 1, 1], bool)
    t = mc.matched_alarm_test(y, flag, 50, np.random.default_rng(0), keep=keep)
    # Kept rows: hits 2 of 3 events, false alarms 1 of 4 calm rows.
    assert t.observed == pytest.approx(2 / 3 - 1 / 4)
    # The null alarms are simulated on the full calendar and scored on the same kept rows.
    sims = mc.markov_alarms(8, mc.alarm_shape(flag), 50, np.random.default_rng(0))
    yk = y[keep] == 1
    expected = sims[:, keep][:, yk].mean(1) - sims[:, keep][:, ~yk].mean(1)
    np.testing.assert_allclose(t.null, expected)


# --- M5 -----------------------------------------------------------------------------------------


def test_random_event_dates_respect_eligibility_and_spacing() -> None:
    eligible = np.zeros(500, bool)
    eligible[100:450] = True
    sets = mc.random_event_dates(eligible, 5, 40, 300, np.random.default_rng(10))
    assert sets.shape == (300, 5)
    assert eligible[sets].all()
    assert (np.diff(sets, axis=1) >= 40).all()
    # Spread over the eligible rows, not stuck in one place.
    assert int(np.min(sets)) < 120
    assert int(np.max(sets)) > 430
    with pytest.raises(DataError, match="cannot place"):
        mc.random_event_dates(eligible, 10, 40, 1, np.random.default_rng(0))


def test_random_dates_test_finds_a_pre_event_rise_and_ignores_noise() -> None:
    rng = np.random.default_rng(11)
    n = 1500
    events = np.array([200, 420, 700, 950, 1300])
    noise = ar1(n, 0.9, rng)
    rising = noise.copy()
    for e in events:
        rising[e - 26 : e + 1] += np.linspace(0, 6, 27)
    eligible = np.ones(n, bool)
    hit = mc.random_dates_test(rising, events, eligible, 26, 999, rng)
    assert hit.test.p < 0.01
    assert hit.real_path.shape == (27,)
    assert hit.null_paths.shape == (999, 27)
    # The real path is the hand average of the windows.
    np.testing.assert_allclose(hit.real_path, np.mean([rising[e - 26 : e + 1] for e in events], 0))
    # Size: random event sets in pure noise pass at about the nominal rate.
    passes = sum(
        mc.random_dates_test(
            noise, np.sort(rng.choice(np.arange(30, n), 5, replace=False)), eligible, 26, 199, rng
        ).test.p
        <= 0.10
        for _ in range(60)
    )
    assert passes <= 15
    with pytest.raises(DataError, match="window"):
        mc.random_dates_test(noise, np.array([10]), eligible, 26, 10, rng)


def test_random_dates_never_use_rows_without_a_full_window() -> None:
    # Only rows 0-29 are eligible, but rows 0-25 have no 26-row window before them: pseudo
    # events must land on 26-29, whose window means on x = row number are 13-16.
    x = np.arange(200.0)
    eligible = np.zeros(200, bool)
    eligible[:30] = True
    t = mc.random_dates_test(x, np.array([100]), eligible, 26, 200, np.random.default_rng(1))
    assert set(np.round(t.null_paths.mean(axis=1), 6)) == {13.0, 14.0, 15.0, 16.0}
    assert t.real_path[-1] == 100.0


# --- M6: controls on a synthetic market ---------------------------------------------------------


def _m3_p(x: Floats, y: Floats, rng: np.random.Generator) -> float:
    null = np.array([auc(y, s) for s in sg.iaaft(x, 199, rng, max_iter=50)])
    return mc.mc_test(auc(y, x), null).p


def test_positive_controls_pass_and_negative_controls_fail() -> None:
    rng = np.random.default_rng(2026)
    n = 1300  # 25 years of weeks
    closes, y, future_dd = market(n, rng)
    # Today's drawdown from the 52-week high: a coincident reading, persistent.
    high = np.array([np.max(closes[max(0, t - 51) : t + 1]) for t in range(n)])
    drawdown_now = 1 - closes / high
    rows = slice(104, n - 52)  # every control defined, every label complete
    controls = {
        "noisy future drawdown": mc.noisy_copy(future_dd[: n - 52], 1.0, rng),
        "drawdown seen 12 months early": mc.led(drawdown_now, 52)[: n - 52],
        "random walk": mc.random_walk(n - 52, rng),
        "drawdown lagged 24 months": mc.lagged(drawdown_now, 104)[: n - 52],
    }
    yy = y[: n - 52][rows]
    result = {}
    for name, x in controls.items():
        xx = x[rows]
        assert not np.isnan(xx).any()
        m2 = mc.rotation_test(xx, yy).p
        m3 = _m3_p(xx, yy, rng)
        flag = (xx > np.quantile(xx, 0.7)).astype(float)
        m4 = mc.matched_alarm_test(yy, flag, 999, rng).p
        result[name] = (m2, m3, m4)
    for name in ("noisy future drawdown", "drawdown seen 12 months early"):
        assert max(result[name]) < 0.05, (name, result[name])
    for name in ("random walk", "drawdown lagged 24 months"):
        assert result[name][1] >= 0.05, (name, result[name])  # M3 is the significance test
        assert result[name][2] >= 0.05, (name, result[name])


def test_lagged_and_led_hand_values() -> None:
    x = [1.0, 2.0, 3.0, 4.0]
    np.testing.assert_array_equal(mc.lagged(x, 1), [np.nan, 1, 2, 3])
    np.testing.assert_array_equal(mc.led(x, 2), [3, 4, np.nan, np.nan])
    np.testing.assert_array_equal(mc.lagged(x, 0), x)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: mc.rotation_test([1.0, np.nan], [0, 1], 1), "NaN"),
        (lambda: mc.rotation_test([1.0, 2.0], [0, 1, 1], 1), "length"),
        (lambda: mc.rotation_test([1.0, 2.0], [0, 2], 1), "0 or 1"),
        (lambda: mc.rotation_test([1.0, 2.0, 3.0], [0, 1, 0], 0), "min_shift"),
        (lambda: mc.matched_alarm_test([0, 1], [1, 0, 1], 5, np.random.default_rng(0)), "length"),
        (lambda: mc.markov_alarms(5, mc.AlarmShape(0.0, 2.0), 1, np.random.default_rng(0)), "0 <"),
        (lambda: sg.iaaft([1.0, 2.0, 3.0], 1, np.random.default_rng(0)), "at least 4"),
        (lambda: sg.iaaft([1.0, 2.0, np.nan, 4.0], 1, np.random.default_rng(0)), "NaN"),
        (lambda: mc.mc_test(0.5, []), "non-empty"),
    ],
)
def test_bad_input_fails_loudly(call: Callable[[], object], match: str) -> None:
    with pytest.raises(DataError, match=match):
        call()


def test_rank_remap_gives_tied_values_in_time_order() -> None:
    # The fast sort may order ties differently from one processor to the next.
    rng = np.random.default_rng(4)
    cur = np.vstack([rng.integers(0, 5, 300).astype("float64"), rng.normal(size=300)])
    wanted = np.empty_like(cur)
    for row, out in zip(cur, wanted, strict=True):
        out[sorted(range(300), key=lambda t: (row[t], t))] = np.arange(300.0)
    ranks_in = np.tile(np.arange(300.0), (2, 1))
    assert np.array_equal(sg._rank_remap(cur, ranks_in), wanted)


def test_surrogates_do_not_depend_on_which_draws_settle_first() -> None:
    # Draws that stop changing are set aside: each must equal the same draw made on its own.
    x = np.random.default_rng(5).normal(size=12)
    together = sg.iaaft(x, 20, np.random.default_rng(6), max_iter=60)
    rng = np.random.default_rng(6)
    alone = np.vstack([sg.iaaft(x, 1, rng, max_iter=60) for _ in range(20)])
    assert np.array_equal(together, alone)
