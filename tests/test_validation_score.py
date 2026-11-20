"""Accuracy Score, gates, grades, tier hurdles and Benjamini-Hochberg (spec/10 §10c.7)."""

import dataclasses

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import DataError
from second_derivative.validation import score as sc
from second_derivative.validation.tests import benjamini_hochberg

GOOD = sc.ScoreInputs(
    auc10=0.66, bss10=0.05, j10=0.30, stability=0.80, replication=0.5, n_events=10,
    hurdle_passed=True, noise_line=35.0, rests_on_one_episode=False, confirm_p=0.005,
)  # fmt: skip


def test_parts_and_total_hand_values() -> None:
    r = sc.accuracy_score(GOOD)
    assert r.parts is not None
    got = [r.parts.d, r.parts.k, r.parts.w, r.parts.s, r.parts.r]
    np.testing.assert_allclose(got, [0.8, 0.5, 0.75, 0.6, 0.5])
    # 100 x (0.4*0.8 + 0.2*0.5 + 0.15*0.75 + 0.15*0.6 + 0.1*0.5) = 67.25
    assert r.raw == pytest.approx(67.25)
    assert r.score == pytest.approx(67.25)
    assert r.grade == "B"
    assert r.gates == ()
    # Full marks at AUC 0.70, BSS 0.10, J 0.40, every sub-sample right, every replication.
    top = dataclasses.replace(GOOD, auc10=0.9, bss10=0.2, j10=0.5, stability=1.0, replication=1.0)
    assert sc.accuracy_score(top).score == pytest.approx(100.0)
    assert sc.accuracy_score(top).grade == "A"
    # Coin-flip stability (50%) and skill below the base rate score nothing.
    zero = dataclasses.replace(GOOD, auc10=0.45, bss10=-0.1, j10=-0.1, stability=0.5, replication=0)
    assert sc.accuracy_score(zero).score == 0.0


def test_gates_in_order() -> None:
    assert sc.accuracy_score(dataclasses.replace(GOOD, n_events=2)).score is None
    capped = sc.accuracy_score(dataclasses.replace(GOOD, hurdle_passed=False))
    assert capped.score == 20.0
    assert capped.raw == pytest.approx(67.25)
    assert capped.grade == "U"
    assert capped.gates == ("no evidence of skill",)
    noisy = sc.accuracy_score(dataclasses.replace(GOOD, noise_line=70.0))
    assert noisy.score == pytest.approx(67.25)
    assert noisy.grade == "U"
    assert noisy.gates == ("indistinguishable from noise",)
    top = dataclasses.replace(GOOD, auc10=0.9, bss10=0.2, j10=0.5, stability=1.0, replication=1.0)
    one = sc.accuracy_score(dataclasses.replace(top, rests_on_one_episode=True))
    assert one.score == 49.0
    assert one.grade == "C"
    assert one.gates == ("rests on one episode",)


def test_grade_requirements() -> None:
    top = dataclasses.replace(GOOD, auc10=0.9, bss10=0.2, j10=0.5, stability=1.0, replication=1.0)
    assert sc.accuracy_score(top).grade == "A"
    # Score 100 but only 7 events, or confirmation p of 0.02: B, not A.
    assert sc.accuracy_score(dataclasses.replace(top, n_events=7)).grade == "B"
    assert sc.accuracy_score(dataclasses.replace(top, confirm_p=0.02)).grade == "B"
    # 4 events or p 0.05: C.
    assert sc.accuracy_score(dataclasses.replace(top, n_events=4)).grade == "C"
    assert sc.accuracy_score(dataclasses.replace(top, confirm_p=0.05)).grade == "C"
    # Below 25: U even with everything else in place.
    low = dataclasses.replace(top, auc10=0.52, bss10=0, j10=0, stability=0.5, replication=0)
    r = sc.accuracy_score(dataclasses.replace(low, noise_line=0.0))
    assert r.score == pytest.approx(4.0)
    assert r.grade == "U"


def test_coincident_indicators_use_detection_quality() -> None:
    co = dataclasses.replace(
        GOOD, timing="coincident", j10=-1.0, median_delay_weeks=6.5, false_detection_rate=0.2
    )
    # (1 - 6.5/26) * (1 - 0.2) = 0.6; J is ignored.
    assert sc.parts(co).w == pytest.approx(0.6)
    slow = dataclasses.replace(co, median_delay_weeks=40.0)
    assert sc.parts(slow).w == 0.0
    with pytest.raises(DataError, match="coincident"):
        sc.parts(dataclasses.replace(GOOD, timing="coincident"))


def test_hurdles_match_the_t_equivalents() -> None:
    assert sc.hurdle_p("A") == pytest.approx(0.00621, abs=1e-5)
    assert sc.hurdle_p("B") == pytest.approx(0.00135, abs=1e-5)
    assert sc.hurdle_p("C") == pytest.approx(0.000233, abs=1e-6)
    assert sc.hurdle_p("M") == sc.hurdle_p("B")
    assert sc.hurdle_p("P") == sc.hurdle_p("C")
    assert sc.passes_hurdle("A", 0.006, 0.05)
    assert not sc.passes_hurdle("A", 0.007, 0.05)
    assert not sc.passes_hurdle("A", 0.001, 0.10)  # q must be below 0.10
    assert not sc.passes_hurdle("C", 0.001, 0.01)


def test_stability_share() -> None:
    assert sc.stability_share([0.6, 0.4, 0.7, 0.5]) == 0.5  # 0.5 is not above 0.5
    with pytest.raises(DataError):
        sc.stability_share([])


def test_bh_hand_values() -> None:
    # Classic example: p sorted (0.01, 0.02, 0.03, 0.04, 0.2); BH q = p*m/rank with step-up.
    p = [0.04, 0.01, 0.2, 0.03, 0.02]
    np.testing.assert_allclose(benjamini_hochberg(p), [0.05, 0.05, 0.2, 0.05, 0.05])
    # BY multiplies by 1 + 1/2 + ... + 1/5 = 2.2833.
    np.testing.assert_allclose(
        benjamini_hochberg(p, dependent=True),
        np.minimum(np.array([0.05, 0.05, 0.2, 0.05, 0.05]) * 137 / 60, 1),
    )
    with pytest.raises(DataError):
        benjamini_hochberg([0.1, 1.2])


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 10_000), m=st.integers(1, 40))
def test_bh_matches_statsmodels(seed: int, m: int) -> None:
    from statsmodels.stats.multitest import multipletests

    p = np.random.default_rng(seed).random(m) ** 2
    for dep, method in ((False, "fdr_bh"), (True, "fdr_by")):
        ref = multipletests(p, method=method)[1]
        np.testing.assert_allclose(benjamini_hochberg(p, dependent=dep), ref)
