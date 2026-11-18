"""Event library v0 (spec/09): declines detected from closing prices."""

from collections.abc import Sequence

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.analog.events import declines_from_highs, swing_declines, tier
from second_derivative.errors import DataError


def closes(values: Sequence[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2000-01-03", periods=len(values), freq="B"))


def d(i: int) -> pd.Timestamp:
    return pd.Timestamp(pd.date_range("2000-01-03", periods=i + 1, freq="B")[-1])


@pytest.mark.parametrize(
    ("depth", "expected"),
    [(0.049, None), (0.05, "pullback"), (0.0999, "pullback"), (0.10, "correction"),
     (0.1999, "correction"), (0.20, "bear"), (0.57, "bear")],
)  # fmt: skip
def test_tier_bounds(depth: float, expected: str | None) -> None:
    assert tier(depth) == expected


def test_declines_from_highs_runs_to_recovery_of_that_high() -> None:
    # High 100, low 70, bounce to 95 (not a new high), dips to 80, recovers at 100.
    path = [90, 100, 80, 70, 95, 80, 100, 101, 96, 104]
    eps = declines_from_highs(closes(path))
    assert len(eps) == 1  # the later 101 -> 96 dip is 4.95%: under 5%, excluded
    first = eps[0]
    assert (first.peak, first.trough, first.recovery) == (d(1), d(3), d(6))
    assert first.depth == pytest.approx(0.30)
    assert first.tier == "bear"
    # The bounce to 95 and dip to 80 are inside the episode, not separate.
    assert len(declines_from_highs(closes(path), min_depth=0.04)) == 2


def test_declines_from_highs_exact_five_percent_and_open_episode() -> None:
    path = [100, 95, 100, 120, 100]
    eps = declines_from_highs(closes(path))
    assert [e.depth for e in eps] == pytest.approx([0.05, 1 / 6])
    assert eps[0].recovery == d(2)  # a close equal to the high recovers it
    assert eps[1].recovery is None  # not recovered by the last date


def test_swing_declines_split_a_long_bear_market() -> None:
    # One decline from the all-time high (100 -> 50), but two legs with a 20% rally between.
    path = [100, 80, 60, 72, 66, 50, 60, 100]
    assert len(declines_from_highs(closes(path))) == 1
    legs = swing_declines(closes(path), reversal=0.10)
    assert [(leg.peak, leg.trough) for leg in legs] == [(d(0), d(2)), (d(3), d(5))]
    assert legs[1].depth == pytest.approx(1 - 50 / 72)
    assert legs[1].recovery == d(7)  # back above 72


def test_swing_ignores_moves_below_the_reversal() -> None:
    path = [100, 96, 99, 95.5, 100, 104]
    assert swing_declines(closes(path), reversal=0.05) == []


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(1.0, 1e4), min_size=2, max_size=200))
def test_episode_invariants(values: list[float]) -> None:
    s = closes(values)
    for e in declines_from_highs(s, min_depth=0.05):
        assert e.depth >= 0.05 - 1e-9
        assert e.peak < e.trough
        assert e.peak_close == s[e.peak]
        assert e.trough_close == s[e.trough]
        # The peak is a running high, and nothing between peak and recovery reaches it.
        assert s[: e.peak].max() == e.peak_close
        after = s.index > e.peak
        inside = s[after & (s.index < e.recovery)] if e.recovery is not None else s[after]
        assert (inside < e.peak_close).all()
        assert inside.min() == e.trough_close
    for leg in swing_declines(s, reversal=0.05):
        assert leg.depth >= 0.05 - 1e-9
        assert s[leg.peak : leg.trough].max() == leg.peak_close
        assert s[leg.peak : leg.trough].min() == leg.trough_close


def test_bad_input_raises() -> None:
    with pytest.raises(DataError):
        declines_from_highs(closes([100, 0]))
