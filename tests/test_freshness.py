"""Staleness, coverage and reweighting rules (CLAUDE.md §5 "Missing and stale data")."""

import math
from datetime import UTC, date, datetime

import duckdb
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from second_derivative.conventions.freshness import (
    coverage,
    coverage_status,
    latest_value,
    renormalise,
)
from second_derivative.errors import ConfigError, DataError
from second_derivative.store.asof import asof, write_observations
from second_derivative.store.schema import connect

NOW = datetime(2026, 11, 14, tzinfo=UTC)


def store_with(*rows: tuple[str, str, float]) -> duckdb.DuckDBPyConnection:
    """Store of (period, New York publication time, value) rows for one series."""
    con = connect(":memory:")
    frame = pd.DataFrame(
        {
            "series_id": "s",
            "period_date": [pd.Timestamp(p) for p, _, _ in rows],
            "available_at": [pd.Timestamp(a, tz="America/New_York") for _, a, _ in rows],
            "value": [v for _, _, v in rows],
            "vintage": pd.NaT,
            "source": "test",
        }
    )
    write_observations(con, frame, NOW)
    return con


def read(con: duckdb.DuckDBPyConnection, as_of: date) -> pd.DataFrame:
    return asof(con, "s", as_of)


# --- staleness --------------------------------------------------------------------------------


@pytest.mark.parametrize(("as_of", "fresh"), [(date(2020, 3, 8), True), (date(2020, 3, 9), False)])
def test_staleness_boundary_is_inclusive(as_of: date, fresh: bool) -> None:
    con = store_with(("2020-01-01", "2020-02-07 08:30", 1.0))
    result = latest_value(read(con, as_of), as_of, max_staleness_days=30)
    assert (result is not None) is fresh
    if result is not None:
        assert result.age_days == 30
        assert result.value == 1.0
        assert result.period_date == date(2020, 1, 1)


def test_carries_the_newest_period_and_its_latest_revision() -> None:
    con = store_with(
        ("2020-01-01", "2020-02-07 08:30", 1.0),
        ("2020-02-01", "2020-03-06 08:30", 2.0),
        ("2020-02-01", "2020-03-20 08:30", 2.5),
    )
    result = latest_value(read(con, date(2020, 3, 25)), date(2020, 3, 25), 30)
    assert result is not None
    assert (result.period_date, result.value) == (date(2020, 2, 1), 2.5)
    assert result.age_days == 19  # from the first release on 2020-03-06, not the revision


def test_revising_an_old_period_does_not_make_a_series_fresh() -> None:
    # The series stopped after January; a May revision of January must not revive it.
    con = store_with(
        ("2020-01-01", "2020-02-07 08:30", 1.0),
        ("2020-01-01", "2020-05-01 08:30", 1.2),
    )
    assert latest_value(read(con, date(2020, 5, 2)), date(2020, 5, 2), 60) is None


def test_age_uses_the_new_york_date() -> None:
    # 23:30 ET on 03-06 is 04:30 UTC on 03-07; age on 03-08 is 2 days, not 1.
    con = store_with(("2020-02-01", "2020-03-06 23:30", 2.0))
    result = latest_value(read(con, date(2020, 3, 8)), date(2020, 3, 8), 10)
    assert result is not None
    assert result.age_days == 2


def test_empty_series_has_no_value() -> None:
    con = store_with(("2020-01-01", "2020-02-07 08:30", 1.0))
    assert latest_value(read(con, date(2020, 1, 1)), date(2020, 1, 1), 30) is None


def test_data_from_after_the_as_of_date_is_refused() -> None:
    con = store_with(("2020-01-01", "2020-02-07 08:30", 1.0))
    with pytest.raises(DataError, match="after"):
        latest_value(read(con, date(2020, 3, 1)), date(2020, 2, 1), 30)


def test_negative_staleness_limit_is_a_config_error() -> None:
    con = store_with(("2020-01-01", "2020-02-07 08:30", 1.0))
    with pytest.raises(ConfigError):
        latest_value(read(con, date(2020, 3, 1)), date(2020, 3, 1), -1)


# --- coverage ---------------------------------------------------------------------------------

WEIGHTS = {"a": 2.0, "b": 1.0, "c": 1.0}


@pytest.mark.parametrize(
    ("present", "share"), [(set(), 0.0), ({"a"}, 0.5), ({"b", "c"}, 0.5), ({"a", "b", "c"}, 1.0)]
)
def test_coverage_is_share_of_prior_weight(present: set[str], share: float) -> None:
    assert math.isclose(coverage(WEIGHTS, present), share)


@pytest.mark.parametrize(
    ("share", "status"),
    [
        (1.0, "full"),
        (0.70, "full"),
        (0.6999, "reduced_inputs"),
        (0.50, "reduced_inputs"),
        (0.4999, "not_published"),
        (0.0, "not_published"),
    ],
)
def test_coverage_status_thresholds(share: float, status: str) -> None:
    assert coverage_status(share) == status


def test_float_sum_at_threshold_counts_as_full() -> None:
    weights = {str(i): 0.1 for i in range(10)}
    share = coverage(weights, {str(i) for i in range(7)})
    assert coverage_status(share) == "full"


@pytest.mark.parametrize("share", [-0.1, 1.1, float("nan")])
def test_coverage_status_rejects_impossible_shares(share: float) -> None:
    with pytest.raises(ValueError, match="coverage"):
        coverage_status(share)


@pytest.mark.parametrize(
    ("weights", "present", "message"),
    [
        (WEIGHTS, {"z"}, "without a prior weight"),
        ({"a": -1.0}, set(), "finite"),
        ({"a": float("nan")}, set(), "finite"),
        ({"a": 0.0}, set(), "zero"),
        ({}, set(), "zero"),
    ],
)
def test_bad_weights_are_config_errors(
    weights: dict[str, float], present: set[str], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        coverage(weights, present)
    with pytest.raises(ConfigError, match=message):
        renormalise(weights, present)


def test_renormalise_drops_missing_inputs() -> None:
    assert renormalise(WEIGHTS, {"a", "b"}) == pytest.approx({"a": 2 / 3, "b": 1 / 3})
    assert renormalise(WEIGHTS, set()) == {}
    assert renormalise({"a": 1.0, "b": 0.0}, {"b"}) == {}


weights_st = st.dictionaries(
    st.sampled_from("abcdefgh"),
    st.floats(0.01, 100, allow_nan=False),
    min_size=1,
)


@given(weights=weights_st, data=st.data())
def test_renormalised_weights_sum_to_one_and_keep_ratios(
    weights: dict[str, float], data: st.DataObject
) -> None:
    present = data.draw(st.sets(st.sampled_from(sorted(weights)), min_size=1))
    result = renormalise(weights, present)
    assert set(result) == present
    assert math.isclose(math.fsum(result.values()), 1.0)
    first = min(present)
    for name in present:
        assert math.isclose(result[name] / result[first], weights[name] / weights[first])


@given(weights=weights_st, data=st.data())
def test_coverage_grows_with_inputs(weights: dict[str, float], data: st.DataObject) -> None:
    larger = data.draw(st.sets(st.sampled_from(sorted(weights))))
    smaller = data.draw(st.sets(st.sampled_from(sorted(larger)))) if larger else set()
    assert 0.0 <= coverage(weights, smaller) <= coverage(weights, larger) <= 1.0 + 1e-12
