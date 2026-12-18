"""Daily volatility readings, their caches and the live-log payload (3d step 6b)."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from second_derivative.conventions.calendar import trading_days, weekly_grid
from second_derivative.errors import DataError
from second_derivative.livelog import JsonValue
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.volatility import daily as vd
from second_derivative.volatility import forecast as fc
from second_derivative.volatility import touch as vt
from test_vol_forecast import CFG, _row
from test_vol_report import full_run  # noqa: F401  # fixture

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
AS_OF = date(2015, 3, 2)


@pytest.fixture(scope="module")
def frozen(full_run: fc.WalkForward) -> vd.Frozen:  # noqa: F811
    return vd.frozen_from(full_run, CFG)


def test_cache_round_trip_is_exact(frozen: vd.Frozen) -> None:
    back = vd.from_json(vd.to_json(frozen))
    assert back == frozen
    assert back.fit_for(date(1995, 6, 1)) is back.fits[1995]
    assert back.fit_for(date(2026, 12, 17)) is back.fits[fc.FROZEN_REFIT_YEAR]


def test_load_or_build(tmp_path: Path, frozen: vd.Frozen) -> None:
    calls: list[int] = []

    def build() -> vd.Frozen:
        calls.append(1)
        return frozen

    assert vd.load_or_build(tmp_path / "abc", build) == frozen
    assert vd.load_or_build(tmp_path / "abc", build) == frozen
    assert len(calls) == 1  # the second call read the cache
    vd.load_or_build(None, build)
    vd.load_or_build(None, build)
    assert len(calls) == 3  # a dirty tree never caches


def _store(last_close: date = AS_OF):  # type: ignore[no-untyped-def]
    con = connect(":memory:")
    days = trading_days(date(1990, 1, 2), last_close)
    rng = np.random.default_rng(6)
    levels = 300 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    rows = [
        _row(fc.CLOSE_SERIES, str(d), f"{d} 18:00", float(v))
        for d, v in zip(days, levels, strict=True)
    ]
    for d in days[-10:]:
        rows += [
            _row(fc.VIX_SERIES, str(d), f"{d} 19:00", 16.0),  # FRED: counts the next day
            _row("cboe:VIX", str(d), f"{d} 18:00", 16.0),
            _row("cboe:VIX9D", str(d), f"{d} 18:00", 14.0),
            _row("cboe:VIX3M", str(d), f"{d} 18:00", 18.0),
        ]
    write_observations(con, pd.DataFrame(rows), NOW)
    return con


def _weekly() -> pd.DataFrame:
    weeks = pd.DatetimeIndex(weekly_grid(date(2015, 2, 1), AS_OF))
    return pd.DataFrame({c: np.nan for c in fc.WEEKLY_COLUMNS} | {"mood": 45.0}, index=weeks)


@pytest.fixture(scope="module")
def reading(frozen: vd.Frozen) -> vd.Reading:
    return vd.reading(_store(), AS_OF, CFG, frozen, _weekly())


def test_reading_uses_the_frozen_fit_and_selection(reading: vd.Reading, frozen: vd.Frozen) -> None:
    assert reading.fit_made == date(2000, 1, 1)
    for w in reading.windows:
        assert w.published == frozen.chosen[w.calendar_days].published
        assert np.isfinite(w.median_variance)
        assert w.implied is not None
    assert [w.implied.series_id for w in reading.windows if w.implied] == [
        "cboe:VIX9D", "cboe:VIX", "cboe:VIX3M",
    ]  # fmt: skip
    assert reading.option is not None
    assert reading.model.dates[0] > pd.Timestamp(AS_OF)


def test_reading_refuses_a_missing_close(frozen: vd.Frozen) -> None:
    con = _store(last_close=date(2015, 2, 27))
    with pytest.raises(DataError, match="not in the store yet"):
        vd.reading(con, AS_OF, CFG, frozen, _weekly())


def test_cached_surface_equals_a_fresh_computation(
    tmp_path: Path, reading: vd.Reading, frozen: vd.Frozen
) -> None:
    """The time machine serves the cached surface; it must be the one a fresh run gives."""
    path = vd.surface_path(tmp_path, AS_OF)
    sha = vd.save_surfaces(path, reading)
    assert len(sha) == 64
    model, option = vd.load_surfaces(path, AS_OF, vt.OPTION_NOTE)
    fresh = vd.reading(_store(), AS_OF, CFG, frozen, _weekly())
    for cached, new in ((model, fresh.model), (option, fresh.option)):
        assert cached is not None
        assert new is not None
        np.testing.assert_array_equal(cached.touch, new.touch)
        np.testing.assert_array_equal(cached.finish, new.finish)
        np.testing.assert_array_equal(cached.levels_pct, new.levels_pct)
        assert cached.dates.equals(new.dates)
    with pytest.raises(DataError, match="no cached surface"):
        vd.load_surfaces(tmp_path / "missing.npz", AS_OF, "")


def test_payload_is_finite_json(reading: vd.Reading) -> None:
    body = vd.payload(reading, "ab" * 32)
    text = json.dumps(body, allow_nan=False)
    assert '"surface_sha256": "' + "ab" * 32 in text
    assert [w["calendar_days"] for w in json.loads(text)["windows"]] == [9, 30, 93]


def test_check_surface(tmp_path: Path, reading: vd.Reading) -> None:
    path = vd.surface_path(tmp_path, AS_OF)
    sha = vd.save_surfaces(path, reading)
    entry: dict[str, JsonValue] = {"as_of": AS_OF.isoformat(), "payload": vd.payload(reading, sha)}
    vd.check_surface(path, entry)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(DataError, match="differs"):
        vd.check_surface(path, entry)
    path.unlink()
    with pytest.raises(DataError, match="no cached surface"):
        vd.check_surface(path, entry)


def test_93_day_range_is_withheld_and_logged_so(reading: vd.Reading) -> None:
    """Owner, 2026-12-18: the 93-day range is not shown (config `range_shown_calendar_days`)."""
    assert CFG.range_shown_calendar_days == (9, 30)
    by_days = {w.calendar_days: w for w in reading.windows}
    assert not by_days[93].range_shown
    assert by_days[93].low_variance is None
    assert by_days[93].high_variance is None
    assert by_days[9].range_shown
    body = json.loads(json.dumps(vd.payload(reading, "ab" * 32)))
    assert [w["range_shown"] for w in body["windows"]] == [True, True, False]
