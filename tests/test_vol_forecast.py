"""Volatility walk-forward, inputs and selection (spec/20.3-20.5; 3d step 4).

Synthetic data only. The selection cases are built so the answer follows from the
pre-registered rule (spec/decisions.md 2026-12-18), not from the code.
"""

import math
from dataclasses import replace
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.conventions.calendar import trading_days, weekly_grid
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.volatility import forecast as fc
from second_derivative.volatility.config import load_volatility_config

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
CFG = load_volatility_config()


# ---- inputs ------------------------------------------------------------------------------


def _row(series: str, period: str, available: str, value: float) -> dict[str, object]:
    return {
        "series_id": series,
        "period_date": pd.Timestamp(period),
        "available_at": pd.Timestamp(available, tz="America/New_York"),
        "value": value,
        "vintage": pd.NaT,
        "source": "test",
    }


def test_implied_known_splices_respects_publication_and_staleness() -> None:
    con = connect(":memory:")
    rows = [
        _row(fc.VXO_SERIES, "1989-12-28", "1989-12-29 18:00", 20.0),
        # Revised later: not known before its own publication.
        _row(fc.VXO_SERIES, "1989-12-28", "1990-01-10 18:00", 21.0),
        _row(fc.VIX_SERIES, "1990-01-02", "1990-01-03 18:00", 17.0),
        _row(fc.VIX_SERIES, "1990-01-10", "1990-01-11 18:00", 19.0),
    ]
    write_observations(con, pd.DataFrame(rows), NOW)
    dates = pd.DatetimeIndex(["1989-12-28", "1989-12-29", "1990-01-02", "1990-01-03", "1990-01-09"])
    out = fc.implied_known(con, dates)
    # 28 Dec: VXO for the 28th not yet published (next day). 29 Dec: 20. 2 Jan: still VXO 20
    # (VIX for the 2nd comes out on the 3rd). 3 Jan: VIX 17. 9 Jan: VIX of the 2nd is 7 days
    # old: stale.
    assert np.isnan(out["implied_pct"].iloc[0])
    assert out["implied_pct"].iloc[1:4].tolist() == [20.0, 20.0, 17.0]
    assert out["proxy"].iloc[1:4].tolist() == [True, True, False]
    assert np.isnan(out["implied_pct"].iloc[4])


def test_event_counts_known_and_in_window() -> None:
    events = pd.DataFrame(
        {
            "day": pd.DatetimeIndex(["1995-12-29", "1996-01-05", "1996-01-12", "1996-01-20"]),
            "known": pd.DatetimeIndex(
                ["1995-01-01 00:00", "1996-01-01 00:00", "1996-01-01 00:00", "1996-01-01 00:00"]
            ).tz_localize("America/New_York"),
        }
    )
    dates = pd.DatetimeIndex(["1995-12-27", "1996-01-02", "1996-01-05"])
    # 27 Dec 1995, window to 5 Jan: 29 Dec counts; 5 Jan is not known until 1 Jan 1996.
    # 2 Jan, window to 11 Jan: the 5th. 5 Jan, window (5th, 14th]: the 12th.
    assert fc.event_counts(events, dates, 9).tolist() == [1.0, 1.0, 1.0]
    assert fc.event_counts(events, pd.DatetimeIndex(["1996-01-02"]), 30).tolist() == [3.0]


def test_weekly_frame_and_carry() -> None:
    weeks = pd.DatetimeIndex(weekly_grid(date(1995, 1, 1), date(1995, 6, 30)))
    crs = pd.Series(np.arange(len(weeks), dtype="float64"), index=weeks)
    states = pd.Series(["expansion"] * len(weeks), index=weeks, dtype=object)
    states.iloc[:2] = None
    states.iloc[5] = "decline"
    states.iloc[6] = "capitulation"
    mood = pd.Series(40.0, index=weeks)
    frame = fc.weekly_frame(crs, states, mood)
    assert np.isnan(frame["regime_stressed"].iloc[0])
    assert frame["regime_stressed"].iloc[4:8].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert np.isnan(frame["crs_slope_13w"].iloc[12])
    assert frame["crs_slope_13w"].iloc[13] == pytest.approx(13.0)
    # Carry: the Friday's row on the following Thursday; nothing 11 days after the last week.
    thursday = weeks[3] + pd.Timedelta(days=6)
    late = weeks[-1] + pd.Timedelta(days=11)
    carried = fc.carry_weekly(
        frame, pd.DatetimeIndex([weeks[0] - pd.Timedelta(days=1), thursday, late])
    )
    assert carried["crs"].iloc[1] == pytest.approx(3.0)
    assert carried.iloc[[0, 2]].isna().all().all()


# ---- synthetic walk-forward --------------------------------------------------------------


def _synthetic(seed: int = 3) -> tuple[fc.Inputs, pd.DatetimeIndex]:
    """GJR returns 1984-1999; implied = the true conditional volatility plus a premium and
    noise; flat weekly inputs; no events."""
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex(trading_days(date(1984, 1, 3), date(1999, 12, 31)))
    n = len(days)
    sigma2 = np.empty(n)
    r = np.empty(n)
    s2 = 1.0
    for t in range(n):
        sigma2[t] = s2
        r[t] = math.sqrt(s2) * rng.standard_t(6) / math.sqrt(1.5)
        s2 = 0.02 + (0.03 + 0.1 * (r[t] < 0)) * r[t] ** 2 + 0.88 * s2
    returns = pd.Series(r[1:] / 100.0, index=days[1:])
    implied = pd.DataFrame(
        {
            "implied_pct": np.sqrt(252 * sigma2) * 1.15 * np.exp(rng.normal(0, 0.05, n)),
            "proxy": days < fc.VIX_START,
        },
        index=days,
    )
    weeks = pd.DatetimeIndex(weekly_grid(date(1984, 1, 1), date(1999, 12, 31)))
    weekly = pd.DataFrame(
        {
            "crs": 50 + 10 * np.sin(np.arange(len(weeks)) / 10),
            "crs_slope_13w": rng.normal(0, 5, len(weeks)),
            "regime_stressed": (rng.uniform(size=len(weeks)) < 0.2).astype(float),
            "mood": 50 + rng.normal(0, 10, len(weeks)),
        },
        index=weeks,
    )
    events = pd.DataFrame(
        {"day": pd.DatetimeIndex([]), "known": pd.DatetimeIndex([]).tz_localize("America/New_York")}
    )
    inputs = fc.Inputs(date(1999, 12, 31), returns, implied, weekly, events)
    return inputs, days[days >= pd.Timestamp("1985-01-01")]


@pytest.fixture(scope="module")
def synthetic_run() -> tuple[fc.Inputs, pd.DatetimeIndex, fc.WalkForward]:
    inputs, sessions = _synthetic()
    return inputs, sessions, fc.walk_forward(inputs, CFG, sessions, first_year=1990, last_year=1993)


def test_walk_forward_shapes_and_refits(synthetic_run) -> None:  # type: ignore[no-untyped-def]
    _, _, wf = synthetic_run
    assert sorted(wf.fits) == [1990, 1991, 1992, 1993]
    frame = wf.forecasts[30]
    assert frame.index.min() == pd.Timestamp("1990-01-02")
    assert frame.index.max() < pd.Timestamp("1994-01-01")
    for model in ("vol_rw", "vol_ewma", "vol_garch", "vol_implied", "vol_har", "vol_har_iv_x"):
        assert frame[f"{model}:median"].notna().all(), model
    # Ranges start two years after each model's first refit: none in 1990-1991 for implied.
    assert ("vol_implied", 30) not in wf.fits[1991].ranges
    assert ("vol_implied", 30) in wf.fits[1992].ranges
    # Mean forecasts sit above medians for the fitted rungs (half-variance correction).
    assert (frame["vol_har:mean"] > frame["vol_har:median"]).all()
    # The implied rung learns to strip the premium: its slope is positive.
    assert wf.fits[1993].rungs[("vol_implied", 30)].coefficients["log_implied_var"] > 0.5


def test_fits_use_only_windows_ended_before_the_refit(synthetic_run) -> None:  # type: ignore[no-untyped-def]
    """Changing every return from 1992-01-01 on leaves the 1992 fit unchanged: its training
    windows ended before that day."""
    inputs, sessions, wf = synthetic_run
    shaken = inputs.returns.where(
        inputs.returns.index < pd.Timestamp("1992-01-01"), inputs.returns * 1.7
    )
    other = fc.walk_forward(replace(inputs, returns=shaken), CFG, sessions, 1990, 1992)
    for key, fitted in wf.fits[1992].rungs.items():
        assert other.fits[1992].rungs[key] == fitted, key
    assert other.fits[1992].garch == wf.fits[1992].garch
    # Sanity: the 1993 inputs did move, so the test can see a change.
    assert other.forecasts[30]["vol_rw:median"].iloc[-1] != pytest.approx(
        wf.forecasts[30].loc[other.forecasts[30].index[-1], "vol_rw:median"]
    )


def test_same_numbers_as_of_one_date(synthetic_run) -> None:  # type: ignore[no-untyped-def]
    """`predict` with only the data known on a date gives the walk-forward's row (§2 rule 6)."""
    inputs, _, wf = synthetic_run
    as_of = pd.Timestamp("1992-06-15")
    known = replace(
        inputs,
        data_end=as_of.date(),
        returns=inputs.returns[inputs.returns.index <= as_of],
        implied=inputs.implied[inputs.implied.index <= as_of],
        weekly=inputs.weekly[inputs.weekly.index <= as_of],
    )
    live = fc.predict(wf.fits[1992], known, pd.DatetimeIndex([as_of]), CFG)
    for days in CFG.windows_calendar_days:
        row = wf.forecasts[days].loc[[as_of]].drop(columns="target")
        pd.testing.assert_frame_equal(live[days][row.columns], row, check_freq=False)


# ---- selection ---------------------------------------------------------------------------

MODELS = (*fc.LADDER, *fc.BRANCHES)


def _frame(scale: dict[str, float], seed: int = 5, n: int = 2500) -> pd.DataFrame:
    """Target and mean forecasts; model m forecasts target x exp(noise x scale[m]): a smaller
    scale is a better forecast."""
    rng = np.random.default_rng(seed)
    index = pd.DatetimeIndex(trading_days(date(1990, 1, 2), date(2000, 12, 31))[:n])
    target = np.exp(rng.normal(-3.5, 0.4, n))
    cols = {"target": target}
    for m in MODELS:
        cols[f"{m}:mean"] = target * np.exp(rng.normal(0, scale.get(m, 1.0), n))
    return pd.DataFrame(cols, index=index)


def test_select_climbs_to_har_iv() -> None:
    scales = {
        "vol_rw": 1.0,
        "vol_ewma": 0.9,
        "vol_garch": 0.8,
        "vol_implied": 0.6,
        "vol_har": 0.5,
        "vol_har_iv": 0.3,
        "vol_har_iv_mood": 0.5,
        "vol_har_iv_x": 0.5,
    }
    sel = fc.select(_frame(scales), 30)
    assert sel.published == "vol_har_iv"
    assert not sel.adds_nothing


def test_select_branch_with_lower_loss_wins() -> None:
    scales = {
        "vol_implied": 0.6,
        "vol_har": 0.5,
        "vol_har_iv": 0.4,
        "vol_har_iv_mood": 0.25,
        "vol_har_iv_x": 0.15,
    }
    assert fc.select(_frame(scales), 30).published == "vol_har_iv_x"


def test_select_falls_back_to_implied() -> None:
    # vol_har_iv beats vol_har, but neither beats vol_implied.
    scales = {
        "vol_implied": 0.3,
        "vol_har": 0.9,
        "vol_har_iv": 0.5,
        "vol_har_iv_mood": 0.7,
        "vol_har_iv_x": 0.7,
    }
    sel = fc.select(_frame(scales), 30)
    assert sel.candidate == "vol_har_iv"
    assert sel.published == "vol_implied"
    assert sel.adds_nothing


def test_select_never_publishes_a_realised_only_rung() -> None:
    # Only GARCH beats the rung below it; each rung above is worse than the one under it.
    scales = {
        "vol_rw": 1.0,
        "vol_ewma": 1.0,
        "vol_garch": 0.4,
        "vol_implied": 0.5,
        "vol_har": 0.55,
        "vol_har_iv": 0.6,
        "vol_har_iv_mood": 0.65,
        "vol_har_iv_x": 0.65,
    }
    sel = fc.select(_frame(scales), 30)
    assert sel.candidate == "vol_garch"
    assert sel.published == "vol_implied"


def test_select_uses_rows_from_1990_with_every_model() -> None:
    frame = _frame({})
    frame.loc[frame.index[:10], "vol_har_iv_x:mean"] = np.nan
    assert fc.select(frame, 9).n_rows == len(frame) - 10


def test_select_ignores_rows_before_1990() -> None:
    frame = _frame({})
    early = frame.iloc[:50].set_axis(
        pd.DatetimeIndex(trading_days(date(1989, 1, 3), date(1989, 6, 30))[:50])
    )
    assert fc.select(pd.concat([early, frame]), 9).n_rows == len(frame)
