"""Custom transform added with wave 1, batch 7 (spec/08 §8.4): the Kelly-Malamud-Zhou (2024)
random-feature timing model, checked against the paper's primal formula written out month by
month, plus the invariances its scaling implies and the no-look-ahead property."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import DataError
from second_derivative.indicators.custom import rff_timing


def _panel(n: int, seed: int, k: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1926-01-01", periods=n, freq="MS")
    cols = {"ret": rng.normal(0.008, 0.05, n), "rfree": np.full(n, 0.003)}
    for j in range(k):  # persistent predictors, like the valuation ratios
        cols[f"x{j}"] = 1.0 + np.cumsum(rng.normal(0, 0.1, n))
    return pd.DataFrame(cols, index=idx)


def _paper_reference(
    panel: pd.DataFrame,
    window: int,
    p: int,
    gamma: float,
    z: float,
    sets: int,
    seed: int,
    min_months: int,
) -> pd.Series:
    """KMZ section V: S_t = [sin(gamma w'G_t), cos(gamma w'G_t)], w ~ N(0, I); each feature
    scaled by its training-window standard deviation; beta = (zI + S'S/T)^-1 S'R/T (primal,
    P x P); forecast S_t'beta; averaged over `sets` draws."""
    ex = (panel["ret"] - panel["rfree"]).to_numpy()
    preds = panel.drop(columns="rfree").to_numpy()
    n, d = preds.shape
    rng = np.random.default_rng(seed)
    draws = [rng.standard_normal((p // 2, d)) for _ in range(sets)]
    out = {}
    for t in range(window, n):
        if t - window + 1 < 12:
            continue  # each target return is scaled by the 12 returns before it
        g = np.full((window + 1, d), np.nan)
        for r, s in enumerate(range(t - window, t + 1)):
            if s + 1 < min_months:
                break
            g[r] = preds[s] / preds[: s + 1].std(axis=0, ddof=1)  # expanding, up to s
        if np.isnan(g).any():
            continue
        y = np.array([ex[s + 1] / ex[s + 1 - 12 : s + 1].std(ddof=1)
                      for s in range(t - window, t)])  # fmt: skip
        total = 0.0
        for w in draws:
            a = gamma * g @ w.T
            f = np.concatenate([np.sin(a), np.cos(a)], axis=1)
            sd = f[:window].std(axis=0, ddof=1)
            f = f / sd
            s_train, s_now = f[:window], f[window]
            beta = np.linalg.solve(z * np.eye(p) + s_train.T @ s_train / window,
                                   s_train.T @ y / window)  # fmt: skip
            total += s_now @ beta
        out[panel.index[t]] = total / sets
    return pd.Series(out, dtype="float64")


def test_rff_timing_matches_the_papers_formula() -> None:
    panel = _panel(70, seed=3)
    got = rff_timing(panel, window=6, features=8, gamma=2.0, ridge=0.5, sets=3, seed=11,
                     min_months=12)  # fmt: skip
    want = _paper_reference(panel, 6, 8, 2.0, 0.5, 3, 11, 12)
    assert len(want) > 30
    pd.testing.assert_series_equal(got, want, check_freq=False, check_names=False, rtol=1e-9)


def test_rff_timing_does_not_depend_on_units() -> None:
    # predictors are divided by their own standard deviation and returns by theirs, so
    # rescaling any input (percent instead of decimals) leaves the forecast unchanged
    panel = _panel(60, seed=5)
    args: dict[str, Any] = {"window": 12, "features": 40, "gamma": 2.0, "ridge": 10.0,
                            "sets": 2, "seed": 1, "min_months": 12}  # fmt: skip
    base = rff_timing(panel, **args)
    rescaled = panel.assign(ret=panel["ret"] * 100, rfree=panel["rfree"] * 100,
                            x0=panel["x0"] * 7.0)  # fmt: skip
    pd.testing.assert_series_equal(rff_timing(rescaled, **args), base, rtol=1e-8)
    assert not base.equals(rff_timing(panel, **{**args, "seed": 2}))  # the draws matter


def test_rff_timing_heavy_shrinkage_shrinks_the_forecast() -> None:
    panel = _panel(60, seed=7)
    args: dict[str, Any] = {
        "window": 12,
        "features": 40,
        "gamma": 2.0,
        "sets": 1,
        "seed": 1,
        "min_months": 12,
    }
    light, heavy = rff_timing(panel, ridge=1.0, **args), rff_timing(panel, ridge=1e6, **args)
    assert heavy.abs().max() < light.abs().max() / 1000


def test_rff_timing_bad_arguments() -> None:
    panel = _panel(40, seed=1)
    for bad in ({"features": 7}, {"window": 1}, {"ridge": 0.0}, {"sets": 0}, {"gamma": -1.0}):
        args: dict[str, Any] = {"window": 12, "features": 8, "gamma": 2.0, "ridge": 1.0,
                                "sets": 1, "seed": 1, "min_months": 12, **bad}  # fmt: skip
        with pytest.raises(DataError):
            rff_timing(panel, **args)
    with pytest.raises(DataError, match="rfree"):
        rff_timing(panel.drop(columns="rfree"), 12, 8, 2.0, 1.0, 1, 1, 12)


@settings(max_examples=25, deadline=None)
@given(st.integers(50, 90), st.integers(0, 10_000), st.data())
def test_rff_timing_never_looks_ahead(n: int, seed: int, data: st.DataObject) -> None:
    panel = _panel(n, seed)
    panel.iloc[: n // 5, 2] = np.nan  # a predictor that starts late
    k = data.draw(st.integers(1, n))
    args: dict[str, Any] = {"window": 12, "features": 16, "gamma": 2.0, "ridge": 5.0,
                            "sets": 2, "seed": 9, "min_months": 12}  # fmt: skip
    full = rff_timing(panel, **args)
    end = panel.index[k - 1]
    pd.testing.assert_series_equal(full[full.index <= end], rff_timing(panel.iloc[:k], **args),
                                   check_freq=False)  # fmt: skip
