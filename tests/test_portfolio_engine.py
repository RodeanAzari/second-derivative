"""Unconditioned scenario engine (phase 3c-i step 2, spec/09c "Drawdown forecast method").

What must hold, from the method: a history of one repeated return can only produce that return
(so drawdowns are known exactly); the bootstrap keeps blocks of consecutive days of mean length
`mean_block_days`; i.i.d. history gives horizon volatility that grows with the square root of
time; a portfolio's worst drawdown is never smaller than its loss at the end; the same seed
gives the same outlook; nothing after the as-of date is used.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from second_derivative.errors import DataError
from second_derivative.portfolio import engine as en
from second_derivative.portfolio.config import ModelPortfolio

SMALL = en.EngineSettings(paths=2_000, min_history_days=100)


def _portfolio(weights: dict[str, float], leverage: float = 1.0) -> ModelPortfolio:
    return ModelPortfolio(id="p", name="p", weights=weights, leverage=leverage, shown=True)


def test_ewma_variance_by_hand() -> None:
    r = np.array([[0.01], [0.03], [-0.02], [0.04]])
    v = en.ewma_variance(r, 0.9, 2)
    assert np.isnan(v[:2]).all()
    assert v[2, 0] == pytest.approx((0.01**2 + 0.03**2) / 2)
    assert v[3, 0] == pytest.approx(0.9 * v[2, 0] + 0.1 * 0.02**2)
    assert v[4, 0] == pytest.approx(0.9 * v[3, 0] + 0.1 * 0.04**2)
    with pytest.raises(DataError, match="more than"):
        en.ewma_variance(r, 0.9, 4)
    with pytest.raises(DataError, match="zero variance"):
        en.ewma_variance(np.zeros((5, 1)), 0.9, 2)


def test_bootstrap_blocks_are_consecutive_days_of_the_stated_mean_length() -> None:
    idx = en.block_indices(500, 4_000, 300, 21.0, np.random.default_rng(1))
    cont = idx[:, 1:] == (idx[:, :-1] + 1) % 500
    # A new block starts with probability 1/21 (a random restart lands on the next day 1/500).
    assert 1 - cont.mean() == pytest.approx(1 / 21 * (1 - 1 / 500), rel=0.03)
    assert idx.min() >= 0
    assert idx.max() < 500
    every_day = en.block_indices(10, 100, 50, 1.0, np.random.default_rng(1))
    assert np.mean(every_day[:, 1:] == (every_day[:, :-1] + 1) % 10) == pytest.approx(0.1, abs=0.02)
    with pytest.raises(DataError, match="at least 1 day"):
        en.block_indices(10, 1, 5, 0.5, np.random.default_rng(1))


@pytest.mark.parametrize("r", [0.001, -0.002])
def test_a_history_of_one_repeated_return_reproduces_it_exactly(r: float) -> None:
    history = np.full((300, 1), r)
    sim = en.simulate_returns(history, 40, SMALL, np.random.default_rng(3))
    assert np.allclose(sim, r, rtol=0, atol=1e-15)
    out = en.summarise(sim[:, :, 0], {"h": 40})["h"]
    expected_dd = 0.0 if r > 0 else 1 - (1 + r) ** 40
    assert out.drawdown_quantiles[0.95] == pytest.approx(expected_dd, abs=1e-12)
    assert out.end_return_quantiles[0.5] == pytest.approx((1 + r) ** 40 - 1, abs=1e-12)


def test_iid_history_gives_square_root_of_time_volatility_and_reflection_drawdowns() -> None:
    rng = np.random.default_rng(7)
    sigma = 0.01
    history = rng.normal(0, sigma, (6_000, 1))
    settings = en.EngineSettings(paths=20_000, mean_block_days=1.0)
    sim = en.simulate_returns(history, 252, settings, np.random.default_rng(8))
    log_end = np.log1p(sim[:, :, 0]).sum(axis=1)
    assert log_end.std() == pytest.approx(sigma * np.sqrt(252), rel=0.05)
    # Reflection principle, which needs constant volatility (lambda near 1 keeps the path
    # volatility at the long-run level): P(running minimum of a driftless walk <= -a) =
    # 2 Phi(-a / s), with Broadie-Glasserman's shift of 0.5826 sigma for daily monitoring.
    flat = en.EngineSettings(paths=20_000, mean_block_days=1.0, ewma_lambda=0.9999)
    sim = en.simulate_returns(history, 252, flat, np.random.default_rng(9))
    s = float(np.log1p(sim[:, :, 0]).std())  # the paths' own daily volatility
    log_value = np.cumsum(np.log1p(sim[:, :, 0]) - np.log1p(sim[:, :, 0]).mean(), axis=1)
    a = 0.15
    observed = np.mean(log_value.min(axis=1) <= -a)
    expected = 2 * norm.cdf(-(a + 0.5826 * s) / (s * np.sqrt(252)))
    assert observed == pytest.approx(expected, abs=0.015)


def test_a_shock_is_standardised_by_the_volatility_known_the_evening_before() -> None:
    history = np.tile([[0.01], [-0.01]], (100, 1))
    history[150, 0] = -0.10
    z, _ = en.standardised(history, en.EngineSettings(warmup_days=60))
    # Every day before the shock had a volatility forecast of exactly 1%.
    assert z[150 - 60, 0] / z[149 - 60, 0] == pytest.approx(10.0, rel=1e-12)


def test_path_volatility_clusters_even_when_history_does_not() -> None:
    history = np.random.default_rng(3).normal(0, 0.01, (4_000, 1))
    settings = en.EngineSettings(paths=20_000, mean_block_days=1.0)
    sq = en.simulate_returns(history, 60, settings, np.random.default_rng(4))[:, :, 0] ** 2
    # A big day raises the next day's volatility through the EWMA recursion (1 - lambda = 6%).
    corr = np.corrcoef(sq[:, 30], sq[:, 31])[0, 1]
    assert corr > 0.03


def test_too_little_history_is_refused() -> None:
    history = np.random.default_rng(1).normal(0, 0.01, (200, 1))
    with pytest.raises(DataError, match="at least 756"):
        en.simulate_returns(history, 10, en.EngineSettings(paths=10), np.random.default_rng(1))


def test_portfolio_paths_drift_reset_and_pay_the_loan_by_hand() -> None:
    assets = np.array([[[0.10, 0.0], [0.10, 0.0], [0.0, 0.0]]])  # one path, two assets
    resets = np.array([True, False, False])
    got = en.portfolio_path_returns(assets, np.array([0.6, 0.4]), 1.0, 0.0, resets)
    assert got[0, 0] == pytest.approx(0.06)
    assert got[0, 1] == pytest.approx(0.06)  # reset to 60/40 at day 1's close
    no_reset = en.portfolio_path_returns(assets, np.array([0.6, 0.4]), 1.0, 0.0, ~resets)
    assert no_reset[0, 1] == pytest.approx(0.066 / 1.06)
    lev = en.portfolio_path_returns(np.array([[[0.02]]]), np.array([1.0]), 1.5, 0.001,
                                    np.array([False]))  # fmt: skip
    assert lev[0, 0] == pytest.approx(1.5 * 0.02 - 0.5 * 0.001)


def test_a_wiped_out_path_loses_everything_once_and_then_nothing() -> None:
    assets = np.array([[[-0.6], [0.3], [0.1]], [[0.01], [0.01], [0.01]]])
    got = en.portfolio_path_returns(assets, np.array([1.0]), 2.0, 0.0, np.array([True] * 3))
    assert got[0].tolist() == [-1.0, 0.0, 0.0]
    fall, value = en.drawdowns(got)
    assert fall[0, -1] == 1.0
    assert value[0, -1] == 0.0
    assert got[1, 0] == pytest.approx(0.02)


def test_drawdown_counts_the_start_as_a_high() -> None:
    fall, value = en.drawdowns(np.array([[-0.1, 0.2, -0.25]]))
    assert fall[0].tolist() == pytest.approx([0.1, 0.1, 1 - 0.9 * 1.2 * 0.75 / (0.9 * 1.2)])
    assert value[0, -1] == pytest.approx(0.9 * 1.2 * 0.75)


def test_month_ends_follow_the_nyse_calendar() -> None:
    got = en.future_month_ends(date(2020, 1, 29), 25)
    # 01-30, 01-31 (month end), then February: 02-28 is the 21st trading day after 01-29.
    assert got[1]
    assert not got[0]
    assert np.flatnonzero(got).tolist() == [1, 20]


def _assets(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1990-01-01", periods=n)
    return pd.DataFrame({"sp500": rng.standard_t(4, n) * 0.008,
                         "treasury_10y": rng.normal(0, 0.004, n)}, index=days)  # fmt: skip


def test_outlook_is_reproducible_ordered_and_never_below_the_end_loss() -> None:
    assets = _assets(1_500, 1)
    as_of = assets.index[-1].date()
    p = _portfolio({"sp500": 0.6, "treasury_10y": 0.4})
    a = en.outlook(assets, p, 0.0, as_of, SMALL, seed=5)
    b = en.outlook(assets, p, 0.0, as_of, SMALL, seed=5)
    assert a == b
    assert a.history_end == assets.index[-1]
    for h in a.horizons.values():
        qs = list(h.drawdown_quantiles.values())
        assert qs == sorted(qs)
        for q, (lo, hi) in h.drawdown_quantile_ranges.items():
            assert lo <= h.drawdown_quantiles[q] <= hi
        assert h.worst_5pct_average_drawdown >= h.drawdown_quantiles[0.95]
        assert h.drawdown_quantiles[0.95] >= -h.end_return_quantiles[0.05] - 1e-12
    # Worse with every horizon, and with leverage.
    p90 = [h.drawdown_quantiles[0.9] for h in a.horizons.values()]
    assert p90 == sorted(p90)
    lev = en.outlook(assets, _portfolio({"sp500": 1.0}, 1.5), 5.0, as_of, SMALL, seed=5,
                     excursion_pool=np.array([0.5]))  # fmt: skip
    one = en.outlook(assets, _portfolio({"sp500": 1.0}), 0.0, as_of, SMALL, seed=5)
    assert lev.horizons["1y"].drawdown_quantiles[0.9] > one.horizons["1y"].drawdown_quantiles[0.9]


def test_outlook_pathwise_worst_drawdown_is_at_least_the_end_loss() -> None:
    sim = en.simulate_returns(_assets(1_500, 2)[["sp500"]].to_numpy(), 63, SMALL,
                              np.random.default_rng(1))  # fmt: skip
    fall, value = en.drawdowns(sim[:, :, 0])
    assert (fall[:, -1] >= np.maximum(0.0, 1.0 - value[:, -1]) - 1e-12).all()


def test_outlook_refuses_data_after_the_as_of_date() -> None:
    assets = _assets(1_500, 1)
    as_of = assets.index[-10].date()
    with pytest.raises(DataError, match="after the as-of date"):
        en.outlook(assets, _portfolio({"sp500": 1.0}), 0.0, as_of, SMALL)
    # Truncated to the as-of date it runs, and later rows cannot matter.
    en.outlook(assets.loc[: pd.Timestamp(as_of)], _portfolio({"sp500": 1.0}), 0.0, as_of, SMALL)


def test_weighted_block_starts_follow_the_weights_and_leave_continuations_alone() -> None:
    # All weight on day 7: every block starts there, then runs on through 8, 9, ...
    w = np.zeros(50)
    w[7] = 1.0
    idx = en.block_indices(50, 1_000, 30, 5.0, np.random.default_rng(2), w)
    assert (idx[:, 0] == 7).all()
    starts = idx[:, 1:] != (idx[:, :-1] + 1) % 50
    assert (idx[:, 1:][starts] == 7).all()
    assert 1 - np.mean(~starts) == pytest.approx(1 / 5, rel=0.05)
    # Half the weight on each of two days: starts split evenly between them.
    w2 = np.zeros(50)
    w2[[3, 40]] = 0.5
    first = en.block_indices(50, 20_000, 1, 5.0, np.random.default_rng(2), w2)[:, 0]
    assert set(first) == {3, 40}
    assert np.mean(first == 3) == pytest.approx(0.5, abs=0.02)
    for bad in (np.ones(50), np.full(49, 1 / 49), np.r_[-0.1, np.full(49, 1.1 / 49)]):
        with pytest.raises(DataError, match="start weights"):
            en.block_indices(50, 10, 5, 5.0, np.random.default_rng(2), bad)


def test_no_weights_keeps_the_unconditioned_draws_unchanged() -> None:
    # The gate's unconditioned forecasts must be the engine as built: passing no weights draws
    # exactly what the engine drew before the weights existed (uniform integer starts).
    rng = np.random.default_rng(9)
    expected = np.empty((200, 40), dtype=np.int64)
    expected[:, 0] = rng.integers(0, 300, 200)
    for t in range(1, 40):
        new = rng.random(200) < 1.0 / 21.0
        expected[:, t] = np.where(new, rng.integers(0, 300, 200), (expected[:, t - 1] + 1) % 300)
    got = en.block_indices(300, 200, 40, 21.0, np.random.default_rng(9))
    assert np.array_equal(got, expected)
