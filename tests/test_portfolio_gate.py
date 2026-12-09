"""Phase-3c-i gate (CLAUDE.md §13 phase 3c-i step 5; test design in spec/decisions.md
2026-12-08).

What must hold, from the design: origins are month-end trading days, non-overlapping per
horizon; the unconditioned forecast is the step-2 engine exactly as `engine.outlook` computes
it; the outcome is the worst drawdown of the realised returns after the origin close; the
conditioned weights make the weighted share of "S&P 500 fell 10%+" days equal the Correction
Risk probability and give no weight to days whose 12 months had not ended; nothing after an
origin changes its forecast; the gate rejects badly calibrated forecasts and accepts good ones.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from second_derivative.backtest import portfolio_gate as pg
from second_derivative.errors import DataError
from second_derivative.portfolio import engine as en
from second_derivative.portfolio import model as pm
from second_derivative.portfolio.config import ModelPortfolio

SMALL = en.EngineSettings(paths=2_000, min_history_days=100)


def _portfolio(pid: str, weights: dict[str, float], leverage: float = 1.0) -> ModelPortfolio:
    return ModelPortfolio(id=pid, name=pid, weights=weights, leverage=leverage, shown=True)


def test_origins_are_month_end_trading_days_and_horizons_do_not_overlap() -> None:
    days = pd.bdate_range("1990-01-01", "1990-12-31")
    o = pg.origin_dates(days, pd.Timestamp("1990-12-31"))
    assert list(o) == [days[days.month == m][-1] for m in range(1, 12)]  # December is the end
    assert len(pg.origin_dates(days, pd.Timestamp("1990-06-15"))) == 5
    months = {h: [m for m in range(1, 13) if pg.scheduled(pd.Timestamp(1990, m, 28), h)]
              for h in pg.HORIZON_MONTHS}  # fmt: skip
    assert months == {"1m": list(range(1, 13)), "3m": [3, 6, 9, 12], "6m": [6, 12], "1y": [12]}
    # Spacing in months is at least the horizon, so windows never overlap.
    for h, n in {"1m": 1, "3m": 3, "6m": 6, "1y": 12}.items():
        assert all(b - a >= n for a, b in zip(months[h], months[h][1:], strict=False))


def test_pinball_by_hand() -> None:
    # y = 0.2; quantiles 0.1, 0.15, 0.3 at levels 0.1, 0.5, 0.9:
    # 0.1 * 0.1 = 0.01; 0.5 * 0.05 = 0.025; (0.9 - 1) * (-0.1) = 0.01; mean 0.015.
    assert pg.pinball(0.2, [0.1, 0.15, 0.3]) == pytest.approx(0.015)
    assert pg.pinball(0.2, [0.2, 0.2, 0.2]) == 0.0


def test_condition_weights_hit_the_probability_and_skip_unknown_days() -> None:
    lab = np.array([1, 0, 0, 0, np.nan, 1, 0, 0])
    w, theta = pg.condition_weights(lab, 0.5)
    assert w.sum() == pytest.approx(1.0)
    assert w[4] == 0.0
    assert w[lab == 1].sum() == pytest.approx(0.5)
    assert theta == pytest.approx(np.log(0.5 * 5 / (0.5 * 2)))
    # The unweighted share of known days (2 of 7) gives theta 0: uniform over known days.
    w0, t0 = pg.condition_weights(lab, 2 / 7)
    assert t0 == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(w0[~np.isnan(lab)], 1 / 7)
    # With a kernel the share still matches, and zero-kernel days get nothing.
    k = np.array([1.0, 0.5, 0.0, 1.0, 1.0, 0.2, 1.0, 1.0])
    wk, _ = pg.condition_weights(lab, 0.3, k)
    assert wk[lab == 1].sum() == pytest.approx(0.3)
    assert wk[2] == 0.0
    assert wk[1] / wk[3] == pytest.approx(0.5)
    with pytest.raises(DataError, match="both outcomes"):
        pg.condition_weights(np.array([0.0, 0.0, np.nan]), 0.3)
    with pytest.raises(DataError, match="probability"):
        pg.condition_weights(lab, 1.0)


def test_correlation_kernel_is_one_at_todays_correlation_and_zero_before_it_is_known() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=600), rng.normal(size=600)
    k = pg.correlation_kernel(a, b, days=100)
    assert (k[:99] == 0.0).all()
    assert k[-1] == pytest.approx(1.0)
    assert ((k[99:] > 0) & (k[99:] <= 1.0)).all()
    c = pd.Series(a).rolling(100).corr(pd.Series(b)).to_numpy()
    assert k[300] == pytest.approx(np.exp(-(((c[300] - c[-1]) / 0.2) ** 2) / 2))
    with pytest.raises(DataError, match="not known"):
        pg.correlation_kernel(a[:50], b[:50], days=100)


def test_walk_drawdowns_match_the_normal_law_after_one_step_and_grow_with_time() -> None:
    walk = pg.walk_drawdowns(40_000, [1, 21, 63], np.random.default_rng(3))
    # After one step the fall below the high (0) is max(0, -Z): P(> 1) = P(Z > 1).
    assert np.mean(walk[1] > 1.0) == pytest.approx(norm.sf(1.0), abs=0.006)
    assert (walk[21] >= walk[1]).all()
    assert (walk[63] >= walk[21]).all()
    # Brownian scaling: the fall below the high grows with the square root of time (short
    # walks miss part of the fall between steps, so compare long ones).
    long = pg.walk_drawdowns(20_000, [630, 1890], np.random.default_rng(3))
    assert np.median(long[1890]) / np.median(long[630]) == pytest.approx(np.sqrt(3), rel=0.04)
    # One path against a brute-force reading of the definition.
    x = np.r_[0.0, np.cumsum(np.random.default_rng(0).standard_normal(50))]
    brute = max(x[: i + 1].max() - x[i] for i in range(51))
    assert pg.walk_drawdowns(1, [50], np.random.default_rng(0))[50][0] == pytest.approx(brute)


def test_trailing_vol_is_the_root_mean_square_of_log_returns() -> None:
    r = pd.Series([0.01, -0.01, 0.02, np.nan])
    assert pg.trailing_vol(r, 3) == pytest.approx(
        np.sqrt(np.mean(np.log1p([0.01, -0.01, 0.02]) ** 2))
    )
    assert np.isnan(pg.trailing_vol(r, 4))


def _assets(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1988-01-01", periods=n)
    return pd.DataFrame({"sp500": rng.standard_t(4, n) * 0.008,
                         "treasury_10y": rng.normal(0, 0.004, n),
                         "bill": np.full(n, 0.0002)}, index=days)  # fmt: skip


def test_engine_drawdowns_are_the_engine_as_built() -> None:
    assets = _assets(1_500, 1)
    p = _portfolio("p", {"sp500": 0.6, "treasury_10y": 0.4})
    as_of = assets.index[-1]
    out = en.outlook(assets[["sp500", "treasury_10y"]], p, 0.0, as_of.date(), SMALL, seed=5)
    hist = assets[["sp500", "treasury_10y"]].to_numpy()
    for name, h in en.HORIZONS.items():
        dd = pg.engine_drawdowns(hist, p, 0.0, as_of, h, SMALL, 5)[:, h - 1]
        for q, v in out.horizons[name].drawdown_quantiles.items():
            assert np.quantile(dd, q) == pytest.approx(v, abs=1e-15)


def _context(assets: pd.DataFrame, ports: list[ModelPortfolio], labels: pd.Series) -> pg.Context:
    ends = pd.Series(pd.DatetimeIndex(labels.index) + pd.DateOffset(months=12), index=labels.index)
    return pg.Context(
        realised={p.id: pm.portfolio_returns(assets, p, 1.5) for p in ports},
        labels=labels,
        label_ends=ends,
        walk=pg.walk_drawdowns(SMALL.paths, list(en.HORIZONS.values()), np.random.default_rng(1)),
        spread_pct_points=1.5,
        conditioned=tuple(p.id for p in ports),
        bonds=tuple(p.id for p in ports if "treasury_10y" in p.weights),
        settings=SMALL,
        seed=7,
    )


def test_forecast_origin_scores_due_horizons_and_ignores_data_after_the_origin() -> None:
    assets = _assets(2_200, 2)
    ports = [_portfolio("mix", {"sp500": 0.6, "treasury_10y": 0.4}),
             _portfolio("lev", {"sp500": 1.0}, 1.5)]  # fmt: skip
    lab = pd.Series(np.random.default_rng(5).random(len(assets)) < 0.3, index=assets.index)
    ctx = _context(assets, ports, lab.astype("float64"))
    origins = pg.origin_dates(pd.DatetimeIndex(assets.index), assets.index[-1])
    o = next(x for x in origins if x.month == 6 and x.year == 1992)
    known = assets.loc[:o]
    rows, notes = pg.forecast_origin(pg.OriginInput(o, known, 5.0, 0.4), ports, ctx)
    assert notes == []
    got = pd.DataFrame(rows)
    # June: 1m, 3m and 6m are due (1y only in December); all three variants per portfolio.
    assert sorted(set(got["horizon"])) == ["1m", "3m", "6m"]
    assert len(got) == 2 * 3 * 3
    # The outcome is the worst drawdown of the realised returns after the origin close.
    real = ctx.realised["mix"]
    after = real[real.index > o].to_numpy()[:63]
    value = np.cumprod(1 + after)
    expected = np.max(1 - value / np.maximum.accumulate(np.r_[1.0, value])[1:])
    row = got[(got["series"] == "mix") & (got["horizon"] == "3m") & (got["variant"] == "engine")]
    assert row["realised"].iloc[0] == pytest.approx(expected)
    # The quantiles are ordered and the pinball loss uses the first three.
    q = got[["q10", "q50", "q90", "q95"]].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all()
    # Changing everything after the origin moves outcomes, never forecasts.
    shocked = assets.copy()
    shocked.loc[shocked.index > o, "sp500"] = -0.03
    ctx2 = _context(shocked, ports, lab.astype("float64"))
    rows2, _ = pg.forecast_origin(pg.OriginInput(o, known, 5.0, 0.4), ports, ctx2)
    g2 = pd.DataFrame(rows2)
    assert np.array_equal(g2[["q10", "q50", "q90", "q95"]].to_numpy(), q)
    assert (g2["realised"].to_numpy() > got["realised"].to_numpy() - 1e-12).all()


def test_conditioning_raises_the_drawdowns_when_falls_are_made_likelier() -> None:
    # History where the "fell" days are followed by a crash-prone stretch: pushing the
    # probability up must raise the conditioned forecast's upper quantiles.
    rng = np.random.default_rng(8)
    n = 2_000
    calm, wild = rng.normal(0, 0.004, n), rng.normal(0, 0.02, n)
    regime = (np.arange(n) // 100) % 4 == 0
    days = pd.bdate_range("1965-01-01", periods=n)
    assets = pd.DataFrame({"sp500": np.where(regime, wild, calm), "bill": 0.0001}, index=days)
    lab = pd.Series(np.roll(regime, -5).astype("float64"), index=days)
    ports = [_portfolio("eq", {"sp500": 1.0})]
    ctx = _context(assets, ports, lab)
    o = pg.origin_dates(pd.DatetimeIndex(days), days[-1])[-14]
    o = pd.Timestamp(o)
    lo = pg.forecast_origin(pg.OriginInput(o, assets.loc[:o], 4.0, 0.05), ports, ctx)[0]
    hi = pg.forecast_origin(pg.OriginInput(o, assets.loc[:o], 4.0, 0.9), ports, ctx)[0]
    lo_f, hi_f = pd.DataFrame(lo), pd.DataFrame(hi)
    cond = lo_f["variant"] == "conditioned"
    assert cond.any()
    assert (hi_f.loc[cond, "q90"] > lo_f.loc[cond, "q90"]).all()
    # No look-ahead: labels of days whose 12 months end after the origin are not known then,
    # so changing them changes nothing.
    flipped = lab.copy()
    late = ctx.label_ends > o
    assert late.sum() > 200
    flipped[late] = 1.0 - flipped[late]
    again = pg.forecast_origin(pg.OriginInput(o, assets.loc[:o], 4.0, 0.9), ports,
                               _context(assets, ports, flipped))[0]  # fmt: skip
    assert again == hi


def _frame(hit_rate: float, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    origins = pd.date_range("1950-01-31", periods=n, freq="ME")
    for s in ("a", "b"):
        for h in pg.HORIZON_MONTHS:
            for o in origins:
                y = rng.random()
                q90 = y - 0.01 if rng.random() < hit_rate else y + 0.01
                for v in (pg.ENGINE, pg.VOL):
                    rows.append({"series": s, "variant": v, "origin": o, "horizon": h,
                                 "realised": y, "q10": q90 - 0.3, "q50": q90 - 0.1,
                                 "q90": q90, "q95": q90 + 0.05,
                                 "pinball": pg.pinball(y, [q90 - 0.3, q90 - 0.1, q90])
                                 + (0.001 * rng.random() if v == pg.VOL else 0.0)})  # fmt: skip
    return pd.DataFrame(rows)


def test_the_gate_accepts_calibrated_forecasts_and_rejects_miscalibrated_ones() -> None:
    good = pg.verdict(_frame(0.10, 200, 1), ["a", "b"])
    assert good.engine_met
    assert len(good.engine_tests) == 2 * 4 * 2
    bad = pg.verdict(_frame(0.30, 200, 1), ["a", "b"])
    assert not bad.engine_met
    assert bad.engine_tests.query("test == 'Kupiec'")["rejects"].all()
    assert not bad.cond_replaces  # no conditioned rows at all


def test_pooled_dm_sums_each_origins_horizons_and_finds_the_better_forecast() -> None:
    f = _frame(0.10, 120, 2)
    worse = f[f["variant"] == pg.VOL].copy()
    worse["variant"] = pg.COND
    worse["pinball"] = worse["pinball"] + np.random.default_rng(3).uniform(0, 0.02, len(worse))
    f = pd.concat([f, worse])
    d, p, n = pg.pooled_dm(f, "a", pg.ENGINE, pg.COND)
    assert d < 0
    assert p < 0.01
    assert n == 120
    d2, p2, _ = pg.pooled_dm(f, "a", pg.COND, pg.ENGINE)
    assert d2 == pytest.approx(-d)
    assert p2 > 0.99


def test_report_states_the_verdict() -> None:
    from datetime import datetime

    f = _frame(0.10, 60, 4)
    text = pg.build_report(f, {"a": "A", "b": "B"}, ["a"], ["b 1950-01-31: skipped"],
                           datetime(2026, 12, 8), "snap", "abc1234")  # fmt: skip
    assert "**Gate (§13): met.**" in text
    assert "not adopted; logged" in text
    assert "(reported, not deciding)" in text
    assert "b 1950-01-31: skipped" in text


def _engine_rows(series: str, horizon: str, realised: list[float], q90: float) -> pd.DataFrame:
    n = len(realised)
    return pd.DataFrame({
        "series": series, "variant": pg.ENGINE, "horizon": horizon,
        "origin": pd.date_range("1990-01-31", periods=n, freq="ME"),
        "realised": realised, "q10": 0.0, "q50": 0.0, "q90": q90, "q95": q90 + 0.01,
        "pinball": 0.0,
    })  # fmt: skip


def test_exceedance_note_reports_the_share_above_the_90th_and_flags_above_ten_percent() -> None:
    # 3 of 20 outcomes above the 90th percentile at 1m (15%: flagged); 1 of 10 at 3m (exactly 10%).
    # Rows out of horizon order (as the gate CSV has them): the note lists 1m before 3m.
    frame = pd.concat([
        _engine_rows("a", "3m", [0.2] + [0.05] * 9, 0.1),
        _engine_rows("a", "1m", [0.2] * 3 + [0.05] * 17, 0.1),
        _engine_rows("b", "1m", [0.2] + [0.05] * 9, 0.1),
    ])  # fmt: skip
    cs = pg.cells(frame, pg.ENGINE)
    assert pg.exceedance_note(cs, "a") == (
        "1-in-10 figure exceeded before 2000: 1m 15% of 20, 3m 10% of 10 "
        "(above 10%: bad cases may be understated)"
    )
    # Exactly 10% is not flagged; an outcome equal to the 90th percentile is not a hit.
    assert pg.exceedance_note(cs, "b") == "1-in-10 figure exceeded before 2000: 1m 10% of 10"
    ties = pg.cells(_engine_rows("c", "1m", [0.1] * 10, 0.1), pg.ENGINE)
    assert pg.exceedance_note(ties, "c") == "1-in-10 figure exceeded before 2000: 1m 0% of 10"
    assert pg.exceedance_note(cs, "missing") is None
