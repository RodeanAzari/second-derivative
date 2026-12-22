"""Relative movement of each holding (phase 3c-ii step 4).

What must hold (spec/09c "Relative-movement analysis"): betas match a hand-built return series;
the shrunk beta is Vasicek's posterior mean, so a short history is pulled toward its sector
further than a long one; downside and crisis betas use only the market's down weeks and its
10%+ declines; capture ratios are geometric (Morningstar's definition), not arithmetic; a
holding counts in a decline only if it traded before the peak; nothing after the as-of date
changes a result; and the command prints holdings to the terminal but logs no ticker.
Tickers are made up.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative import cli
from second_derivative.errors import DataError
from second_derivative.ingest import files
from second_derivative.ingest.raw import Download
from second_derivative.portfolio import returns as pr
from second_derivative.positions import history, vault
from second_derivative.positions import relative as rel
from second_derivative.positions.model import Account, Position, Snapshot
from second_derivative.store.asof import lag_floor_days, write_observations
from second_derivative.store.schema import connect

SECRET = vault.new_key()


def fridays(n: int, start: str = "2015-01-02") -> pd.DatetimeIndex:
    """One return per week, on its Friday: `weekly` then leaves each value unchanged."""
    return pd.date_range(start, periods=n, freq="W-FRI")


def noise(n: int, sd: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, sd, n)


def test_weekly_compounds_daily_returns_into_weeks_ending_friday() -> None:
    days = pd.DatetimeIndex(["2015-01-05", "2015-01-06", "2015-01-07", "2015-01-08",
                             "2015-01-09", "2015-01-12"])  # fmt: skip
    got = rel.weekly(pd.Series([0.01] * 5 + [0.02], index=days))
    assert list(got.index) == [pd.Timestamp("2015-01-09"), pd.Timestamp("2015-01-16")]
    assert got.tolist() == pytest.approx([1.01**5 - 1.0, 0.02])


def test_shrink_is_vasiceks_posterior_mean() -> None:
    # Weight on the estimate = prior_sd^2 / (prior_sd^2 + se^2).
    assert rel.shrink(2.0, 0.5, 1.0, 0.5) == pytest.approx(1.5)
    assert rel.shrink(2.0, 1.0, 1.0, 0.5) == pytest.approx(0.2 * 2.0 + 0.8 * 1.0)
    assert rel.shrink(2.0, 0.0, 1.0) == pytest.approx(2.0)  # no noise: the estimate stands


def test_capture_ratios_are_geometric_means_over_the_benchmarks_up_or_down_weeks() -> None:
    bench = pd.Series([0.10, 0.05] * 4 + [-0.10, -0.05] * 4)
    held = pd.Series([0.20, 0.10] * 4 + [-0.05, -0.10] * 4)
    # Up weeks: (1.2*1.1)^(1/2)-1 over (1.1*1.05)^(1/2)-1 = 1.9932 (arithmetic would give 2.0).
    assert rel.capture(held, bench, up=True) == pytest.approx(
        (1.32**0.5 - 1.0) / (1.155**0.5 - 1.0), abs=1e-12)  # fmt: skip
    assert rel.capture(held, bench, up=False) == pytest.approx(1.0)  # 0.95*0.90 both ways
    assert rel.capture(held[:6], bench[:6], up=True) is None  # fewer than 8 up weeks


def test_betas_match_a_hand_built_holding() -> None:
    n = 156
    m = pd.Series(noise(n, 0.02, 1), index=fridays(n))
    s = m + noise(n, 0.01, 2)
    eps = noise(n, 0.001, 3)
    held = 0.001 + m + 1.3 * (s - m) + eps
    sp500 = (1.0 + m).cumprod() * 100.0
    r = rel.relative(held, m, s, sp500, date(2030, 1, 1), prior_beta=1.0)
    assert r.weeks == n
    assert r.beta_sector_raw == pytest.approx(1.3, abs=0.02)
    assert r.beta_market_2f == pytest.approx(1.0, abs=0.02)
    assert r.idio_vol == pytest.approx(0.001 * 52**0.5, rel=0.2)
    assert r.beta_market_se is not None
    assert r.beta_market_se > 0
    exact = rel.relative(0.002 + 1.5 * m, m, None, sp500, date(2030, 1, 1))
    assert exact.beta_market_raw == pytest.approx(1.5)
    assert exact.beta_market == pytest.approx(1.5)  # no noise, nothing to shrink
    assert exact.beta_sector is None
    assert exact.up_capture_sector is None


def test_downside_beta_uses_only_the_markets_down_weeks() -> None:
    n = 156
    m = pd.Series(noise(n, 0.02, 4), index=fridays(n))
    held = pd.Series(np.where(m < 0.0, 2.0 * m, 0.5 * m), index=m.index)
    r = rel.relative(held, m, None, (1.0 + m).cumprod(), date(2030, 1, 1))
    assert r.downside_beta == pytest.approx(2.0)
    assert 0.5 < r.beta_market_raw < 2.0


def test_shrinkage_pulls_a_short_history_toward_its_sector_further_than_a_long_one() -> None:
    n = 156
    m = pd.Series(noise(n, 0.02, 5), index=fridays(n))
    held = 2.0 * m + noise(n, 0.04, 6)
    sp500 = (1.0 + m).cumprod()
    pull = {}
    for weeks in (30, 156):
        r = rel.relative(held.iloc[-weeks:], m, None, sp500, date(2030, 1, 1), prior_beta=0.8)
        assert min(0.8, r.beta_market_raw) < r.beta_market < max(0.8, r.beta_market_raw)
        assert r.beta_market == pytest.approx(rel.shrink(r.beta_market_raw, r.beta_market_se, 0.8))
        pull[weeks] = (r.beta_market_raw - r.beta_market) / (r.beta_market_raw - 0.8)
    assert pull[30] > 2 * pull[156]


def test_betas_use_the_last_three_years_only() -> None:
    m = pd.Series(noise(256, 0.02, 13), index=fridays(256))
    held = pd.Series(np.where(np.arange(256) < 100, 0.5, 2.0), index=m.index) * m
    r = rel.relative(held, m, None, (1.0 + m).cumprod(), date(2030, 1, 1))
    assert r.weeks == rel.WINDOW_WEEKS
    assert r.beta_market_raw == pytest.approx(2.0)
    assert r.first == m.index[0].date()  # crisis statistics still use the whole history


def test_drawdown_inside_a_decline_is_measured_from_the_holdings_own_high() -> None:
    m = crash_path()
    m.iloc[121], m.iloc[122] = -0.10, -1.0 + 0.8 / 0.9  # two-day 20% fall
    m.iloc[123:] = [0.02, -0.005] * ((len(m) - 123) // 2) + [0.02] * ((len(m) - 123) % 2)
    held = 1.5 * m
    held.iloc[121], held.iloc[122] = 0.10, -0.40  # up 10% then down 40%
    (e,) = rel.relative(held, m, None, history_close(m), date(2030, 1, 1)).episodes
    assert e.market_return == pytest.approx(-0.20)
    assert e.holding_return == pytest.approx(1.1 * 0.6 - 1.0)
    assert e.holding_drawdown == pytest.approx(0.40)


def test_a_short_history_is_not_measured() -> None:
    m = pd.Series(noise(25, 0.02, 7), index=fridays(25))
    with pytest.raises(DataError, match="25 week"):
        rel.relative(m, m, None, (1.0 + m).cumprod(), date(2030, 1, 1))


def crash_path(after: int = 60) -> pd.Series:
    """Daily market returns: a steady rise, a one-day 20% fall, then the rise again (a 10%
    bounce comes about 30 days later)."""
    up = [0.01, -0.005] * 60  # ends on a down day: make the crash follow an up day
    days = pd.bdate_range("2015-01-05", periods=len(up) + 2 + after)
    path = [*up, 0.01, -0.20] + [0.01, -0.005] * (after // 2)
    return pd.Series(path[: len(days)], index=days)


def test_a_decline_gives_the_holdings_fall_ratio_and_drawdown() -> None:
    m = crash_path()
    held = 1.5 * m
    sp500 = history_close(m)
    r = rel.relative(held, m, m, sp500, date(2030, 1, 1))
    (e,) = r.episodes
    assert e.trough == m.index[121].date()
    assert e.peak == m.index[120].date()
    assert e.market_depth == pytest.approx(0.20)
    assert e.market_return == pytest.approx(-0.20)
    assert e.holding_return == pytest.approx(-0.30)
    assert e.holding_drawdown == pytest.approx(0.30)
    assert not e.ongoing
    assert r.crisis_ratio_market == pytest.approx(1.5)
    assert r.crisis_ratio_sector == pytest.approx(1.5)
    assert r.sector_episodes == 1
    assert "fell 1.5x as much as the S&P 500" in rel.sentence(r, "S&P 500", "XLK")
    assert "1.5x as much as XLK in its 1 decline of 10%+" in rel.sentence(r, "S&P 500", "XLK")


def test_a_holding_listed_after_the_peak_has_no_episode() -> None:
    m = crash_path(after=200)
    late = (1.5 * m).iloc[121:]  # first return on the crash day: no close before the peak
    r = rel.relative(late, m, None, history_close(m), date(2030, 1, 1))
    assert r.episodes == ()
    assert r.crisis_ratio_market is None
    assert "no S&P 500 decline" in rel.sentence(r, "S&P 500", None)


def test_a_decline_without_a_10pct_bounce_is_ongoing() -> None:
    m = crash_path(after=4)
    stretch = pd.concat(
        [pd.Series(noise(150, 0.01, 8), index=pd.bdate_range("2014-06-02", periods=150)), m]
    )
    stretch = stretch[~stretch.index.duplicated()].sort_index()
    r = rel.relative(stretch, stretch, None, history_close(stretch), date(2030, 1, 1))
    assert r.episodes[-1].ongoing


def history_close(daily: pd.Series) -> pd.Series:
    return rel.wealth(daily) * 100.0


def test_sector_prior_is_the_sector_etfs_beta_and_1_without_history() -> None:
    sp = pd.Series(noise(156, 0.02, 9), index=fridays(156))
    assert rel.sector_prior(1.2 * sp, sp, date(2030, 1, 1)) == pytest.approx(1.2)
    assert rel.sector_prior(1.2 * sp.iloc[:20], sp, date(2030, 1, 1)) == 1.0


@settings(max_examples=25, deadline=None)
@given(cut=st.integers(min_value=40, max_value=160))
def test_no_look_ahead_data_after_the_as_of_date_never_changes_a_result(cut: int) -> None:
    """CLAUDE.md §2 rule 1: the full series and the series cut at the as-of date agree."""
    m = crash_path(after=200)
    m = pd.Series(m.to_numpy() + noise(len(m), 0.005, 10), index=m.index)
    s = m + noise(len(m), 0.004, 11)
    held = 1.4 * m + noise(len(m), 0.01, 12)
    sp = history_close(m)
    as_of = m.index[cut * 2].date()
    keep = m.index <= pd.Timestamp(as_of)
    try:
        full = rel.relative(held, m, s, sp, as_of, 0.9)
    except DataError:
        with pytest.raises(DataError):
            rel.relative(held[keep], m[keep], s[keep], sp[sp.index <= pd.Timestamp(as_of)],
                         as_of, 0.9)  # fmt: skip
        return
    cut_r = rel.relative(held[keep], m[keep], s[keep], sp[sp.index <= pd.Timestamp(as_of)],
                         as_of, 0.9)  # fmt: skip
    assert full == cut_r


def yahoo_csv(daily: pd.Series) -> bytes:
    rows = [f"{d:%Y-%m-%d},{c},{c},{c},{c},{c},1000,0.0,0.0\n"
            for d, c in history_close(daily).iloc[1:].items()]  # fmt: skip
    return ("Date,Open,High,Low,Close,Adj Close,Volume,Dividends,Stock Splits\n"
            + "".join(rows)).encode()  # fmt: skip


def test_cli_relative_prints_each_holding_and_logs_no_ticker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lag_floor_days("fred:DGS10")  # caches config/ (a relative path) before the chdir
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("POSITIONS_KEY", SECRET)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    acct = Account("a1", "CAD", "Individual", None)
    vault.save(Snapshot(date(2026, 12, 15), datetime(2026, 12, 16, 9, 0), (acct,), (
        Position("a1", "TECHQ", "STK", None, "NASDAQ", "USD", 10.0, 1.0, 5.0, 50.0, 1.0),
        Position("a1", "ODDQ", "STK", None, None, "USD", 10.0, 1.0, 5.0, 50.0, 1.0)), ()),
        data, SECRET)  # fmt: skip
    m = crash_path(after=200)
    prices = {"TECHQ": yahoo_csv(1.5 * m), history.TSX: yahoo_csv(0.5 * m)}
    monkeypatch.setattr(files, "fetch_yahoo", lambda t, actions=False: Download(
        "yahoo", f"{t}.csv", f"https://example.test/{t}", prices.get(t, yahoo_csv(m))))  # fmt: skip
    monkeypatch.setattr(history, "lookup_sector", lambda y: "XLK")
    assert cli.main(["positions", "factors", "--update"]) == 0

    market = connect(data / "second_derivative.duckdb")
    close = history_close(m)
    write_observations(market, pd.DataFrame({
        "series_id": pr.SP500, "period_date": close.index,
        "available_at": pd.Timestamp("2015-01-02", tz="UTC"), "value": close.to_numpy(),
        "vintage": pd.NaT, "source": "yahoo",
    }), datetime(2026, 12, 16, tzinfo=UTC))  # fmt: skip
    market.close()
    monkeypatch.setattr(pr, "asset_returns", lambda con, d: pd.DataFrame({"sp500": m}))
    capsys.readouterr()
    assert cli.main(["positions", "relative", "--as-of", "2026-12-15"]) == 0
    out = capsys.readouterr().out
    techq = next(ln for ln in out.splitlines() if ln.strip().startswith("TECHQ"))
    # 1.5x the market every day; weekly compounding moves the weekly beta slightly off 1.5.
    assert float(techq.split()[2]) == pytest.approx(1.5, abs=0.03)
    assert "ODDQ" in out
    assert "not measured: no price source" in out
    assert "TECHQ: In the 1 S&P 500 decline of 10%+ it lived through it fell 1.5x" in out
    assert "not a tested forecast" in out
    logs = [ln for ln in out.splitlines() if ln.startswith("{")]
    rec = json.loads(next(ln for ln in logs if "positions relative" in ln))
    assert (rec["holdings"], rec["measured"]) == (2, 1)
    for ln in logs:
        for private in ("TECHQ", "ODDQ", "XLK", techq.split()[2]):
            assert private not in ln
