"""Sector training scorecards (phase 3b step 4): the weekly sector features (once and replayed
paths against the live path), the sector inputs, the panel scorecard and the controls."""

from dataclasses import replace
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import features as ft
from second_derivative.backtest import sector_scorecards as ss
from second_derivative.backtest.sector_features import _live_one, sector_feature
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.registry import SECTOR, load_indicators, store_series_id
from second_derivative.indicators.schema import IndicatorSpec, SeriesRef, WindowSpec
from second_derivative.sectors import inputs as si
from second_derivative.sectors.registry import SectorConfig
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.validation import panel as pn
from second_derivative.validation import scorecard as sc

# --- weekly sector features --------------------------------------------------------------------

INDUSTRIES = ("Oil", "Coal")
CFG = SectorConfig(id="energy", name="Energy", industries=INDUSTRIES, live="XLE",
                   experimental=False)  # fmt: skip
DAYS = pd.bdate_range("1990-01-01", "1993-12-31")
MONTHS = pd.date_range("1990-01-01", "1993-12-01", freq="MS")
POSTED = pd.Timedelta(days=75)  # French's posting lag in the store


def _rows(series_id: str, values: pd.Series, lag: pd.Timedelta = POSTED) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": series_id,
            "period_date": values.index,
            "available_at": (
                pd.DatetimeIndex(values.index) + (lag + pd.Timedelta(hours=23))
            ).tz_localize("UTC"),
            "value": values.to_numpy(),
            "vintage": pd.NaT,
            "source": "synthetic",
        }
    )


def _store(seed: int = 0) -> object:
    rng = np.random.default_rng(seed)
    frames: dict[str, pd.Series] = {}
    for i, ind in enumerate(INDUSTRIES):
        frames[f"{si.DAILY}:{ind}"] = pd.Series(rng.normal(0.03, 1.0, len(DAYS)), index=DAYS)
        frames[f"{si.FIRMS}:{ind}"] = pd.Series(12.0 + i, index=MONTHS)
        frames[f"{si.SIZE}:{ind}"] = pd.Series(rng.uniform(50, 150, len(MONTHS)), index=MONTHS)
    # Monthly returns with and without dividends, and an industry outside the sector, for the
    # batch-4b crowding series (the market is every industry stored).
    for ind in (*INDUSTRIES, "Steel"):
        price = pd.Series(rng.normal(0.5, 4.0, len(MONTHS)), index=MONTHS)
        frames[f"{si.EX_DIV_MONTHLY}:{ind}"] = price
        frames[f"{si.VW_MONTHLY}:{ind}"] = price + rng.uniform(0.1, 0.5, len(MONTHS))
        if ind == "Steel":
            frames[f"{si.FIRMS}:{ind}"] = pd.Series(np.arange(20.0, 20.0 + len(MONTHS)), MONTHS)
            frames[f"{si.SIZE}:{ind}"] = pd.Series(rng.uniform(50, 150, len(MONTHS)), MONTHS)
    frames[f"{si.FACTORS}:Mkt-RF"] = pd.Series(rng.normal(0.02, 0.8, len(DAYS)), index=DAYS)
    frames[f"{si.FACTORS}:RF"] = pd.Series(0.01, index=DAYS)
    rows = [_rows(k, v) for k, v in frames.items()]
    gold = store_series_id(SeriesRef(provider="worldbank", series="gold"))
    assert gold is not None
    gold_values = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.03, len(MONTHS)))), index=MONTHS)
    rows.append(_rows(gold, gold_values, pd.Timedelta(days=20)))
    con = connect(":memory:")
    write_observations(con, pd.concat(rows, ignore_index=True), datetime(2026, 1, 1, tzinfo=UTC))
    return con


def _spec(spec_id: str, months: int = 12) -> IndicatorSpec:
    spec = load_indicators(scopes=SECTOR)[spec_id]
    return spec.model_copy(update={"min_history_months": months})


GRID = weekly_grid(date(1990, 1, 1), date(1993, 12, 31))


@pytest.mark.parametrize(
    ("spec_id", "path"),
    [
        ("sg__sector_drawdown_52_week_high", "once"),
        ("sg__relative_strength_s_p_500_3", "once"),  # sector and market inputs
        ("sg__explosive_price_test_sector_price", "replay"),  # reads the month in progress
        ("precious_miners__miners_gold_ratio", "replay"),  # sector input and a FRED-like one
        ("sg__dividend_yield_vs_market", "once"),  # monthly returns at their stamped time
        ("sg__net_issuance_12m", "once"),
        ("sg__firm_share_growth_3y", "once"),
        ("sg__market_value_share_z10y", "once"),
    ],
)
def test_the_weekly_sector_feature_equals_the_live_path_on_every_week(
    spec_id: str, path: str
) -> None:
    con = _store()
    spec = _spec(spec_id)
    if getattr(spec.transform, "function", None) == "bsadf":  #: shorter windows for 4 years of data
        short = spec.transform.model_copy(update={"params": {"min_months": 12, "max_months": 24}})
        spec = spec.model_copy(update={"transform": short})
    if spec_id in ss.BATCH2_INDICATORS and hasattr(spec.transform, "window"):  #: 4 years of data
        short = spec.transform.model_copy(update={"window": WindowSpec(periods=12)})
        spec = spec.model_copy(update={"transform": short})
    cfg = CFG if spec.scope == "sector_generic" else replace_id(CFG, "precious_miners")
    f = sector_feature(con, spec, cfg, GRID)  # type: ignore[arg-type]  # in-memory store
    assert f.path == path
    assert f.pct.notna().sum() > 20
    for i, d in enumerate(GRID):
        v, p = _live_one(con, spec, cfg, d)  # type: ignore[arg-type]
        for got, want in ((f.value.iloc[i], v), (f.pct.iloc[i], p)):
            assert (np.isnan(got) and np.isnan(want)) or got == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize(
    "spec_id", ["sg__sector_drawdown_52_week_high", "sg__dividend_yield_vs_market"]
)
def test_a_revised_release_is_read_only_from_the_week_it_came_out(
    spec_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (2026-12-24): the French release of 12 December 2026 revised past returns;
    computing once then used them on every earlier week and the check refused the sector."""
    monkeypatch.setattr(ft, "LATE_REVISIONS_FROM", date(1990, 1, 1))
    con = _store()
    spec = _spec(spec_id)
    if spec_id in ss.BATCH2_INDICATORS and hasattr(spec.transform, "window"):
        short = spec.transform.model_copy(update={"window": WindowSpec(periods=12)})
        spec = spec.model_copy(update={"transform": short})
    old = sector_feature(con, spec, CFG, GRID)  # type: ignore[arg-type]  # in-memory store
    out = date(1993, 9, 1)
    rows = []
    for ind in INDUSTRIES:
        for sid, when in ((si.DAILY, DAYS), (si.EX_DIV_MONTHLY, MONTHS)):
            again = when[(when.year == 1992) | ((when.year == 1993) & (when.month <= 5))]
            r = _rows(f"{sid}:{ind}", pd.Series(-2.0, index=again))
            rows.append(r.assign(available_at=pd.Timestamp(out, tz=UTC)))
    write_observations(con, pd.concat(rows), datetime(2026, 1, 2, tzinfo=UTC))  # type: ignore[arg-type]
    f = sector_feature(con, spec, CFG, GRID)  # type: ignore[arg-type]
    before = np.array([d < out for d in GRID])
    np.testing.assert_array_equal(f.value[before], old.value[before])
    assert not np.allclose(f.value[~before], old.value[~before], equal_nan=True)
    for i, d in enumerate(GRID):
        if before[i] and i % 8:
            continue
        v, p = _live_one(con, spec, CFG, d)  # type: ignore[arg-type]
        np.testing.assert_allclose((f.value.iloc[i], f.pct.iloc[i]), (v, p), rtol=1e-9)


def replace_id(cfg: SectorConfig, sector_id: str) -> SectorConfig:
    return cfg.model_copy(update={"id": sector_id})


def test_a_sector_feature_with_no_data_says_so() -> None:
    con = _store()
    spec = _spec("sg__sector_drawdown_52_week_high")
    with pytest.raises(DataError, match=r"no daily industry returns|no value"):
        sector_feature(con, spec, CFG, weekly_grid(date(1989, 1, 1), date(1989, 6, 30)))  # type: ignore[arg-type]


# --- sector inputs -----------------------------------------------------------------------------


def test_sector_inputs_labels_calm_weeks_and_windows() -> None:
    days = pd.bdate_range("1970-01-01", "1979-12-31")
    t = np.arange(len(days))
    # Rises to a peak in 1973, falls 30% by 1974, is back above the peak in 1976, then rises.
    level = pd.Series(np.interp(t, [0, 900, 1200, 1800, len(t) - 1], [1, 2, 1.4, 2.05, 2.6]),
                      index=days)  # fmt: skip
    market = pd.Series(np.linspace(1, 2, len(days)), index=days)
    dates = pd.DatetimeIndex(weekly_grid(date(1970, 1, 1), date(1979, 12, 31)))
    s = ss.sector_inputs(level, market, 0.20, dates)
    crs = pd.Series(s.labels["sector_correction_risk"], index=dates)
    # A week just before the peak sees the 30% fall within 12 months; a week in 1978
    # does not; the last year is open.
    peak = days[900]
    assert crs.asof(peak - pd.Timedelta(days=14)) == 1.0
    assert crs.loc["1978-01-01":"1978-06-30"].eq(0.0).all()
    assert crs.loc["1979-02-01":].isna().all()
    calm = pd.Series(s.calm["sector_correction_risk"], index=dates)
    assert calm.asof(peak)
    assert not calm.asof(days[1200])
    assert s.calm["sector_relative_risk"].all()
    assert len(s.windows) == 1
    w = s.windows[0]
    assert w.start == peak - pd.Timedelta(weeks=104)
    assert w.end is not None
    assert w.end > days[1200]
    # 200 trading days after the peak: 20% below it, the peak still inside the 52 weeks
    assert s.drawdown[
        dates.get_indexer(pd.DatetimeIndex([days[1100]]), method="ffill")[0]
    ] == pytest.approx(0.2, abs=0.01)


# --- the panel scorecard -----------------------------------------------------------------------

FAST = sc.Settings(surrogates=199, boot_reps=40, noise_reps=8, noise_rep_surrogates=19,
                   alarm_reps=99, iaaft_iter=30)  # fmt: skip
DATES = pd.date_range("1950-01-06", "1999-12-31", freq="W-FRI")


def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.normal()
    e = rng.normal(size=n) * np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _pct(v: np.ndarray) -> np.ndarray:
    return 100.0 * (pd.Series(v).rank(pct=True).to_numpy())


def _panel(signal: bool, m: int, seed: int) -> pn.Panel:
    """m sectors; events = weeks where each sector's persistent hidden state is high. A
    signal feature sees that state 4 weeks earlier plus noise; a null one is unrelated."""
    rng = np.random.default_rng(seed)
    n = len(DATES)
    xs, ys = [], []
    for _ in range(m):
        state = _ar1(n + 4, 0.95, rng)
        ys.append((state[4:] > 0.5).astype(float))
        x = state[:-4] + 0.25 * rng.normal(size=n) if signal else _ar1(n, 0.95, rng)
        xs.append(_pct(x))
    x = np.column_stack(xs)
    return pn.Panel(
        tuple(f"s{j}" for j in range(m)), DATES, x, np.column_stack(ys),
        np.ones((n, m), dtype=bool), (x >= 80).astype(float), 12,
        tuple((sc.Window("1980-01", pd.Timestamp("1978-01-01"), pd.Timestamp("1981-12-31")),)
              for _ in range(m)),
    )  # fmt: skip


def _card(**kw: object) -> sc.Card:
    base: dict[str, object] = {
        "indicator": "x", "score": "sector_correction_risk", "tier": "A", "primary": True,
        "timing": "leading", "lookahead_risk": False,
    }  # fmt: skip
    base.update(kw)
    return sc.Card(**base)  # type: ignore[arg-type]  # test helper


def test_a_shared_signal_passes_and_a_null_does_not() -> None:
    rng = np.random.default_rng(1)
    good = pn.run_panel_card(_card(), _panel(True, 4, 2), FAST, rng)
    bad = pn.run_panel_card(_card(), _panel(False, 4, 3), FAST, rng)
    assert good.status == bad.status == "tested"
    assert good.pooled
    assert good.p_hurdle == good.p_pooled
    assert good.auc_disc > 0.75
    assert good.p_hurdle < 0.01
    assert (good.replication, good.confirm_p) == (0.0, 1.0)  # nothing is held back to replicate
    assert good.auc10 > 0.6
    assert good.bss10 > 0
    assert set(good.market_aucs) == {"s0", "s1", "s2", "s3"}
    assert good.stability == 1.0
    assert good.stability_n == len(good.decade_aucs) + 4
    assert good.loeo_run
    assert not good.rests_on_one_episode
    assert bad.p_hurdle > 0.01
    assert bad.auc10 < good.auc10
    g = sc.finish([good, bad])
    raw = g["raw"].to_numpy(dtype=float)
    assert raw[0] > float(g["noise_line"].iloc[0])
    assert raw[0] > raw[1]


def test_one_sector_is_a_single_sample_test() -> None:
    card = pn.run_panel_card(_card(), _panel(True, 1, 5), FAST, np.random.default_rng(2))
    assert card.status == "tested"
    assert not card.pooled
    assert card.p_hurdle < 0.01
    assert card.stability_n == len(card.decade_aucs)  # one sector: decades only


def test_events_are_summed_over_sectors_and_too_few_is_not_scored() -> None:
    p = _panel(True, 2, 6)
    y = np.zeros_like(p.y)
    y[1100:1110, 0] = 1.0  # one spell per sector inside 1971-1989
    y[1300:1310, 1] = 1.0
    two = pn.run_panel_card(_card(), replace(p, y=y), FAST, np.random.default_rng(3))
    assert two.n_events == two.n_events_disc == 2
    assert two.status == "not enough events before 2000"


def test_leave_one_episode_out_drops_a_window_from_its_own_sector_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pn, "DISCOVERY", (1970, 1989))  # short enough for one window to carry it
    p = _panel(False, 2, 7)
    rng = np.random.default_rng(8)
    # Sector 0's feature foretells its events only inside its 1980 window.
    inside = np.asarray((DATES.year >= 1978) & (DATES.year <= 1981))
    x = p.x.copy()
    x[inside, 0] = np.where(p.y[inside, 0] == 1, 99.0, 1.0)
    windows = ((sc.Window("1980-01", pd.Timestamp("1978-01-01"), pd.Timestamp("1981-12-31")),), ())
    q = replace(p, x=x, windows=windows)
    assert pn.pooled_m3(q, pn._rows(q, *pn.DISCOVERY), FAST, rng)[1] < 0.05
    rests, worst, worst_p = pn.loeo(q, FAST, rng)
    assert worst == "s0 1980-01"
    assert worst_p >= sc.LOEO_P
    assert rests


def _three_windows(p: pn.Panel) -> pn.Panel:
    """Sector 0: windows A (1972-73) and B (1984-85); sector 1: window C (1976-77); window D
    (1940s) misses discovery. Discovery positives: A 10 weeks, B 30, C 20."""
    y = np.zeros_like(p.y)
    for j, start, n in ((0, "1972-03-03", 10), (0, "1984-03-02", 30), (1, "1976-03-05", 20)):
        i = int(np.searchsorted(DATES, pd.Timestamp(start)))
        y[i : i + n, j] = 1.0
    w = sc.Window
    windows = ((w("A", pd.Timestamp("1972-01-01"), pd.Timestamp("1973-12-31")),
                w("B", pd.Timestamp("1984-01-01"), pd.Timestamp("1985-12-31"))),
               (w("C", pd.Timestamp("1976-01-01"), pd.Timestamp("1977-12-31")),
                w("D", pd.Timestamp("1947-01-01"), pd.Timestamp("1948-12-31"))))  # fmt: skip
    return replace(p, y=y, windows=windows)


def _fake_windows(p: pn.Panel, p_by_window: dict[str, float], tried: list[str]):  # type: ignore[no-untyped-def]  # test helper
    """A deterministic pooled_windows: each p is set by which window its mask dropped."""
    names = {(j, w.name): w for j in range(len(p.codes)) for w in p.windows[j]}

    def dropped(pool: sc.Pool, mask: np.ndarray) -> str:
        for (j, name), w in names.items():
            inside = (pool.months >= w.start) & (pool.months <= w.end)
            if not mask[inside, j].any() and pool.masks[inside, j].any():
                return name
        raise AssertionError("no window dropped")

    def windows(pool: sc.Pool, masks: list[np.ndarray], *_: object) -> list[tuple[float, float]]:
        tried.extend(dropped(pool, m) for m in masks)
        return [(0.7, p_by_window[name]) for name in tried]

    return windows


@pytest.mark.parametrize(
    ("p_by_window", "first", "expect", "tried"),
    [
        # Two windows break: the full scan names the worst (A), the early stop the one with the
        # most discovery positives (B). Both say it rests on one episode.
        ({"A": 0.40, "B": 0.20, "C": 0.03}, False, (True, "s0 A", 0.40), ["A", "B", "C"]),
        ({"A": 0.40, "B": 0.20, "C": 0.03}, True, (True, "s0 B", 0.20), ["B", "C", "A"]),
        # Only C breaks: read second (20 positives), after B.
        ({"A": 0.02, "B": 0.05, "C": 0.15}, True, (True, "s1 C", 0.15), ["B", "C", "A"]),
        # Nothing breaks: every window is tried and the worst is the same either way.
        ({"A": 0.02, "B": 0.05, "C": 0.04}, False, (False, "s0 B", 0.05), ["A", "B", "C"]),
        ({"A": 0.02, "B": 0.05, "C": 0.04}, True, (False, "s0 B", 0.05), ["B", "C", "A"]),
    ],
)
def test_leave_one_episode_out_can_stop_at_the_first_window_that_breaks_it(
    monkeypatch: pytest.MonkeyPatch,
    p_by_window: dict[str, float],
    first: bool,
    expect: tuple[bool, str, float],
    tried: list[str],
) -> None:
    p = _three_windows(_panel(False, 2, 12))
    seen: list[str] = []
    monkeypatch.setattr(sc, "pooled_windows", _fake_windows(p, p_by_window, seen))
    out = pn.loeo(p, replace(FAST, loeo_first_break=first), np.random.default_rng(0))
    assert out == expect
    assert seen == tried  # window D (no discovery weeks) is never tested


def test_panel_skill_is_the_event_weighted_mean_of_the_sectors() -> None:
    p = _panel(True, 2, 9)
    one = [replace(p, codes=(p.codes[j],), x=p.x[:, [j]], y=p.y[:, [j]], calm=p.calm[:, [j]],
                   flag=p.flag[:, [j]], windows=(p.windows[j],)) for j in range(2)]  # fmt: skip
    train = pn._years(DATES, *pn.TRAINING)
    w = [pn.spells(o, train) for o in one]
    parts = [pn.skill(o, 40, np.random.default_rng(10)).bss for o in one]
    both = pn.skill(p, 40, np.random.default_rng(10)).bss
    # bss is deterministic (out-of-fold fits), so the weighted mean is exact
    assert both == pytest.approx((w[0] * parts[0] + w[1] * parts[1]) / (w[0] + w[1]))


def test_a_split_with_no_training_rows_is_skipped_not_fatal() -> None:
    """Regression (step-4 run, 2026-12-03): a fold purged down to no training rows crashed the
    whole run with numpy's 'zero-size array' error. It must be skipped like a one-class fold."""
    from second_derivative.validation.cv import Split
    from second_derivative.validation.mapping import out_of_fold

    x = np.linspace(0.0, 1.0, 20)
    y = np.array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1], dtype=float)
    every = np.arange(20)
    empty = Split("empty", np.array([], dtype=np.int64), every[:10])
    ok = Split("ok", every, every[10:])
    out = out_of_fold(x, y, [empty, ok])
    assert list(out.rows) == list(every[10:])
    with pytest.raises(DataError, match="no split could be fitted"):
        out_of_fold(x, y, [empty])


def test_a_sector_too_short_for_cross_validation_does_not_stop_the_panel() -> None:
    """A sector known for only about a year inside 1970-1999 has every CPCV fold purged away
    (12-month horizon): it drops out of the skill mean, the other sectors are still scored."""
    p = _panel(True, 2, 13)
    x = p.x.copy()
    short = np.asarray(DATES.year != 1985)
    x[short, 1] = np.nan
    y = p.y.copy()
    k = np.flatnonzero(~short)
    y[k, 1] = 0.0
    y[k[10:20], 1] = 1.0
    q = replace(p, x=x, y=y)
    alone = replace(p, codes=p.codes[:1], x=p.x[:, :1], y=p.y[:, :1], calm=p.calm[:, :1],
                    flag=p.flag[:, :1], windows=p.windows[:1])  # fmt: skip
    got = pn.skill(q, 40, np.random.default_rng(14))
    assert got.bss == pn.skill(alone, 40, np.random.default_rng(14)).bss


def test_a_misshapen_panel_is_rejected() -> None:
    p = _panel(True, 2, 11)
    with pytest.raises(DataError, match="shape"):
        replace(p, y=p.y[:, :1])
    with pytest.raises(DataError, match="windows"):
        replace(p, windows=())


# --- panels from features, and the controls ----------------------------------------------------


def _inputs(codes: tuple[str, ...], seed: int) -> dict[str, ss.SectorInputs]:
    p = _panel(True, len(codes), seed)
    return {
        c: ss.SectorInputs(
            {s: p.y[:, j] for s in ss.HORIZON}, {s: p.calm[:, j] for s in ss.HORIZON},
            p.windows[j], np.abs(np.sin(np.arange(len(DATES)) / 50.0)),
        )
        for j, c in enumerate(codes)
    }  # fmt: skip


def test_build_panel_turns_each_sector_by_its_sign_and_skips_missing_features() -> None:
    spec = load_indicators(scopes=SECTOR)["sg__sector_drawdown_52_week_high"]
    signs = spec.sector_feeds
    neg = next(s for s, v in signs.items() if v.get("sector_correction_risk") == -1)
    pos = next((s for s, v in signs.items() if v.get("sector_correction_risk") == 1), None)
    codes = tuple(sorted({neg, "energy", "staples"} | ({pos} if pos else set())))
    inputs = _inputs(codes, 12)
    pct = pd.Series(np.linspace(0, 100, len(DATES)), index=DATES)
    value = pd.Series(np.linspace(-0.5, 0, len(DATES)), index=DATES)
    feats: dict[tuple[str, str], tuple[pd.Series, pd.Series, str] | str] = {
        (spec.id, c): (value, pct, "once") for c in codes if c != "staples"
    }
    feats[(spec.id, "staples")] = "no usable data before 2000 (x)"
    p = ss.build_panel(spec, "sector_correction_risk", feats, inputs, DATES)
    assert isinstance(p, pn.Panel)
    assert "staples" not in p.codes
    j = p.codes.index(neg)
    assert p.x[-1, j] == pytest.approx(0.0)  # sign -1: the highest percentile is the least risk
    gone = ss.build_panel(spec, "sector_correction_risk", {}, inputs, DATES)
    assert isinstance(gone, str)
    assert "no feature" in gone


def test_a_sector_flag_that_is_off_earns_nothing_and_an_undeclared_one_is_refused() -> None:
    spec = load_indicators(scopes=SECTOR)["sg__sector_days_below_200_day"]
    assert spec.resting_value == 0.0
    inputs = _inputs(("energy",), 12)
    days = np.zeros(len(DATES))
    days[100:120] = np.arange(1.0, 21.0)
    value = pd.Series(days, index=DATES)
    pct = pd.Series(ft._expanding_pct(value.to_numpy()), index=DATES)
    assert pct.iloc[-1] != pct.iloc[50]  # "off" drifts as a percentile
    feats: dict[tuple[str, str], tuple[pd.Series, pd.Series, str] | str] = {
        (spec.id, "energy"): (value, pct, "once")
    }
    p = ss.build_panel(spec, "sector_correction_risk", feats, inputs, DATES)
    assert isinstance(p, pn.Panel)
    assert set(p.x[value.to_numpy() == 0, 0]) == {50.0}
    assert (p.x[100:120, 0] > 50).all()
    bare = spec.model_copy(update={"resting_value": None})
    why = ss.build_panel(bare, "sector_correction_risk", feats, inputs, DATES)
    assert isinstance(why, str)
    assert "resting_value" in why


def test_controls_cover_both_kinds_for_each_control_score() -> None:
    codes = ("a", "b", "c")
    inputs = _inputs(codes, 13)
    templates = {s: ss.template(s, inputs, DATES) for s in ss.CONTROL_SCORES}
    real_p = replace(templates["sector_correction_risk"], x=_panel(True, 3, 14).x)
    real = {s: {"ind1": real_p, "ind2": real_p} for s in ss.CONTROL_SCORES}
    made = ss.build_controls(templates, real, inputs, np.random.default_rng(15))
    names = {(n.split(":")[0], k, s) for n, k, s, _ in made}
    for s in ss.CONTROL_SCORES:
        assert ("control_noisy_outcome", "positive", s) in names
        assert ("placebo_lagged_24m", "negative", s) in names
        assert ("placebo_shuffled_dates", "negative", s) in names
    assert ("control_drawdown_led_12m", "positive", "sector_correction_risk") in names
    assert ("control_drawdown_led_12m", "positive", "sector_relative_risk") not in names
    walks = [p for n, _, s, p in made if n.startswith("placebo_random_walk")]
    assert len(walks) == 2 * 10
    assert all(p.x.shape == (len(DATES), 3) for p in walks)
    # each sector's random walk is its own
    assert not np.allclose(walks[0].x[:, 0], walks[0].x[:, 1], equal_nan=True)


def test_the_report_counts_a_live_path_feature_as_computed_not_left_out() -> None:
    from second_derivative.backtest.sector_scorecards_report import build_report

    card = pn.run_panel_card(_card(), _panel(True, 1, 5), FAST, np.random.default_rng(2))
    notes = {("x", "energy"): "once", ("y", "energy"): "replay", ("z", "energy"): "live",
             ("w", "energy"): "no usable data before 2000"}  # fmt: skip
    text = build_report(sc.finish([card]), FAST, 1, {"A": 10}, [CFG], {"energy": 0.1}, notes,
                        datetime(2026, 12, 4, tzinfo=UTC), "snap")  # fmt: skip
    left_out = text.split("Sectors left out of a test")[1].split("##")[0]
    assert "w x energy: no usable data before 2000" in left_out
    assert "z x energy" not in left_out
    assert "1 were read on the live path itself" in text
    assert "1 indicator x sector features were computed once" in text
