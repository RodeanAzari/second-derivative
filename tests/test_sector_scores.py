"""Sector scores (spec/09b, phase 3b step 5): layers, weights, signs, coverage, no look-ahead."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import ConfigError
from second_derivative.indicators.registry import SECTOR, load_indicators
from second_derivative.scores.composite import contributions
from second_derivative.scores.config import load_categories
from second_derivative.sectors import scores as ss
from second_derivative.sectors.registry import load_sectors

SPECS = load_indicators(scopes=SECTOR)
CFG = ss.load_config(SPECS)
SECTORS = {c.id: c for c in load_sectors()}
CRS_CATS = ("breadth", "credit", "monetary", "sentiment", "theme", "valuation")
PRIORS = load_categories().weights("correction_risk")


def _design(sector: str, score: str, available: list[str] | None = None) -> ss.Design:
    ids = list(CFG.members[score]) if available is None else available  # type: ignore[index]
    return ss.design(SECTORS[sector], score, CFG, SPECS, CRS_CATS, PRIORS, ids)  # type: ignore[arg-type]


# --- config -----------------------------------------------------------------------------------


def test_members_are_exactly_the_tested_pairs_of_the_sector_scorecards() -> None:
    # Owner precedent (market scores, 2026-11-25): every indicator tested for the score, grade
    # ignored; pairs with too few events before 2000 and the controls are not members.
    cards = pd.concat(
        [pd.read_csv(f"reports/sector_scorecards_v{b}.csv") for b in (1, 2)], ignore_index=True
    )
    real = cards[~cards.indicator.str.startswith(("placebo", "control"))]
    tested = real[real.status == "tested"]
    for score, ids in CFG.members.items():
        assert sorted(ids) == sorted(tested[tested.score == score].indicator)
    assert sum(len(v) for v in CFG.members.values()) == 70


def test_config_rejects_a_member_that_is_not_a_sector_indicator_or_has_no_sign(
    tmp_path: Path,
) -> None:
    body = Path("config/sector_scores.yaml").read_text()
    bad = tmp_path / "s.yaml"
    bad.write_text(body.replace("    - sg__sector_drawdown_52_week_high", "    - cape", 1))
    with pytest.raises(ConfigError, match="not a sector indicator"):
        ss.load_config(SPECS, bad)
    # The drawdown indicator has no Rebound sign.
    bad.write_text(
        body.replace(
            "    - sg__sector_200_day_average_days_below\n  sector_relative_opportunity",
            "    - sg__sector_drawdown_52_week_high\n  sector_relative_opportunity",
        )
    )
    with pytest.raises(ConfigError, match="no sign for sector_rebound"):
        ss.load_config(SPECS, bad)


# --- design -----------------------------------------------------------------------------------


def test_layer_weights_and_market_priors() -> None:
    d = _design("utilities", "sector_relative_risk")
    w = d.weights
    assert sum(w.values()) == pytest.approx(100.0)
    # Utilities' Relative Risk leaves theme and valuation out (sign 0): the market layer's 40
    # points go to the other four in proportion to their §7 Correction Risk weights.
    market = {k.removeprefix("market:"): v for k, v in w.items() if k.startswith("market:")}
    used = ("breadth", "credit", "monetary", "sentiment")
    assert set(market) == set(used)
    total = sum(PRIORS[c] for c in used)
    for c in used:
        assert market[c] == pytest.approx(40.0 * PRIORS[c] / total)
    # No sector-specific indicator tests Relative Risk: the layer keeps its 30 points with no
    # member, so coverage can never exceed 70%.
    assert w["specific:empty"] == pytest.approx(30.0)
    signs = {m.id: m.sign for m in d.members if m.id.startswith("market:")}
    assert signs == {"market:breadth": -1, "market:credit": -1, "market:monetary": 1,
                     "market:sentiment": -1}  # fmt: skip


def test_generic_and_specific_categories_share_their_layer_equally() -> None:
    d = _design("homebuilders", "sector_correction_risk")
    for layer in ("generic", "specific"):
        cats = {k: v for k, v in d.weights.items() if k.startswith(f"{layer}:")}
        assert len(cats) >= 2
        assert sum(cats.values()) == pytest.approx(30.0)
        assert len(set(np.round(list(cats.values()), 12))) == 1
    # Only members with a sign for this sector enter: another sector's own indicators do not.
    ids = {m.id for m in d.members}
    assert "homebuilders__30_year_mortgage_rate" in ids
    assert not any(i.startswith(("energy__", "staples__")) for i in ids)
    # Energy's monetary exposure is 0 for Correction Risk; homebuilders' is +1.
    assert "market:monetary" in ids
    assert "market:monetary" not in {
        m.id for m in _design("energy", "sector_correction_risk").members
    }


def test_a_member_without_data_leaves_its_weight_as_missing_coverage() -> None:
    full = _design("homebuilders", "sector_correction_risk")
    gone = "homebuilders__30_year_mortgage_rate"
    ids = [i for i in CFG.members["sector_correction_risk"] if i != gone]
    part = _design("homebuilders", "sector_correction_risk", ids)
    assert part.weights == full.weights
    assert gone not in {m.id for m in part.members}


def test_a_market_category_without_an_exposure_sign_stops_the_run() -> None:
    with pytest.raises(ConfigError, match="no exposure sign for market"):
        ss.design(SECTORS["semis"], "sector_correction_risk", CFG, SPECS,
                  (*CRS_CATS, "liquidity"), PRIORS, list(SPECS))  # fmt: skip


# --- outputs ----------------------------------------------------------------------------------


def _inputs(d: ss.Design, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1960-01-01", periods=n, freq="W-FRI")
    x = pd.DataFrame(rng.uniform(0, 100, (n, len(d.members))), index=idx,
                     columns=[m.id for m in d.members])  # fmt: skip
    # Inputs start at different weeks (histories begin at different dates).
    for j, _c in enumerate(x.columns):
        x.iloc[: (j * 7) % 40, j] = np.nan
    return x


def test_signs_orient_inputs_and_full_inputs_give_the_weighted_average() -> None:
    d = _design("utilities", "sector_relative_risk")
    x = _inputs(d, 60, 1).fillna(50.0)
    r = ss.run(d, x, 10, "utilities", "sector_relative_risk")
    t = x.index[-1]
    want: dict[str, list[float]] = {}
    for m in d.members:
        v = x.loc[t, m.id] if m.sign == 1 else 100.0 - x.loc[t, m.id]
        want.setdefault(m.category, []).append(v)
    present = {c: np.mean(v) for c, v in want.items()}
    w_live = sum(d.weights[c] for c in present)
    expected = sum(d.weights[c] * v for c, v in present.items()) / w_live
    assert r.comp.raw[t] == pytest.approx(expected)
    # Every member present: coverage is the share of prior weight with a member, here 70%.
    assert r.comp.coverage[t] == pytest.approx(0.70)


def test_an_indicator_enters_with_its_preregistered_sign() -> None:
    # A higher price-to-book premium lowers Relative Opportunity (sign -1 in its YAML): a
    # premium in the 90th percentile adds 10, not 90, to its category.
    d = _design("utilities", "sector_relative_opportunity")
    signs = {m.id: m.sign for m in d.members}
    assert signs["sg__relative_valuation_vs_market"] == -1
    x = _inputs(d, 30, 5).fillna(50.0)
    val = [m.id for m in d.members if m.category == "generic:valuation"]
    x[val] = 90.0
    r = ss.run(d, x, 10, "utilities", "sector_relative_opportunity")
    want = np.mean([10.0 if signs[i] == -1 else 90.0 for i in val])
    assert r.comp.categories["generic:valuation"].iloc[-1] == pytest.approx(want)


def test_coverage_and_publication_follow_the_50_percent_floor() -> None:
    d = _design("utilities", "sector_relative_risk")
    x = _inputs(d, 60, 2).fillna(50.0)
    x.loc[:, [c for c in x.columns if c.startswith("market:")]] = np.nan
    r = ss.run(d, x, 10, "utilities", "sector_relative_risk")
    # Generic layer only: 30% of prior weight, under the 50% floor: nothing is published.
    assert r.comp.coverage.max() == pytest.approx(0.30)
    assert r.comp.raw.isna().all()
    assert r.published.isna().all()


def test_contributions_sum_to_the_change() -> None:
    d = _design("semis", "sector_correction_risk")
    r = ss.run(d, _inputs(d, 80, 3), 10, "semis", "sector_correction_risk")
    ok = r.comp.raw.dropna().index
    for t1, t2 in itertools.pairwise(ok):
        c = contributions(r.comp, t1, t2)
        assert c.sum() == pytest.approx(r.comp.raw[t2] - r.comp.raw[t1], abs=1e-9)


@settings(max_examples=25, deadline=None)
@given(cut=st.integers(min_value=5, max_value=79), seed=st.integers(0, 10_000))
def test_truncating_inputs_after_a_week_changes_nothing_up_to_it(cut: int, seed: int) -> None:
    d = _design("staples", "sector_correction_risk")
    x = _inputs(d, 80, seed)
    full = ss.run(d, x, 10, "staples", "sector_correction_risk")
    short = ss.run(d, x.iloc[:cut], 10, "staples", "sector_correction_risk")
    pd.testing.assert_series_equal(short.published, full.published.iloc[:cut])
    pd.testing.assert_series_equal(short.comp.raw, full.comp.raw.iloc[:cut])
    pd.testing.assert_series_equal(short.comp.coverage, full.comp.coverage.iloc[:cut])


def test_outputs_reproduce_from_the_cache(tmp_path: Path) -> None:
    d = _design("reits", "sector_relative_opportunity")
    x = _inputs(d, 50, 4)
    x.index = pd.DatetimeIndex(x.index).as_unit("s")
    r = ss.run(d, x, 10, "reits", "sector_relative_opportunity")
    path = tmp_path / "reits__sector_relative_opportunity.parquet"
    ss.save(r, path)
    back = ss.load(path, d, "reits", "sector_relative_opportunity")
    pd.testing.assert_series_equal(back.published, r.published, check_freq=False)
    pd.testing.assert_series_equal(back.comp.raw, r.comp.raw, check_freq=False)
    pd.testing.assert_frame_equal(back.comp.parts, r.comp.parts, check_freq=False)
    pd.testing.assert_frame_equal(back.pct, r.pct, check_freq=False)
    with pytest.raises(Exception, match="cached members"):
        ss.load(path, _design("reits", "sector_relative_risk"), "reits", "x")


def test_market_inputs_rename_the_cached_category_columns() -> None:
    cache = pd.DataFrame({"correction_risk": [1.0], "correction_risk.credit": [60.0],
                          "bottoming.credit": [10.0]})  # fmt: skip
    out = ss.market_inputs(cache, "correction_risk")
    assert list(out.columns) == ["market:credit"]
    with pytest.raises(Exception, match="no category scores"):
        ss.market_inputs(cache, "rebound")


def test_consistency_weights_by_market_value_over_the_sectors_published() -> None:
    from second_derivative.backtest.sector_scores_report import consistency

    weeks = pd.date_range("1960-01-01", periods=4, freq="W-FRI")
    sectors = pd.DataFrame({"a": [80.0, 80.0, 20.0, np.nan], "b": [20.0, 40.0, 20.0, 60.0]},
                           index=weeks)  # fmt: skip
    # Shares at month starts, carried to the weeks: a is three times b's size.
    shares = pd.DataFrame({"a": [0.3], "b": [0.1]}, index=pd.DatetimeIndex(["1960-01-01"]))
    market = pd.Series([65.0, 70.0, 50.0, 60.0], index=weeks)
    c = consistency(sectors, shares, market)
    # Weighted: 0.75 * 80 + 0.25 * 20 = 65; 0.75 * 80 + 0.25 * 40 = 70; 20; b alone = 60.
    assert c.weeks == 4
    gaps = np.array([0.0, 0.0, -30.0, 0.0])
    assert c.mean_abs_gap == pytest.approx(np.abs(gaps).mean())
    assert c.share_large == pytest.approx(0.25)
    assert (weeks[2], 20.0, 50.0) in c.largest
