"""Sector analogs, shown as history (spec/09b, CLAUDE.md §13 phase 3b step 7)."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from second_derivative.analog import sector as sa
from second_derivative.analog.events import declines_from_highs
from second_derivative.analog.forecast import (
    NO_SKILL,
    build_forecast,
    candidate_matches,
    differences,
    render,
)
from second_derivative.analog.library import SCORES
from second_derivative.analog.snapshot import SNAPSHOT_FEATURES, known_episodes
from second_derivative.errors import DataError
from second_derivative.indicators.registry import SECTOR, load_indicators
from second_derivative.scores.config import load_categories
from second_derivative.sectors import scores as ss
from second_derivative.sectors.registry import load_sectors

SPECS = load_indicators(scopes=SECTOR)
CFG = ss.load_config(SPECS)
SECTORS = {c.id: c for c in load_sectors()}
TABLE = load_categories()
# The market categories each market composite has (as its cache's columns).
MARKET_CATS = {
    "correction_risk": ("breadth", "credit", "monetary", "sentiment", "theme", "valuation"),
    "bottoming": ("breadth", "credit", "leverage", "sentiment"),
    "rebound": ("breadth", "credit"),
}
LONG = pd.date_range("1960-01-01", periods=1500, freq="W-FRI").as_unit("s")


def designs(sector: str) -> dict[str, ss.Design]:
    out = {}
    for score in sa.SECTOR_SCORES:
        source = ss.MARKET_SOURCE[score]
        out[score] = ss.design(SECTORS[sector], score, CFG, SPECS, MARKET_CATS[source],  # type: ignore[arg-type]
                               TABLE.weights(source), list(CFG.members[score]))  # type: ignore[index]  # fmt: skip
    return out


def walk(rng: np.random.Generator, n: int) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = 0.95 * x[i - 1] + rng.normal(scale=0.3)
    return np.asarray(np.clip(50 + 15 * x, 0, 100))


def sector_panel(sector: str, seed: int) -> pd.DataFrame:
    """Run the six real sector-score designs on synthetic inputs, as `sd sector-scores` does:
    one series per market composite's category (rebound's credit is bottoming's, as in the
    market cache) and one per sector indicator, shared by every score that uses it."""
    rng = np.random.default_rng(seed)
    market = {src: {c: walk(rng, len(LONG)) for c in cats} for src, cats in MARKET_CATS.items()}
    market["rebound"]["credit"] = market["bottoming"]["credit"]
    own: dict[str, np.ndarray] = {}
    parts = []
    for score, d in designs(sector).items():
        cols = {}
        for m in d.members:
            if m.id.startswith("market:"):
                cols[m.id] = market[ss.MARKET_SOURCE[score]][m.id.removeprefix("market:")]
            else:
                cols[m.id] = own.setdefault(m.id, walk(rng, len(LONG)))
        r = ss.run(d, pd.DataFrame(cols, index=LONG), 52, sector, score)
        cats = r.comp.categories.add_prefix(f"{score}.")
        parts.append(pd.concat([r.published.rename(score), cats], axis=1))
    return pd.concat(parts, axis=1).astype("float64")


# ---- features


@pytest.mark.parametrize("sector", ["semis", "utilities", "homebuilders", "precious_miners"])
def test_dropped_features_are_duplicates_and_kept_ones_are_not(sector: str) -> None:
    feats, dropped = sa.snapshot_features(designs(sector))
    p = sector_panel(sector, 1)
    sa.check_duplicates(p, dropped)  # each dropped one is its twin or 100 minus it
    x = p[list(feats)].to_numpy()
    for i in range(len(feats)):
        for j in range(i):
            a, b = x[:, i], x[:, j]
            ok = np.isfinite(a) & np.isfinite(b)
            assert not np.allclose(a[ok], b[ok]), (feats[i], feats[j])
            assert not np.allclose(a[ok], 100 - b[ok]), (feats[i], feats[j])
    # Relative Risk and both Opportunity scores read the same market composite as Correction
    # Risk: their market categories are always duplicates.
    assert all(f"{s}.market:{c}" not in feats for s in sa.SECTOR_SCORES[4:]
               for c in MARKET_CATS["correction_risk"])  # fmt: skip
    assert len(feats) + len(dropped) == sum(
        len({m.category for m in d.members}) for d in designs(sector).values()
    )


def test_bottoming_market_categories_are_not_correction_risks() -> None:
    # Same category name, different market composite: different series, both kept.
    feats, _ = sa.snapshot_features(designs("semis"))
    assert "sector_correction_risk.market:credit" in feats
    assert "sector_bottoming.market:credit" in feats
    assert "sector_rebound.market:credit" not in feats  # = bottoming's credit category


def test_check_duplicates_rejects_a_series_that_differs() -> None:
    p = pd.DataFrame({"a": [10.0, 20.0, np.nan], "b": [90.0, 80.0, np.nan], "c": [10.0, 21.0, 5]})
    sa.check_duplicates(p, {"b": "a"})  # mirror
    with pytest.raises(DataError, match="not the same series"):
        sa.check_duplicates(p, {"c": "a"})


def test_read_sector_cache_names_scores_and_categories(tmp_path: Path) -> None:
    weeks = LONG[:3]
    for score in sa.SECTOR_SCORES:
        frame = pd.DataFrame({"week": weeks, "score": [1.0, 2.0, 3.0], "raw": 0.0,
                              "pct:x": 0.0, "cat:generic:breadth": [4.0, 5.0, 6.0]})  # fmt: skip
        duckdb.from_df(frame).write_parquet(str(tmp_path / f"semis__{score}.parquet"))
    p = sa.read_sector_cache(tmp_path, "semis")
    assert list(p.columns[:2]) == [
        "sector_correction_risk",
        "sector_correction_risk.generic:breadth",
    ]
    assert len(p.columns) == 12
    assert p["sector_rebound.generic:breadth"].tolist() == [4.0, 5.0, 6.0]
    (tmp_path / "semis__sector_rebound.parquet").unlink()
    with pytest.raises(DataError, match="not in the sector score cache"):
        sa.read_sector_cache(tmp_path, "semis")


# ---- episodes and labels


def levels_with(drops: list[tuple[int, int, float]], start: int = 0) -> pd.Series:
    """Daily levels on LONG's business days: flat at 100, falling to 100 * (1 - depth) at the
    trough week and back by the recovery week (by grid position)."""
    days = pd.bdate_range(LONG[start], LONG[-1])
    v = np.full(len(days), 100.0)
    for peak, trough, depth in drops:
        a, b = int(days.searchsorted(LONG[peak])), int(days.searchsorted(LONG[trough]))
        c = int(days.searchsorted(LONG[trough + (trough - peak)]))
        v[a : b + 1] = np.linspace(100.0, 100.0 * (1 - depth), b - a + 1)
        v[b : c + 1] = np.linspace(100.0 * (1 - depth), 100.0, c - b + 1)
    return pd.Series(v, index=days)


REC = pd.Series(0.0, index=pd.date_range("1959-01-01", "1990-12-01", freq="MS"))


def test_episodes_are_declines_of_half_the_threshold_once_known() -> None:
    lv = levels_with([(300, 320, 0.08), (500, 510, 0.05), (700, 730, 0.20)])
    eps = sa.known_sector_episodes("semis", lv, REC, LONG[1400], LONG, 0.075)
    assert [round(e.decline.depth, 2) for e in eps] == [0.08, 0.2]  # 5% is under T_s/2
    assert all(e.index == "semis" and e.kind == "episode" for e in eps)
    assert eps[0].id == f"semis-{eps[0].decline.peak:%Y-%m-%d}"
    # Usable once the window (trough + 52 weeks) is 52 weeks over: not at trough + 103 weeks.
    assert len(sa.known_sector_episodes("semis", lv, REC, LONG[730 + 103], LONG, 0.075)) == 1
    assert len(sa.known_sector_episodes("semis", lv, REC, LONG[730 + 104], LONG, 0.075)) == 2
    with pytest.raises(DataError):
        sa.known_sector_episodes("semis", lv, REC, LONG[900], LONG, 0.0)


def test_a_decline_whose_window_starts_before_the_data_is_left_out() -> None:
    # Data from week 250: a peak at week 300 has only 50 of its 104 weeks before the peak.
    lv = levels_with([(300, 320, 0.10), (600, 620, 0.10)], start=250)
    eps = sa.known_sector_episodes("semis", lv, REC, LONG[1400], LONG, 0.075)
    assert [e.decline.peak for e in eps] == [declines_from_highs(lv, 0.075)[1].peak]


@settings(max_examples=10, deadline=None)
@given(cut=st.integers(400, 1400))
def test_episodes_known_as_of_a_date_ignore_later_levels(cut: int) -> None:
    lv = levels_with([(300, 320, 0.08), (700, 730, 0.20), (1100, 1150, 0.3)])
    t = LONG[cut]
    full = sa.known_sector_episodes("semis", lv, REC, t, LONG, 0.075)
    changed = lv.copy()
    changed[changed.index > t] = 1.0
    assert full == sa.known_sector_episodes("semis", changed, REC, t, LONG, 0.075)
    assert full == sa.known_sector_episodes("semis", lv[lv.index <= t], REC, t, LONG, 0.075)


def test_weekly_label_never_fills_an_open_window() -> None:
    days = pd.bdate_range("1990-01-01", "1990-01-31")
    daily = pd.Series(1.0, index=days)
    daily[daily.index >= pd.Timestamp("1990-01-15")] = np.nan
    weeks = pd.DatetimeIndex(["1990-01-05", "1990-01-13", "1990-01-19"])
    # Saturday the 13th reads Friday the 12th; the 19th is open and stays NaN.
    assert sa.weekly_label(daily, weeks).tolist()[:2] == [1.0, 1.0]
    assert np.isnan(sa.weekly_label(daily, weeks).iloc[2])


# ---- matching on the sector columns


def test_matching_on_renamed_columns_equals_the_market_matching() -> None:
    """The column parameters only choose columns: the market panel under other names, matched
    with those names, gives the market's own candidates."""
    rng = np.random.default_rng(5)
    cols = [*SCORES, *SNAPSHOT_FEATURES]
    x = np.empty((len(LONG), len(cols)))
    x[0] = rng.normal(size=len(cols))
    for i in range(1, len(LONG)):
        x[i] = 0.95 * x[i - 1] + rng.normal(scale=0.3, size=len(cols))
    panel = pd.DataFrame(np.clip(50 + 15 * x, 0, 100), index=LONG, columns=cols)
    days = pd.bdate_range(LONG[0], LONG[-1])
    closes = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(days)))), index=days)
    as_of = LONG[900]
    eps = known_episodes("spx", closes, REC, as_of, LONG)
    want = candidate_matches(panel, as_of, eps, LONG)
    names = {c: f"x{i}" for i, c in enumerate(cols)}
    other = panel.rename(columns=names)
    got = candidate_matches(other, as_of, eps, LONG, [names[c] for c in SNAPSHOT_FEATURES],
                            [names[c] for c in SCORES])  # fmt: skip
    assert len(want) >= 3
    pd.testing.assert_frame_equal(got, want)
    d1 = differences(panel, as_of, list(want["week"][:2]))
    d2 = differences(other, as_of, list(want["week"][:2]),
                     features=[names[c] for c in SNAPSHOT_FEATURES])  # fmt: skip
    assert [[(names[f], g) for f, g in row] for row in d1] == d2


def sector_closes(seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(LONG[0], LONG[-1])
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, len(days)))), index=days)


@settings(max_examples=4, deadline=None)
@example(seed=90, cut=900)  # too few matches for a forecast: compares the candidates
@given(seed=st.integers(0, 1000), cut=st.integers(900, 1450))
def test_sector_analogs_do_not_look_ahead(seed: int, cut: int) -> None:
    panel = sector_panel("semis", seed)
    feats, _ = sa.snapshot_features(designs("semis"))
    closes = sector_closes(seed)
    as_of = LONG[cut]

    def run(c: pd.Series, p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        eps = sa.known_sector_episodes("semis", c, REC, as_of, LONG, 0.075)
        cands = candidate_matches(p, as_of, eps, LONG, feats, sa.SECTOR_SCORES)
        fc = build_forecast(cands, eps, {"semis": c}, LONG, 0.5, 0.0, sa.no_tags(eps), LONG[:0])
        return cands, None if fc is None else fc.matches

    cands, full = run(closes, panel)
    assume(len(cands) > 0)
    changed_p, changed_c = panel.copy(), closes.copy()
    changed_p.loc[as_of + pd.Timedelta(days=1) :] = 0.0
    changed_c.loc[as_of + pd.Timedelta(days=1) :] = 1.0
    cands2, changed = run(changed_c, changed_p)
    pd.testing.assert_frame_equal(cands, cands2)
    assert (full is None) == (changed is None)
    # Fewer than 3 matches is "no close historical match": nothing more to compare.
    if full is not None and changed is not None:
        pd.testing.assert_frame_equal(full, changed)
        # One match per calendar week, from the sector's own declines only.
        assert full["week"].is_unique
        assert full["episode"].str.startswith("semis-").all()


def test_render_names_the_sector_and_drops_the_untagged_decline_type() -> None:
    panel = sector_panel("utilities", 2)
    feats, _ = sa.snapshot_features(designs("utilities"))
    closes = sector_closes(2)
    as_of = LONG[1300]
    eps = sa.known_sector_episodes("utilities", closes, REC, as_of, LONG, 0.05)
    cands = candidate_matches(panel, as_of, eps, LONG, feats, sa.SECTOR_SCORES)
    fc = build_forecast(cands, eps, {"utilities": closes}, LONG, 0.5, 0.0, sa.no_tags(eps),
                        LONG[:0])  # fmt: skip
    text = render(fc, as_of, len(cands), 0.5, 0.0, (), None, "Utilities total return",
                  sa.NO_SKILL, decline_types=False)  # fmt: skip
    assert "(Utilities total return; blend" in text
    assert sa.NO_SKILL in text
    assert NO_SKILL not in text
    assert "Decline type" not in text
    market = render(fc, as_of, len(cands), 0.5, 0.0)
    assert "(S&P 500; blend" in market
    assert NO_SKILL in market
    assert "Decline type (share of matches carrying each tag" in market  # "untagged 100%"
