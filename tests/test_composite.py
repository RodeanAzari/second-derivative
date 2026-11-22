"""The composite (spec/07 §7) and its percentile display (owner decision 2026-11-21)."""

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.conventions.freshness import coverage as coverage_rule
from second_derivative.errors import ConfigError
from second_derivative.indicators.registry import load_indicators
from second_derivative.scores.composite import (
    HISTORY,
    Member,
    build,
    contributions,
    rank,
    rank_contributions,
)
from second_derivative.scores.config import load_categories, load_scores

SCORES = ("correction_risk", "recession_risk", "bottoming", "rebound")
MEMBERS = [Member("a", "credit", 1), Member("b", "credit", -1), Member("c", "breadth", 1)]
WEIGHTS = {"credit": 15.0, "breadth": 12.0, "leverage": 8.0}  # leverage has no member
DATES = pd.date_range("1990-01-05", periods=3, freq="W-FRI")
NAN = float("nan")


def _pct(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, index=DATES[: len(rows)], columns=["a", "b", "c"])


def test_hand_computed_fixture() -> None:
    pct = _pct([(80, 30, 40), (NAN, 30, 40), (NAN, NAN, 40)])
    comp = build(pct, MEMBERS, WEIGHTS)
    # date 1: credit = mean(80, 100-30) = 75, breadth 40, all of credit+breadth present
    assert comp.raw.iloc[0] == pytest.approx((15 * 75 + 12 * 40) / 27)
    assert comp.coverage.iloc[0] == pytest.approx(27 / 35)
    # date 2: `a` stale -> credit = 70 from b alone, credit carries half its weight in coverage
    assert comp.raw.iloc[1] == pytest.approx((15 * 70 + 12 * 40) / 27)
    assert comp.coverage.iloc[1] == pytest.approx((7.5 + 12) / 35)
    assert comp.categories.loc[DATES[1], "credit"] == pytest.approx(70)
    # date 3: only breadth, coverage 12/35 < 50% -> not published
    assert comp.coverage.iloc[2] == pytest.approx(12 / 35)
    assert np.isnan(comp.raw.iloc[2])
    assert comp.parts.iloc[2].isna().all()
    c = contributions(comp, DATES[0], DATES[1])
    assert c["a"] == pytest.approx(-80 * 15 / 54)  # a gives back its whole part
    assert c["b"] == pytest.approx(70 * 15 / 27 - 70 * 15 / 54)
    assert c["c"] == pytest.approx(0.0)
    assert c.sum() == pytest.approx(comp.raw.iloc[1] - comp.raw.iloc[0])


def test_sign_orients_and_a_lone_category_is_its_score() -> None:
    pct = _pct([(NAN, 10, NAN)])
    comp = build(pct, [MEMBERS[1]], {"credit": 1.0})
    assert comp.raw.iloc[0] == pytest.approx(90)  # b has sign -1


def test_coverage_exactly_half_is_published() -> None:
    comp = build(_pct([(NAN, NAN, 40)]), MEMBERS, {"credit": 12.0, "breadth": 12.0})
    assert comp.coverage.iloc[0] == pytest.approx(0.5)
    assert comp.raw.iloc[0] == pytest.approx(40)


@pytest.mark.parametrize(
    ("members", "weights", "match"),
    [
        ([*MEMBERS, Member("a", "credit", 1)], WEIGHTS, "duplicate"),
        ([Member("z", "credit", 1)], WEIGHTS, "no percentile column"),
        ([Member("a", "credit", 0)], WEIGHTS, "sign"),
        ([Member("a", "theme", 1)], WEIGHTS, "carries no weight"),
        (MEMBERS, {"credit": -1.0, "breadth": 12.0}, "weights"),
    ],
)
def test_bad_inputs_are_refused(
    members: list[Member], weights: dict[str, float], match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        build(_pct([(1, 2, 3)]), members, weights)


def test_rank_is_the_expanding_percentile_after_the_minimum() -> None:
    raw = pd.Series([10.0, NAN, 30.0, 20.0, 20.0])
    out = rank(raw, min_weeks=2)
    assert np.isnan(out.iloc[0])
    assert np.isnan(out.iloc[1])
    assert out.iloc[2] == pytest.approx(75)  # 30 above 10, half itself, of 2
    assert out.iloc[3] == pytest.approx(100 * 1.5 / 3)
    assert out.iloc[4] == pytest.approx(100 * (1 + 0.5 * 2) / 4)


pcts = st.floats(0, 100) | st.just(NAN)


@st.composite
def _panels(draw: st.DrawFn) -> pd.DataFrame:
    n = draw(st.integers(4, 30))
    rows = [tuple(draw(pcts) for _ in range(3)) for _ in range(n)]
    return pd.DataFrame(rows, index=pd.date_range("1990-01-05", periods=n, freq="W-FRI"),
                        columns=["a", "b", "c"])  # fmt: skip


@settings(max_examples=200, deadline=None)
@given(_panels())
def test_parts_sum_and_coverage_follows_the_section_5_rule(pct: pd.DataFrame) -> None:
    comp = build(pct, MEMBERS, WEIGHTS)
    pub = comp.raw.notna()
    assert np.allclose(comp.parts[pub].sum(axis=1), comp.raw[pub])
    per_ind = {"a": 7.5, "b": 7.5, "c": 12.0, "leverage": 8.0}
    for t in pct.index:
        here = [k for k in "abc" if not np.isnan(pct.at[t, k])]
        assert comp.coverage[t] == pytest.approx(coverage_rule(per_ind, here))
        assert pub[t] == (comp.coverage[t] >= 0.5 - 1e-12 and bool(here))
    assert ((comp.raw[pub] >= -1e-9) & (comp.raw[pub] <= 100 + 1e-9)).all()


@settings(max_examples=200, deadline=None)
@given(_panels(), st.data())
def test_contributions_sum_to_the_change(pct: pd.DataFrame, data: st.DataObject) -> None:
    comp = build(pct, MEMBERS, WEIGHTS)
    score = rank(comp.raw, min_weeks=1)
    ok = list(score.dropna().index)
    if len(ok) < 2:
        return
    t1, t2 = sorted(data.draw(st.lists(st.sampled_from(ok), min_size=2, max_size=2, unique=True)))
    raw_c = contributions(comp, t1, t2)
    assert raw_c.sum() == pytest.approx(comp.raw[t2] - comp.raw[t1], abs=1e-9)
    rc = rank_contributions(comp, score, t1, t2)
    assert rc.sum() == pytest.approx(score[t2] - score[t1], abs=1e-9)
    inputs = rc.drop(HISTORY)
    assert (inputs * raw_c >= -1e-9).all()  # rescaling never flips a contribution


@settings(max_examples=100, deadline=None)
@given(_panels(), st.data())
def test_no_look_ahead(pct: pd.DataFrame, data: st.DataObject) -> None:
    """Truncating the inputs after t1 changes nothing on or before t1 (CLAUDE.md §2 rule 1)."""
    k = data.draw(st.integers(1, len(pct)))
    full = build(pct, MEMBERS, WEIGHTS)
    cut = build(pct.iloc[:k], MEMBERS, WEIGHTS)
    pd.testing.assert_series_equal(full.raw.iloc[:k], cut.raw)
    pd.testing.assert_series_equal(full.coverage.iloc[:k], cut.coverage)
    pd.testing.assert_series_equal(rank(full.raw, 2).iloc[:k], rank(cut.raw, 2))


# --- configuration -----------------------------------------------------------------------


def _spec_table() -> dict[str, dict[str, float]]:
    """The §7 weights table, read from the spec itself."""
    text = Path("spec/07-scores.md").read_text(encoding="utf-8")
    out = {}
    for line in text.splitlines():
        m = re.match(r"\|[^|]*\(`(\w+)`\)\s*\|\s*\w+\s*\|([^\n]*)\|$", line)
        if m:
            nums = [float(v) for v in m.group(2).split("|")]
            out[m.group(1)] = dict(
                zip(
                    ("correction_risk", "recession_risk", "bottoming", "rebound"), nums, strict=True
                )
            )
    return out


def test_category_file_matches_the_spec_table() -> None:
    table = load_categories()
    spec = _spec_table()
    assert len(spec) == 12
    for score in ("correction_risk", "recession_risk", "bottoming", "rebound"):
        assert table.weights(score) == {c: spec[c][score] for c in spec}
    assert table.weights("bear_risk") == table.weights("correction_risk")


def test_bad_category_files_are_refused(tmp_path: Path) -> None:
    good = Path("config/categories.yaml").read_text(encoding="utf-8")
    for bad in (
        good.replace(
            "correction_risk: 15, recession_risk: 15", "correction_risk: 16, recession_risk: 15", 1
        ),
        good.replace("  insiders:", "  insider:"),
        good.replace("rebound: 10}}", "}}", 1),
        "categories: [",
    ):
        p = tmp_path / "c.yaml"
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_categories(p)
    with pytest.raises(ConfigError):
        load_categories().weights("sector_rebound")


def test_members_are_every_tested_correction_indicator_with_a_weight() -> None:
    """The owner's rule: every indicator tested for Correction Risk in the step-10 scorecards,
    whatever its grade, in a category that carries Correction weight."""
    specs = load_indicators()
    table = load_categories()
    cfg = load_scores(specs, table)
    w = table.weights("correction_risk")
    with Path("reports/scorecards_v1.csv").open(encoding="utf-8") as f:
        tested = {
            r["indicator"]
            for r in csv.DictReader(f)
            if r["score"] == "correction_risk" and r["auc_train"]
            and w[specs[r["indicator"]].category] > 0
        }  # fmt: skip
    assert set(cfg.correction_risk.members) == tested
    assert cfg.bear_risk.rank_from == "correction_risk"


def test_bad_member_lists_are_refused(tmp_path: Path) -> None:
    specs = load_indicators()
    table = load_categories()
    good = Path("config/scores.yaml").read_text(encoding="utf-8")
    for bad in (
        good.replace("    - absorption\n", "    - absorption\n    - absorption\n"),
        good.replace("    - absorption\n", "    - no_such_indicator\n"),
        good.replace("    - absorption\n", "    - claims_off_low\n"),  # macro: no Correction weight
        good.replace("rank_from: correction_risk", "rank_from: recession_risk"),
    ):
        p = tmp_path / "s.yaml"
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_scores(specs, table, p)


def test_report_states_the_coverage_ceiling_and_decades() -> None:
    from datetime import datetime

    from second_derivative.backtest.composite_report import Run, build_report
    from second_derivative.conventions.calendar import NEW_YORK

    specs = load_indicators()
    table = load_categories()
    ids = load_scores(specs, table).correction_risk.members
    members = tuple(
        Member(i, specs[i].category, int(specs[i].feeds["correction_risk"])) for i in ids
    )
    idx = pd.date_range("1958-01-03", periods=200, freq="W-FRI")  # 104 weeks in the 1950s
    rng = np.random.default_rng(0)
    pct = pd.DataFrame(rng.uniform(0, 100, (200, len(ids))), index=idx, columns=list(ids))
    credit = [m.id for m in members if m.category == "credit"]
    pct.loc[idx[:150], credit] = NAN  # credit (15 points) arrives in week 151
    comp = build(pct, members, table.weights("correction_risk"))
    text = build_report(
        Run(members, pct, comp, rank(comp.raw, 10)), specs, table, 10,
        datetime(2026, 11, 21, tzinfo=NEW_YORK), "-",
    )  # fmt: skip
    # liquidity 5 + earnings 8 + leverage 15 have no member
    assert "carry 28% of the prior weight, so coverage can never exceed 72%" in text
    assert "| 1950s | 104 | 57% | 104 | 104 | 95 |" in text  # ranked from the 10th week
    assert "| 1960s | 96 | 65% | 96 | 46 | 96 |" in text  # (46 x 57% + 50 x 72%) / 96
    assert "First published week: 1958-01-03; first ranked week: 1958-03-07." in text
