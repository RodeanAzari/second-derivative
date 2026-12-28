"""The power study (M7) of the repaired test: runs, baskets, verdict (spec/decisions.md
2026-12-28)."""

from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import scorecards as scs
from second_derivative.conventions.calendar import weekly_grid
from second_derivative.errors import DataError
from second_derivative.indicators.registry import load_indicators
from second_derivative.validation import pooled_study as ps
from second_derivative.validation import power_report as rep
from second_derivative.validation import power_study as pw
from second_derivative.validation import scorecard as sc
from second_derivative.validation import simulation_study as sim
from second_derivative.validation.score import hurdle_p
from second_derivative.validation.tests import benjamini_hochberg

FAST = pw.Settings(first=39, full=79, extend_at=0.03, boot_reps=10, true_weeks=2_000)
EVENTS = np.zeros(pw.WEEKS)
for _at in (300, 800, 1300, 1700, 2100, 2400):
    EVENTS[_at : _at + 40] = 1.0
REAL = pw.Real((("a", 0.95, 0), ("b", 0.98, 1040)), EVENTS, np.roll(EVENTS, 60))
WORLD = ps.PooledSettings(
    (
        ps.MarketSpec("US", 0.18, 0.10, 0, 600, False),
        ps.MarketSpec("DE", 0.16, 0.10, 120, 600, True),
        ps.MarketSpec("BE", 0.17, 0.15, 424, 600, True),
    ),
    0.65, true_months=600,
)  # fmt: skip


# --- p-values ---------------------------------------------------------------------------------


def _counting(draws: list[int], rng: np.random.Generator):  # type: ignore[no-untyped-def]
    def draw(k: int) -> np.ndarray:
        draws.append(k)
        return rng.random((k, 1))

    return draw


def test_a_small_p_is_measured_on_the_full_count_and_a_large_one_is_not() -> None:
    s = pw.Settings(first=500, full=10_000, extend_at=0.03)
    value = lambda sur: float(sur[0])  # noqa: E731
    draws: list[int] = []
    p = pw.precise_p(_counting(draws, np.random.default_rng(1)), [value], [0.5], s, 200)
    assert draws == [200, 200, 100]
    assert p[0] == pytest.approx(0.5, abs=0.08)
    draws.clear()
    p = pw.precise_p(_counting(draws, np.random.default_rng(1)), [value], [0.995], s, 200)
    assert sum(draws) == 10_000
    assert p[0] == pytest.approx(0.005, abs=0.0025)  # counted: some 50 draws lie above it
    # One small p is enough to go on for every label of the run.
    draws.clear()
    p = pw.precise_p(_counting(draws, np.random.default_rng(1)), [value] * 2, [0.5, 0.995], s, 200)
    assert sum(draws) == 10_000
    assert p[0] == pytest.approx(0.5, abs=0.02)


def test_a_p_at_the_hurdle_is_right_on_average() -> None:
    """The fault of the first study: with few draws p at the hurdle comes from a fitted tail
    that errs high, so useless indicators passed too rarely (0.2% instead of 0.6%)."""
    s = pw.Settings(first=500, full=10_000)
    rng = np.random.default_rng(2)
    observed = 1.0 - rng.random(3000) * 0.02  # uniform p between 0 and 2%
    value = lambda sur: float(sur[0])  # noqa: E731
    some = observed[:60]
    p = [pw.precise_p(lambda k: rng.random((k, 1)), [value], [o], s, 500)[0] for o in some]
    truth = (1.0 - some) <= hurdle_p("A")
    assert abs(np.mean(np.array(p) <= hurdle_p("A")) - truth.mean()) <= 0.05


# --- Runs -------------------------------------------------------------------------------------


def test_a_run_is_seeded_and_measures_every_label() -> None:
    job = pw.Job("signal", 0.97, 0, 0.5, 7)
    a, b = pw.simulate(job, REAL, FAST), pw.simulate(job, REAL, FAST)
    assert a == b
    assert a.true_auc > 0.5
    for source in ("correction", "recession", "detection"):
        assert 0 < getattr(a, source) <= 1
    assert 0 <= a.raw <= 90  # nothing has replicated before the holdout: R is 0
    null = pw.simulate(replace(job, kind="regime", strength=0.0), REAL, FAST)
    assert (null.true_auc, null.kind) == (0.5, "regime")


def test_a_run_uses_the_bear_label_and_counts_no_replication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replication = []
    score = sc.raw_score

    def watched(sk: sc.Skill, stability: float, r: float) -> float:
        replication.append(r)
        return score(sk, stability, r)

    monkeypatch.setattr(sc, "raw_score", watched)
    a = pw.simulate(pw.Job("ar1", 0.95, 0, 0.0, 3), REAL, FAST)
    assert replication == [0.0]
    assert 3 <= a.events_bear < a.events / 1.5  # falls of 20% are rarer than falls of 10%
    assert a.bear != a.correction


def test_a_late_indicator_is_tested_on_its_own_weeks_only() -> None:
    late = pw.simulate(pw.Job("ar1", 0.95, 1040, 0.0, 3), REAL, FAST)
    whole = pw.simulate(pw.Job("ar1", 0.95, 0, 0.0, 3), REAL, FAST)
    assert late.events < whole.events
    # Two recessions left after week 2,080: too few, so no p, as in the real test.
    few = pw.simulate(pw.Job("ar1", 0.95, 2080, 0.0, 3), REAL, FAST)
    assert np.isnan(few.recession)


def test_a_label_needs_its_events_after_1970_as_well() -> None:
    early = np.zeros(pw.WEEKS)  # five recessions, two of them after 1970 (week 1,044)
    for at in (100, 400, 700, 1400, 2000):
        early[at : at + 40] = 1.0
    run = pw.simulate(pw.Job("ar1", 0.95, 0, 0.0, 3), replace(REAL, recession=early), FAST)
    assert np.isnan(run.recession)
    assert run.detection > 0


def test_the_skill_parts_are_measured_from_1970(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    skill = sc.skill

    def watched(*args):  # type: ignore[no-untyped-def]
        seen.append(args[4])
        return skill(*args)

    monkeypatch.setattr(sc, "skill", watched)
    pw.simulate(pw.Job("ar1", 0.95, 0, 0.0, 3), REAL, FAST)
    assert (seen[0][0].year, seen[0][-1].year, len(seen)) == (1970, 1999, 1)


def test_a_detector_of_the_recession_label_is_found_and_the_null_is_not() -> None:
    """The label the study tests is the one it was given, week for week."""
    rng = np.random.default_rng(0)
    truth = np.r_[np.zeros(sim.BURN_IN), EVENTS, np.zeros(sim.H)] + rng.normal(0, 0.3, 3172)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sim, "ar1", lambda n, phi, r: truth)
        found = pw.simulate(pw.Job("ar1", 0.9, 0, 0.0, 1), REAL, FAST)
        shifted = replace(REAL, recession=np.roll(EVENTS, 150))
        missed = pw.simulate(pw.Job("ar1", 0.9, 0, 0.0, 1), shifted, FAST)
    assert found.recession < 0.01
    assert missed.recession > 0.2


def test_a_pooled_run_is_seeded_and_fills_unknown_months_as_production_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = pw.Job("signal", 0.97, 0, 0.8, 5)
    seen: list[list[int]] = []
    fill = sc.fill_columns

    def watched(x: np.ndarray) -> np.ndarray:
        seen.append(np.isnan(x).sum(axis=0).tolist())
        return fill(x)

    monkeypatch.setattr(sc, "fill_columns", watched)
    a = pw.simulate_pool(job, WORLD, FAST)
    assert seen == [[0, 120, 424]]
    assert a == pw.simulate_pool(job, WORLD, FAST)
    assert a.ind_corr in ps.IND_CORRS
    assert 0.5 < a.true_auc < 1
    assert 0 < a.pool <= 1


def test_the_plan_draws_persistence_and_first_week_together() -> None:
    jobs = pw.plan(REAL.spans, 30, 10, (0.3, 0.8), 5, 11)
    assert [j.kind for j in jobs] == ["ar1"] * 30 + ["regime"] * 10 + ["signal"] * 10
    assert {(j.phi, j.first_week) for j in jobs} == {(0.95, 0), (0.98, 1040)}
    assert len({j.seed for j in jobs}) == len(jobs)
    assert jobs == pw.plan(REAL.spans, 30, 10, (0.3, 0.8), 5, 11)
    out = pw.run_jobs(jobs[:3], REAL, FAST, workers=2)
    assert out.iloc[0]["correction"] == pw.simulate(jobs[0], REAL, FAST).correction


# --- Baskets ----------------------------------------------------------------------------------


def test_bh_rows_is_the_production_procedure() -> None:
    p = np.random.default_rng(3).random((50, 9)) ** 3
    p[0, :3] = p[0, 3]  # ties
    np.testing.assert_allclose(pw.bh_rows(p), [benjamini_hochberg(r) for r in p], rtol=1e-12)


def _draws(null: float, useful: float, raw: float = 40.0) -> pw.Draws:
    def one(p: float) -> tuple[np.ndarray, np.ndarray]:
        return np.full(5, p), np.full(5, raw)

    sources: tuple[pw.Source, ...] = (*pw.US_SOURCES, "pool")
    return {(s, u): one(useful if u else null) for s in sources for u in (False, True)}


def _tests(n: int, tier: str = "A", score: str = "s", area: str = "market") -> list[pw.RealTest]:
    return [pw.RealTest(area, tier, score, "leading", "correction")] * n


def test_baskets_by_hand() -> None:
    rng = np.random.default_rng(4)
    every = np.ones(50, dtype=bool)
    clean = pw.draw_baskets(_tests(50), _draws(0.5, 1e-6), 0.2, 30, rng)[pw.JUDGED]
    assert (clean.useful.sum(axis=1) == 10).all()
    assert (clean.false_share(every), clean.any_false(every), clean.power(every)) == (0, 0, 1)
    dirty = pw.draw_baskets(_tests(50), _draws(1e-6, 1e-6), 0.2, 30, rng)[pw.JUDGED]
    assert dirty.false_share(every) == pytest.approx(0.8)
    assert dirty.false_finds(every) == pytest.approx(40)
    assert dirty.null_grade_c(30.0) == 1.0
    assert dirty.null_grade_c(45.0) == 0.0  # the noise line lies above their score
    # The hurdle: p = 0.003 passes tier A (0.0062) and fails tier B (0.00135).
    mixed = _tests(10) + _tests(10, tier="B")
    b = pw.draw_baskets(mixed, _draws(0.5, 0.003), 1.0, 5, rng)[pw.JUDGED]
    assert b.passed[:, :10].all()
    assert not b.passed[:, 10:].any()


def test_the_false_share_is_of_the_finds_averaged_over_baskets() -> None:
    passed = np.array([[True, True, False, False], [False] * 4, [True, False, False, False]])
    useful = np.array([[True, False, True, False]] * 3)
    b = pw.Baskets(passed, useful, np.full((3, 4), np.nan))
    every = np.ones(4, dtype=bool)
    assert b.false_share(every) == pytest.approx((1 / 2 + 0 + 0) / 3)
    assert b.false_finds(every) == b.any_false(every) == pytest.approx(1 / 3)
    assert b.power(every) == pytest.approx(2 / 6)
    assert b.false_share(np.array([False, True, False, False])) == pytest.approx(1 / 3)


REPAIR_4 = "tier and score (repair 4)"


def test_families_decide_who_pays_for_whose_tests() -> None:
    """One useful test at p = 0.004: alone in its family it passes; among 49 hopeless ones
    (q = 0.2) it does not, whatever their tier, score or area."""
    draws = _draws(0.5, 0.004)
    joint, apart, repair_4 = rules = list(pw.FAMILY_RULES)
    assert (joint, repair_4) == (pw.JUDGED, REPAIR_4)

    def first_passes(others: list[pw.RealTest]) -> dict[str, bool]:
        rng = np.random.default_rng(5)
        got = pw.draw_baskets([*_tests(1), *others], draws, 0.02, 400, rng, rules)
        out = {}
        for rule, b in got.items():
            first = b.useful[:, 0]
            assert 0 < first.sum() < 400
            assert not b.passed[~first].any()  # as one of 49, q is 0.196
            out[rule] = bool(b.passed[first, 0].all())
        return out

    assert first_passes(_tests(49, score="other")) == {joint: False, apart: False, repair_4: True}
    assert first_passes(_tests(49, tier="B")) == {joint: False, apart: False, repair_4: True}
    assert first_passes(_tests(49, area="sector 1")) == {joint: False, apart: True, repair_4: True}
    # Both sector batches are one family.
    sectors = [*_tests(1, area="sector 1"), *_tests(49, area="sector 2")]
    b = pw.draw_baskets(sectors, draws, 0.02, 400, np.random.default_rng(5), rules)
    assert not b[apart].passed.any()


def test_many_small_families_let_false_finds_add_up() -> None:
    """The question of the study: with exact p-values, 30 families of one tier-A test each make
    30 x 0.0062 false finds, one family of 30 at most a chance of 10%."""
    rng = np.random.default_rng(6)
    p = rng.random(200_000)
    draws = {key: (p, p * np.nan) for key in _draws(0.5, 0.5)}
    every = np.ones(30, dtype=bool)
    lonely = [pw.RealTest("market", "A", str(i), "leading", "correction") for i in range(30)]
    b = pw.draw_baskets(lonely, draws, 0.0, 20_000, rng, [REPAIR_4])[REPAIR_4]
    assert b.false_finds(every) == pytest.approx(30 * hurdle_p("A"), rel=0.08)
    one = pw.draw_baskets(lonely, draws, 0.0, 20_000, rng)[pw.JUDGED]
    assert one.any_false(every) == pytest.approx(0.10, abs=0.01)
    assert one.any_false(every) < b.any_false(every)


def test_draws_come_from_the_right_runs() -> None:
    runs = pd.DataFrame({
        "kind": ["ar1", "regime", "signal"], "correction": [0.1, np.nan, 0.01],
        "bear": [0.2, 0.3, 0.02], "recession": [0.4, 0.5, 0.9], "detection": [0.6, 0.7, 0.9],
        "raw": [5.0, np.nan, 50.0],
    })  # fmt: skip
    pool = pd.DataFrame({"kind": ["ar1", "signal"], "pool": [0.8, 0.03]})
    d = pw.draws_of(runs, pool)
    assert d["correction", False][0].tolist() == [0.1]  # no p, no draw
    assert d["bear", False][0].tolist() == [0.2, 0.3]
    assert np.isnan(d["bear", False][1]).all()  # its score is Correction Risk's
    assert d["recession", False][0].tolist() == [0.4, 0.5]
    assert d["recession", True][0].tolist() == [0.01]  # signals do not drive recessions
    assert d["pool", True][0].tolist() == [0.03]


# --- Real inputs, verdict and report ----------------------------------------------------------


def test_real_tests_keep_their_families_and_nearest_study() -> None:
    def table(rows: list[tuple[str, str, str, str, str]]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=["indicator", "tier", "score", "status", "control"])

    market = table([
        ("curve_10y3m", "A", "correction_risk", "tested", ""),
        ("curve_10y3m", "A", "recession_risk", "tested", ""),
        ("sahm", "A", "recession_risk", "tested", ""),
        ("cape", "A", "bear_risk", "tested", ""),
        ("coppock_curve", "C", "rebound", "tested", ""),
        ("mood_safe_haven", "C", "bottoming", "tested", ""),
        ("vix_term", "A", "correction_risk", "not enough events before 2000", ""),
        ("control_noisy_outcome", "N", "correction_risk", "tested", "positive"),
    ])  # fmt: skip
    sector = table([
        ("sg__relative_strength_12m", "A", "sector_relative_risk", "tested", ""),
        ("energy__rig_count", "B", "sector_correction_risk", "tested", ""),
    ])  # fmt: skip
    got = rep.real_tests(market, [sector], load_indicators(), frozenset({"curve_10y3m"}))
    assert [t.source for t in got] == [
        "pool", "recession", "detection", "bear", "correction", "correction", "pool", "correction",
    ]  # fmt: skip
    assert got[2].timing == "coincident"
    assert [t.area for t in got] == ["market"] * 6 + ["sector 1"] * 2


def test_the_recession_labels_are_taken_by_position_not_by_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: the real grid's day is a Thursday in a holiday week; matching Fridays left
    gaps that split 8 recessions into 23."""
    grid = pd.DatetimeIndex(weekly_grid(date(1950, 1, 1), date(1999, 12, 31)))
    assert len(grid.intersection(pw.DATES)) < pw.WEEKS < len(grid)
    y = pd.DataFrame({"recession_risk": np.arange(len(grid)), scs.DETECTION: 0.0}, index=grid)
    monkeypatch.setattr(rep, "load_indicators", dict)
    real = rep.real_inputs(None, SimpleNamespace(labels=y))  # type: ignore[arg-type]
    np.testing.assert_array_equal(real.recession, np.arange(len(grid))[-pw.WEEKS :])
    with pytest.raises(DataError, match="must run to"):
        rep.real_inputs(None, SimpleNamespace(labels=y.iloc[:-1]))  # type: ignore[arg-type]


def test_the_made_up_pool_has_the_real_spans() -> None:
    months = pd.date_range("1950-01-01", periods=ps.MONTHS, freq="MS")
    y = pd.DataFrame({"US": 0.0, "BE": 0.0}, index=months)
    y.iloc[:423, 1] = np.nan
    y.iloc[500:510, 1] = 1.0
    pool = rep.RealPool(y, {"BE": 1.5}, {"US": 0.10, "BE": 0.15})
    us, be = pool.samples()
    assert (us.first_month, us.last_month, us.monthly_average, us.vol) == (0, 600, False, sim.VOL)
    assert (be.first_month, be.last_month, be.monthly_average) == (423, 600, True)
    assert be.vol == pytest.approx(rep.VOL_SCALE * sim.VOL * 1.5)
    assert pool.spells == 1


def _line(share: float, false: float, grade_c: float = 0.0, rule: str = pw.JUDGED) -> rep.Line:
    return rep.Line(share, rule, "market", false, 0.01, 0.1, 0.1, 0.3, grade_c)


def _size(rejected: int, n: int = 1000, level: float = 0.05) -> rep.SizeTest:
    return rep.SizeTest("ar1", "bear", level, n, rejected)


def test_the_verdict_follows_the_design() -> None:
    good, sizes = [_line(0.0, 0.5), _line(0.05, 0.10)], [_size(50)] * 20
    assert rep.verdict(good, sizes) == rep.Verdict(True, True, True)  # 0% useful is not judged
    assert not rep.verdict([*good, _line(0.2, 0.101)], sizes).false_ok
    other = _line(0.2, 0.9, 0.9, REPAIR_4)
    assert rep.verdict([*good, other], sizes) == rep.Verdict(True, True, True)  # only shown
    assert not rep.verdict([*good, _line(0.1, 0.0, 0.051)], sizes).grade_c_ok
    # 20 tests share the 1%: 70 of 1,000 (p 0.004) pass, 76 (p 0.0002) do not.
    assert 0.0005 < _size(70).p < 0.01
    assert rep.verdict(good, [*sizes[1:], _size(70)]).size_ok
    assert not rep.verdict(good, [*sizes[1:], _size(76)]).size_ok


def test_the_noise_line_is_the_95th_percentile_of_the_useless() -> None:
    runs = pd.DataFrame({"kind": ["ar1"] * 51 + ["regime"] * 50 + ["signal"] * 30,
                         "raw": [*range(101), *[90.0] * 30]})  # fmt: skip
    runs["raw"] = runs["raw"].astype("float64")
    assert rep.noise_line(runs) == pytest.approx(95.0)


def test_a_small_study_runs_from_end_to_end() -> None:
    runs = pw.run_jobs(pw.plan(REAL.spans, 6, 3, (0.8,), 3, 1), REAL, FAST, workers=2)
    pool = pw.run_jobs(pw.plan(REAL.spans, 3, 2, (0.8,), 2, 2), WORLD, FAST, workers=2)
    assert set(pw.US_SOURCES) < set(runs.columns)
    tests = [*_tests(6), *_tests(4, tier="B", area="sector 1"),
             pw.RealTest("market", "A", "r", "coincident", "detection"),
             pw.RealTest("market", "A", "r", "leading", "pool")]  # fmt: skip
    lines = rep.basket_lines(tests, runs, pool, 200, 3, resamples=5)
    assert len(lines) == len(rep.SHARES) * len(pw.FAMILY_RULES) * 2
    assert len(rep.size_tests(runs, pool)) == 20
    months = pd.date_range("1950-01-01", periods=ps.MONTHS, freq="MS")
    y = pd.DataFrame({"US": 0.0, "DE": 0.0}, index=months)
    y.iloc[100:110] = 1.0
    real_pool = rep.RealPool(y, {"DE": 1.0}, {"US": 0.1, "DE": 0.1})
    labels = pd.DataFrame({"correction_risk": EVENTS, "bear_risk": EVENTS})
    text = rep.build_report(
        REAL, real_pool, tests, runs, pool, (12, 7), lines, FAST, 200, 3,
        datetime(2026, 12, 28, tzinfo=UTC), SimpleNamespace(labels=labels),  # type: ignore[arg-type]
        "abc123",
    )  # fmt: skip
    assert "code `abc123`" in text
    for heading in ("## Verdict", "## False finds", "## Test size", "## Power",
                    "## Accuracy Score", "## How close", "## Limits"):  # fmt: skip
        assert heading in text
    assert "changes no hurdle" in text
    assert "nan" not in text


def test_the_study_never_writes_a_frozen_file() -> None:
    """`sd m7` used to rewrite config/hurdles.yaml and config/market_labels.yaml."""
    source = Path("src/second_derivative/cli.py").read_text(encoding="utf-8")
    body = source[source.index("def _m7(") : source.index("def _scorecards(")]
    assert "config/" not in body
    assert "write_text" not in body
    # The code version is read before the first file is saved, which would mark it "dirty".
    assert body.index("= git_hash()") < body.index(".to_csv(")
    for path in (rep.REPORT, rep.RUNS, rep.POOL_RUNS):
        assert path.parts[0] == "reports"
