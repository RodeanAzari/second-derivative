"""Negative and positive controls (spec/10 §10c.5 M6, spec/08 §8.4 tier N): how they are made,
that they are scored as their own families with tier A's hurdle, and that they never reach a
score."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import controls as ctl
from second_derivative.backtest.scorecards import Prepared, control_jobs
from second_derivative.backtest.scorecards_report import controls_section
from second_derivative.errors import ConfigError, DataError
from second_derivative.indicators.registry import load_indicators
from second_derivative.indicators.schema import IndicatorSpec
from second_derivative.ingest.academic import parse_super_bowl
from second_derivative.scores.config import load_categories, load_scores
from second_derivative.validation import montecarlo as mc
from second_derivative.validation import scorecard as sc
from second_derivative.validation.metrics import auc
from second_derivative.validation.score import hurdle_p

DATES = pd.date_range("1950-01-06", "1999-12-31", freq="W-FRI")
SETTINGS = sc.Settings(surrogates=199)


def _template(seed: int) -> sc.UsSample:
    rng = np.random.default_rng(seed)
    n = len(DATES)
    y = (np.cumsum(rng.normal(size=n)) > 0).astype(float)
    y[-52:] = np.nan  # outcome not yet known at the end
    x = np.full(n, 50.0)
    return sc.UsSample(DATES, x, y, np.ones(n, bool), np.zeros(n), 12)


# --- making the controls -----------------------------------------------------------------------


def test_block_shuffle_moves_whole_blocks_and_keeps_the_missing_start() -> None:
    x = np.array([np.nan, np.nan, 1, 2, 3, 4, 5, 6, 7.0])
    out = ctl.block_shuffle(x, 3, np.random.default_rng(4))
    assert np.isnan(out[:2]).all()
    blocks = [[1, 2, 3], [4, 5, 6], [7]]
    order = np.random.default_rng(4).permutation(3)  # the same draw the function makes
    np.testing.assert_array_equal(out[2:], np.concatenate([blocks[i] for i in order]))
    # whichever order: each block stays whole
    body = list(out[2:])
    starts = [body.index(b[0]) for b in blocks]
    for b, s in zip(blocks, starts, strict=True):
        assert body[s : s + len(b)] == b
    with pytest.raises(DataError):
        ctl.block_shuffle(x, 0, np.random.default_rng(1))
    with pytest.raises(DataError):
        ctl.block_shuffle(np.full(4, np.nan), 2, np.random.default_rng(1))


def test_block_shuffle_breaks_the_timing() -> None:
    # A real signal shuffled in 2-year blocks loses its link to the outcome.
    t = _template(1)
    known = ~np.isnan(t.y)
    x = np.where(known, 100 * t.y, 50.0)
    assert auc(t.y[known], x[known]) == pytest.approx(1.0)
    shuffled = ctl.block_shuffle(x, ctl.BLOCK_WEEKS, np.random.default_rng(2))
    assert sorted(shuffled) == sorted(x)
    assert abs(auc(t.y[known], shuffled[known]) - 0.5) < 0.25


def test_noisy_outcome_keeps_missing_rows_and_adds_absolute_noise() -> None:
    # Rare and common outcomes get the same noise, so the control is as hard at Bear Risk's
    # base rate as at Correction Risk's: AUC = Phi(1 / (sd sqrt 2)) = 0.76 at sd 1.
    for share in (0.1, 0.5):
        y = (np.random.default_rng(1).random(60000) < share).astype(float)
        y[2::3] = np.nan
        out = ctl.noisy_outcome(y, 1.0, np.random.default_rng(3))
        assert np.isnan(out[2::3]).all()
        known = ~np.isnan(y)
        assert (out[known] - y[known]).std() == pytest.approx(1.0, rel=0.02)
        assert auc(y[known], out[known]) == pytest.approx(0.760, abs=0.01)
    with pytest.raises(DataError):
        ctl.noisy_outcome(np.array([1.0, 0.0]), 0.0, np.random.default_rng(1))


def test_drawdown_from_high_by_hand() -> None:
    days = pd.bdate_range("1990-01-01", periods=6)
    closes = pd.Series([100, 110, 99, 88, 121, 110.0], index=days)
    grid = pd.DatetimeIndex([days[1], days[3], days[5]])
    np.testing.assert_allclose(ctl.drawdown_from_high(closes, grid), [0.0, 0.2, 1 - 110 / 121])
    # the high is the past 365 days' only: a peak 400 days back no longer counts
    old = pd.Series([200.0, 100.0, 90.0], index=pd.DatetimeIndex(
        ["1990-01-02", "1991-01-01", "1991-02-05"]))  # fmt: skip
    got = ctl.drawdown_from_high(old, pd.DatetimeIndex(["1991-02-06"]))
    np.testing.assert_allclose(got, [0.1])  # against 100 (1991-01-01), not 200


def test_build_makes_each_kind_for_each_score() -> None:
    t = _template(5)
    real_x = {f"ind{i}": np.linspace(0, 100, len(DATES)) for i in range(12)}
    real = {"correction_risk": real_x, "recession_risk": dict(list(real_x.items())[:3])}
    templates = {"correction_risk": t, "recession_risk": t}  # no bear_risk template
    dd = np.abs(np.sin(np.arange(len(DATES)) / 30.0))
    made = ctl.build(templates, real, dd, np.random.default_rng(7))
    again = ctl.build(templates, real, dd, np.random.default_rng(7))
    assert [c.name for c in made] == [c.name for c in again]
    for a, b in zip(made, again, strict=True):
        np.testing.assert_array_equal(a.sample.x, b.sample.x)
    by = pd.DataFrame([(c.score, c.kind, c.name.split(":")[0].rstrip("0123456789_"))
                       for c in made], columns=["score", "kind", "family"])  # fmt: skip
    counts = by.groupby(["score", "family"]).size().to_dict()
    assert counts == {
        ("correction_risk", "placebo_random_walk"): ctl.PER_KIND,
        ("correction_risk", "placebo_shuffled_dates"): ctl.PER_KIND,  # 10 of the 12 drawn
        ("correction_risk", "placebo_lagged_24m"): ctl.PER_KIND,
        ("correction_risk", "control_noisy_outcome"): 1,
        ("correction_risk", "control_drawdown_led_12m"): 1,
        ("recession_risk", "placebo_random_walk"): ctl.PER_KIND,
        ("recession_risk", "placebo_shuffled_dates"): 3,  # only 3 real indicators
        ("recession_risk", "placebo_lagged_24m"): 3,
        ("recession_risk", "control_noisy_outcome"): 1,  # no drawdown control for recessions
    }
    assert set(by[by.family.str.startswith("control")].kind) == {"positive"}
    assert set(by[by.family.str.startswith("placebo")].kind) == {"negative"}
    lagged = next(c for c in made if c.name == "placebo_lagged_24m:ind0")
    np.testing.assert_array_equal(lagged.sample.x, mc.lagged(real_x["ind0"], ctl.LAG_WEEKS))
    walk = next(c for c in made if c.name == "placebo_random_walk_01")
    assert np.isnan(walk.sample.x[: ctl.MIN_WEEKS - 1]).all()
    assert not np.isnan(walk.sample.x[ctl.MIN_WEEKS - 1 :]).any()
    # every control keeps the template's outcome and gets the default flag
    for c in made:
        np.testing.assert_array_equal(c.sample.y, t.y)
        has = ~np.isnan(c.sample.x)
        np.testing.assert_array_equal(c.sample.flag[has], (c.sample.x[has] >= 80).astype(float))
        assert np.isnan(c.sample.flag[~has]).all()


def test_the_positive_controls_carry_the_signal_the_negatives_lack() -> None:
    t = _template(9)
    made = ctl.build({"correction_risk": t}, {}, np.zeros(len(DATES)), np.random.default_rng(1))
    noisy = next(c for c in made if c.name == "control_noisy_outcome")
    rows = ~np.isnan(noisy.sample.x) & ~np.isnan(t.y)
    assert 0.7 < auc(t.y[rows], noisy.sample.x[rows]) < 0.85  # sd-1 noise: about 0.76


# --- scoring them --------------------------------------------------------------------------------


def _measured(p: float, name: str, control: str) -> sc.Card:
    return sc.Card(name, "correction_risk", "N", True, "leading", False, control=control,
                   p_hurdle=p, auc10=0.7, bss10=0.1, j10=0.4, stability=1.0, replication=1.0,
                   n_events=10, noise_line=30.0, confirm_p=0.001)  # fmt: skip


def test_controls_are_their_own_bh_families_with_tier_a_hurdle() -> None:
    frame = sc.finish([
        _measured(0.004, "neg1", "negative"),
        _measured(0.5, "neg2", "negative"),
        _measured(0.0001, "pos", "positive"),
        sc.Card("a1", "correction_risk", "A", True, "leading", False, p_hurdle=0.004,
                auc10=0.7, bss10=0.1, j10=0.4, stability=1.0, replication=1.0, n_events=10,
                noise_line=30.0, confirm_p=0.001),
    ]).set_index("indicator")  # fmt: skip
    # negatives alone: q(0.004) = 0.004 x 2/1; with the positive it would be 0.004 x 3/2
    assert frame.loc["neg1", "q"] == pytest.approx(0.008)
    assert frame.loc["pos", "q"] == pytest.approx(0.0001)
    assert frame.loc["a1", "q"] == pytest.approx(0.004)  # tier A untouched by the controls
    assert hurdle_p("N") == hurdle_p("A")
    assert frame.loc["neg1", "hurdle"]  # 0.004 < A's 0.0062: a negative that passed
    assert not frame.loc["neg2", "hurdle"]


def test_report_flags_a_negative_that_passed_and_a_positive_that_failed() -> None:
    rows = [_measured(0.5, f"placebo_random_walk_{i:02d}", "negative") for i in range(1, 20)]
    rows.append(_measured(0.001, "placebo_lagged_24m:cape", "negative"))
    rows.append(_measured(0.3, "control_noisy_outcome", "positive"))
    text = "\n".join(controls_section(sc.finish(rows)))
    assert "1 of 20 passed the hurdle" in text
    assert "a negative control passed" in text
    assert "1 (5%) had discovery p below 0.05" in text
    assert "| control_noisy_outcome | Correction Risk | n/a | 0.300 | **no** |" in text
    clean = sc.finish([_measured(0.5, f"placebo_random_walk_{i:02d}", "negative")
                       for i in range(1, 11)])  # fmt: skip
    assert "0 of 10 passed the hurdle (as required)" in "\n".join(controls_section(clean))


def test_control_jobs_draw_from_real_indicators_only_and_keep_their_seeds() -> None:
    specs = load_indicators()
    t = _template(2)

    def prepared(ids: list[str]) -> dict[str, Prepared | str]:
        out: dict[str, Prepared | str] = {}
        for i in ids:
            spec = specs[i]
            out[i] = Prepared(spec, {s: t for s in spec.feeds}, None, "once")
        return out

    common = SimpleNamespace(windows=())
    base = prepared(["cape", "curve_10y3m", "ebp"])
    jobs = control_jobs(base, common, np.zeros(len(DATES)), SETTINGS, 11)  # type: ignore[arg-type]
    names = {j.card.indicator for j in jobs}
    assert not any("super_bowl" in n for n in names)
    assert all(j.card.tier == "N" and j.card.control in ("negative", "positive") for j in jobs)
    # a tier-N indicator in the run is never drawn from, and changes no control
    with_control = {**base, **prepared(["super_bowl"]), "aaii_bears": "not ingested"}
    again = control_jobs(with_control, common, np.zeros(len(DATES)), SETTINGS, 11)  # type: ignore[arg-type]
    assert [(j.card.indicator, j.card.score, j.seed) for j in jobs] == [
        (j.card.indicator, j.card.score, j.seed) for j in again
    ]
    assert all(j.settings.surrogates == SETTINGS.surrogates for j in jobs)
    frozen = control_jobs(base, common, np.zeros(len(DATES)), SETTINGS, 11, {"A": 123})  # type: ignore[arg-type]
    assert {j.settings.surrogates for j in frozen} == {123}  # tier A's count


def test_detection_has_its_own_controls_and_never_lends_its_label() -> None:
    specs = load_indicators()
    lead, other = _template(2), _template(3)
    begins = (other.y == 1) & ~np.r_[False, other.y[:-1] == 1]
    det = replace(other, timing="coincident", in_event=other.y == 1, event_starts=begins)
    common = SimpleNamespace(windows=())
    none = np.zeros(len(DATES))
    leading: dict[str, Prepared | str] = {
        "curve_10y3m": Prepared(specs["curve_10y3m"], {"recession_risk": lead}, None, "once")
    }
    # Here the coincident one sorts first; the controls must not take its label.
    both = {"cfnai_ma3": Prepared(specs["cfnai_ma3"], {"recession_risk": det}, None, "once"),
            **leading}  # fmt: skip
    jobs = control_jobs(both, common, none, SETTINGS, 11)  # type: ignore[arg-type]
    mine = [j for j in jobs if j.card.indicator.endswith("(detection)")]
    rest = [j for j in jobs if j not in mine]
    assert all(j.sample.y is lead.y and j.card.timing == "leading" for j in rest)
    assert all(j.sample.y is det.y and j.card.timing == "coincident" for j in mine)
    assert {j.card.control for j in mine} == {"negative", "positive"}
    assert "placebo_lagged_24m:cfnai_ma3 (detection)" in {j.card.indicator for j in mine}
    assert not any("curve_10y3m" in j.card.indicator for j in mine)
    assert len({(j.card.indicator, j.card.score) for j in jobs}) == len(jobs)
    assert len({j.seed for j in jobs}) == len(jobs)
    # Their random walks are other draws than the leading ones, not the same ones again.
    x = {j.card.indicator: j.sample.x for j in jobs}
    name = "placebo_random_walk_01"
    assert not np.array_equal(x[name], x[name + " (detection)"], equal_nan=True)
    alone = control_jobs(leading, common, none, SETTINGS, 11)  # type: ignore[arg-type]
    walks = [(j.card.indicator, j.seed) for j in alone if "walk" in j.card.indicator]
    assert walks == [(j.card.indicator, j.seed) for j in rest if "walk" in j.card.indicator]


# --- tier N in the configuration ----------------------------------------------------------------


def test_tier_n_and_status_control_go_together() -> None:
    raw = load_indicators()["super_bowl"].model_dump()
    assert (raw["tier"], raw["status"]) == ("N", "control")
    with pytest.raises(ValueError, match="tier N"):
        IndicatorSpec.model_validate({**raw, "status": "phase2"})
    with pytest.raises(ValueError, match="tier N"):
        IndicatorSpec.model_validate({**raw, "tier": "C"})


def test_a_negative_control_can_never_join_a_score(tmp_path: Path) -> None:
    specs = load_indicators()
    table = load_categories()
    text = Path("config/scores.yaml").read_text(encoding="utf-8")
    first = load_scores(specs, table).correction_risk.members[0]
    bad = tmp_path / "scores.yaml"
    bad.write_text(text.replace(f"- {first}\n", f"- {first}\n    - super_bowl\n", 1), "utf-8")
    assert "super_bowl" in bad.read_text(encoding="utf-8")
    # super_bowl's category (sentiment) must carry Correction weight for the tier check to be
    # the one that fires
    assert table.weights("correction_risk")["sentiment"] > 0
    with pytest.raises(ConfigError, match="negative control"):
        load_scores(specs, table, bad)


# --- the Super Bowl results --------------------------------------------------------------------


def test_committed_super_bowl_results_parse_with_the_known_afl_wins() -> None:
    series = parse_super_bowl(Path("config/super_bowl.csv").read_bytes())["sports:super_bowl"]
    assert len(series) == 60
    assert series.index[0] == pd.Timestamp("1967-01-15")
    # Original-AFL winners 1967-1999, counted by hand from the list: Jets 1969, Chiefs 1970,
    # Dolphins 1973 and 1974, Raiders 1977, 1981 and 1984, Broncos 1998 and 1999.
    years = pd.DatetimeIndex(series.index).year
    afl = years[(series.to_numpy() == 1.0) & (years <= 1999)].tolist()
    assert afl == [1969, 1970, 1973, 1974, 1977, 1981, 1984, 1998, 1999]
    # Pre-merger NFL teams moved to the AFC count as NFL: the Colts (1971), the Steelers (1975)
    assert series[pd.Timestamp("1971-01-17")] == 0.0
    assert series[pd.Timestamp("1975-01-12")] == 0.0


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("game,date,winner,loser\nI,1967-01-15,Green Bay Packers,Kansas City Chief\n", "Chief"),
        ("game,date,winner,loser\nI,1967-01-15,Green Bay Packers,Green Bay Packers\n", "itself"),
        (
            "game,date,winner,loser\nII,1968-01-14,Green Bay Packers,Oakland Raiders\n"
            "I,1967-01-15,Green Bay Packers,Kansas City Chiefs\n",
            "rise",
        ),
        ("game,date,team,loser\nI,1967-01-15,Green Bay Packers,Kansas City Chiefs\n", "columns"),
        ("game,date,winner,loser\nI,1967-01-15,,Kansas City Chiefs\n", "blank"),
    ],
)
def test_super_bowl_parser_rejects_bad_files(body: str, error: str) -> None:
    with pytest.raises(DataError, match=error):
        parse_super_bowl(body.encode())
