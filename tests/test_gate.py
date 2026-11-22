"""The phase-1 gate report (phase 1 step 12): the composite scored like the baselines."""

import math
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from second_derivative.backtest import baselines as bl
from second_derivative.backtest import gate_report as gr
from second_derivative.backtest.composite_report import Run
from second_derivative.indicators.registry import load_indicators
from second_derivative.scores.composite import Member, build, rank
from second_derivative.scores.config import load_categories

NAN = float("nan")


def _card(dm_base: float, dm_vol: float) -> bl.Card:
    return bl.Card(
        baseline="composite", target="correction_risk", sample="training 1970-1999",
        weeks=1, spells=1, base_rate=0.3, auc=0.6, auc_ci=(0.5, 0.7), log_loss=0.6,
        brier=0.2, bss=0.01, ece=0.0, calib_intercept=NAN, calib_slope=NAN,
        dm_p_vs_base=dm_base, dm_p_vs_vol=dm_vol,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("dm_base", "dm_vol", "ok"),
    [
        (0.05, 0.05, True),
        (0.05, NAN, True),  # volatility only fell back to the base rate: nothing to test
        (0.099, 0.099, True),
        (0.10, 0.05, False),  # p must be below 0.10, not equal
        (0.05, 0.10, False),
        (0.20, 0.01, False),
        (NAN, 0.01, False),
    ],
)
def test_gate_needs_both_comparisons(dm_base: float, dm_vol: float, ok: bool) -> None:
    assert gr.passes(_card(dm_base, dm_vol)) is ok


def test_composite_features_drop_only_the_lookahead_members() -> None:
    specs = load_indicators()
    table = load_categories()
    w = table.weights("correction_risk")
    ids = ("baa_spread", "nfci", "cape", "spx_trend")  # nfci carries look-ahead risk
    assert [specs[i].lookahead_risk for i in ids] == [False, True, False, False]
    members = tuple(Member(i, specs[i].category, specs[i].feeds["correction_risk"]) for i in ids)
    idx = pd.date_range("1960-01-01", periods=80, freq="W-FRI")
    pct = pd.DataFrame(np.random.default_rng(1).uniform(0, 100, (80, 4)), idx, list(ids))
    w3 = {c: v for c, v in w.items() if c in {"credit", "valuation", "breadth"}}
    comp = build(pct, members, w3)
    r = Run(members, pct, comp, rank(comp.raw, 5))
    assert gr.lookahead_members(r, specs) == ["nfci"]
    out = gr.composite_features(r, specs, w3, 5)
    assert out[gr.ALL].notna().sum() == 76  # fully covered, ranked from the 5th week
    pd.testing.assert_series_equal(out[gr.ALL], r.score, check_names=False)
    keep = tuple(m for m in members if m.id != "nfci")
    clean = build(pct[[m.id for m in keep]], keep, w3)
    pd.testing.assert_series_equal(out[gr.NO_LA], rank(clean.raw, 5), check_names=False)
    assert not np.allclose(out[gr.ALL].iloc[4:], out[gr.NO_LA].iloc[4:])


def _study() -> bl.Study:
    dates = pd.DatetimeIndex(bl.grid())
    n = len(dates)
    rng = np.random.default_rng(5)

    def ar(phi: float) -> np.ndarray:
        e = rng.normal(size=n)
        out = np.empty(n)
        out[0] = e[0]
        for t in range(1, n):
            out[t] = phi * out[t - 1] + np.sqrt(1 - phi**2) * e[t]
        return out

    risk = ar(0.98)
    labels = pd.DataFrame(
        {"correction_risk": (risk + 0.8 * rng.normal(size=n) > 0.5).astype(float),
         "bear_risk": (risk + 0.8 * rng.normal(size=n) > 1.4).astype(float),
         "recession_risk": (rng.random(n) < 0.15).astype(float)},
        index=dates,
    )  # fmt: skip
    features = pd.DataFrame(
        {"vol_touch_prob": 1 / (1 + np.exp(risk)), "vol_touch_prob_20": 0.1 / (1 + np.exp(risk)),
         "spx_drawdown": -0.05 * np.abs(ar(0.95)), "spx_trend": 0.05 * ar(0.95),
         "baa_spread_level": 1.5 + 0.1 * ar(0.98), "curve_10y3m": ar(0.98),
         # the composite tracks risk; the clean version is noise; both 0-100 ranks from 1963
         gr.ALL: rank(pd.Series(risk, index=dates), 5).to_numpy(),
         gr.NO_LA: rank(pd.Series(ar(0.98), index=dates), 5).to_numpy()},
        index=dates,
    )  # fmt: skip
    features.loc[: pd.Timestamp("1963-01-01"), [gr.ALL, gr.NO_LA]] = np.nan
    return bl.run_study(
        features, labels, np.random.default_rng(6), boot_reps=20,
        baselines=(*bl.BASELINES, *gr.COMPOSITES),
    )  # fmt: skip


def test_composites_are_scored_like_the_baselines_and_judged() -> None:
    st = _study()
    tr = {(c.baseline, c.target): c for c in st.cards if c.sample == "training 1970-1999"}
    assert gr.passes(tr[("composite", "correction_risk")])
    assert not gr.passes(tr[("composite_no_lookahead", "correction_risk")])
    assert ("composite", "recession_risk") not in tr
    # adding forecasts leaves the baselines' own probabilities untouched
    plain = bl.run_study(
        st.features.drop(columns=[gr.ALL, gr.NO_LA]), st.labels, np.random.default_rng(6),
        boot_reps=20,
    )  # fmt: skip
    pd.testing.assert_frame_equal(plain.probs, st.probs[plain.probs.columns])
    text = gr.build_report(st, ["nfci"], datetime(2026, 11, 22, tzinfo=UTC), "snap")
    assert "**Met for: correction_risk" in text
    assert "drops `nfci`" in text
    for h in ("## Correction Risk, training 1970-1999", "## Bear Risk, replication 1990-1999"):
        assert h in text
    assert "nan" not in text.lower().replace("n/a", "")
    no_card = replace(tr[("composite", "bear_risk")], dm_p_vs_base=0.5)
    assert not gr.passes(no_card)
    assert math.isfinite(tr[("composite", "correction_risk")].log_loss)
