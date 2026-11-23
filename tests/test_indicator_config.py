"""Normalisation, the indicator YAML schema (CLAUDE.md §6) and the loader."""

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydantic
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.errors import ConfigError
from second_derivative.indicators import transforms as tf
from second_derivative.indicators.normalize import (
    expanding_percentile,
    oriented_score,
    threshold_flag,
)
from second_derivative.indicators.registry import (
    apply_transform,
    input_series,
    load_indicator,
    load_indicators,
    store_series_id,
)
from second_derivative.indicators.schema import IndicatorSpec, SeriesRef


def s(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2000-01-03", periods=len(values)), dtype=float)


# --- normalisation ---------------------------------------------------------------------------


def test_expanding_percentile_hand_values() -> None:
    out = expanding_percentile(s([5, 3, 5, np.nan, 9, 1]))
    # 5: alone -> 50; 3: below none of {3,5} -> 25; 5: {3,5,5} one below, two equal -> 66.7;
    # 9: top of 4 -> 87.5; 1: bottom of 5 -> 10.
    np.testing.assert_allclose(out.to_numpy(), [50, 25, 200 / 3, np.nan, 87.5, 10])


def test_min_periods_and_orientation() -> None:
    x = s([1, 2, 3, 4])
    assert expanding_percentile(x, min_periods=3).iloc[:2].isna().all()
    np.testing.assert_allclose(oriented_score(x, -1).to_numpy(), 100 - expanding_percentile(x))
    with pytest.raises(ValueError, match="sign"):
        oriented_score(x, 0)


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=80), st.integers(0, 79))
def test_percentile_uses_only_the_past_and_stays_in_range(values: list[float], cut: int) -> None:
    x = s(values)
    cut = min(cut, len(x) - 1)
    full = expanding_percentile(x)
    assert ((full > 0) & (full < 100)).all()
    np.testing.assert_allclose(expanding_percentile(x.iloc[: cut + 1]), full.iloc[: cut + 1])


def test_threshold_flag() -> None:
    x = s([0.4, 0.5, np.nan, 0.6])
    np.testing.assert_allclose(threshold_flag(x, 0.5, above=True), [0, 1, np.nan, 1])
    np.testing.assert_allclose(threshold_flag(x, 0.5, above=False), [1, 1, np.nan, 0])


# --- schema and loader -----------------------------------------------------------------------

EXAMPLE: dict[str, Any] = {
    "id": "claims_off_low",
    "name": "Initial claims 4-week average vs its 52-week low",
    "category": "macro",
    "source": {
        "provider": "alfred",
        "series": "IC4WSA",
        "frequency": "weekly",
        "vintages": True,
        "publication_lag_days": 5,
        "history_start": "1967-01-28",
    },
    "transform": {"type": "distance_from_rolling_min", "window": {"days": 364}, "ratio": True},
    "scope": "market",
    "feeds": {"recession_risk": 1, "correction_risk": 1},
    "thresholds": [{"name": "warning", "value": 0.20, "unit": "fraction", "above": True}],
    "phase_tags": ["top"],
    "min_history_months": 60,
    "max_staleness_days": 21,
    "lookahead_risk": False,
    "evidence": "Claims rise off their low before recessions.",
    "citation": "spec/08 §8.1",
    "status": "mvp",
    "tier": "A",
    "family": "labor",
    "hypothesis": "Layoffs rise early in a downturn; RRS +.",
    "primary_target": {"score": "recession_risk", "horizon_months": 12, "statistic": "auc"},
    "timing": "leading",
}


def write(tmp_path: Path, data: dict[str, Any], name: str | None = None) -> Path:
    path = tmp_path / f"{name or data['id']}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_example_loads(tmp_path: Path) -> None:
    spec = load_indicator(write(tmp_path, EXAMPLE), {"claims_off_low"})
    assert spec.feeds == {"recession_risk": 1, "correction_risk": 1}
    assert spec.transform.type == "distance_from_rolling_min"


def broken(path: str, value: Any) -> dict[str, Any]:
    data = copy.deepcopy(EXAMPLE)
    *parents, leaf = path.split(".")
    node = data
    for key in parents:
        node = node[key]
    if value is None:
        del node[leaf]
    else:
        node[leaf] = value
    return data


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("category", "vibes", "category"),
        ("feeds.recession_risk", 2, "feeds"),
        ("feeds", {"correction_risk": 1}, "primary_target"),
        ("hypothesis", None, "hypothesis"),
        ("transform.type", "magic", "transform"),
        ("transform.window", {"days": 364, "periods": 52}, "exactly one"),
        ("transform.ratio", None, "ratio"),
        ("source.provider", "bloomberg", "provider"),
        ("unexpected_field", 1, "unexpected_field"),
        ("tier", "P", "combination"),
        ("sectors", ["semis"], "sectors"),
        ("thresholds", [{"name": "w", "value": 1, "unit": "x"}], "above"),
    ],
)
def test_bad_fields_are_rejected(tmp_path: Path, path: str, value: Any, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        load_indicator(write(tmp_path, broken(path, value)), {"claims_off_low"})


def test_id_must_match_file_and_registry(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="file name"):
        load_indicator(write(tmp_path, EXAMPLE, name="other"), {"claims_off_low"})
    with pytest.raises(ConfigError, match="not in"):
        load_indicator(write(tmp_path, EXAMPLE), {"sahm"})


def test_custom_transform_must_exist(tmp_path: Path) -> None:
    data = broken("transform", {"type": "custom", "function": "absorption_ratio"})
    with pytest.raises(ConfigError, match="not implemented"):
        load_indicator(write(tmp_path, data), {"claims_off_low"})
    nested = broken(
        "transform",
        {"type": "streak", "negative": True, "of": {"type": "custom", "function": "nope"}},
    )
    with pytest.raises(ConfigError, match="not implemented"):
        load_indicator(write(tmp_path, nested), {"claims_off_low"})


def test_load_indicators_reads_a_directory(tmp_path: Path) -> None:
    write(tmp_path, EXAMPLE)
    registry = tmp_path / "registry.csv"
    registry.write_text("id,name\nclaims_off_low,x\n", encoding="utf-8")
    assert list(load_indicators(tmp_path, registry)) == ["claims_off_low"]


def test_apply_transform_dispatches_and_nests() -> None:
    x = s([10, 9, 8, 12, 11])
    spec = IndicatorSpec.model_validate(
        broken("transform", {"type": "streak", "negative": True,
                             "of": {"type": "change", "window": {"periods": 1}}})
    )  # fmt: skip
    np.testing.assert_allclose(apply_transform(spec.transform, x), [np.nan, 1, 2, 0, 1])
    two = IndicatorSpec.model_validate(
        broken("transform", {"type": "spread", "other": {"provider": "fred", "series": "Y"}})
    )
    y = s([1, 1, 1, 1, 1])
    np.testing.assert_allclose(apply_transform(two.transform, x, {"fred:Y": y}), x - 1)
    with pytest.raises(ConfigError, match="not supplied"):
        apply_transform(two.transform, x)


W = {"periods": 2}
OTHER = {"provider": "fred", "series": "Y"}
DISPATCH: list[tuple[dict[str, Any], Any]] = [
    ({"type": "level"}, lambda x, y: tf.level(x)),
    ({"type": "change", "window": W}, lambda x, y: tf.change(x, tf.Window(periods=2))),
    ({"type": "pct_change", "window": W}, lambda x, y: tf.pct_change(x, tf.Window(periods=2))),
    ({"type": "yoy"}, lambda x, y: tf.yoy(x)),
    ({"type": "distance_from_rolling_min", "window": W, "ratio": False},
     lambda x, y: tf.distance_from_rolling_min(x, tf.Window(periods=2), False)),
    ({"type": "distance_from_rolling_max", "window": W, "ratio": True},
     lambda x, y: tf.distance_from_rolling_max(x, tf.Window(periods=2), True)),
    ({"type": "drawdown", "window": W}, lambda x, y: tf.drawdown(x, tf.Window(periods=2))),
    ({"type": "zscore_rolling", "window": {"periods": 3}},
     lambda x, y: tf.zscore_rolling(x, tf.Window(periods=3))),
    ({"type": "above_ma", "periods": 2}, lambda x, y: tf.above_ma(x, 2)),
    ({"type": "ma_cross_count", "periods": 2, "window": W},
     lambda x, y: tf.ma_cross_count(x, 2, tf.Window(periods=2))),
    ({"type": "ratio", "other": OTHER}, lambda x, y: tf.ratio(x, y)),
    ({"type": "spread", "other": OTHER}, lambda x, y: tf.spread(x, y)),
    ({"type": "excess_over", "other": OTHER, "window": W},
     lambda x, y: tf.excess_over(x, y, tf.Window(periods=2))),
    ({"type": "count_in_window", "of": {"type": "level"}, "threshold": 10, "above": True,
      "window": W}, lambda x, y: tf.count_in_window(x, 10, True, tf.Window(periods=2))),
    ({"type": "detrend", "min_periods": 3}, lambda x, y: tf.detrend(x, 3)),
]  # fmt: skip


@pytest.mark.parametrize(("transform", "direct"), DISPATCH)
def test_every_transform_type_dispatches(transform: dict[str, Any], direct: Any) -> None:
    x = s([10, 9, 8, 12, 11, 13])
    y = s([2, 3, 2, 4, 5, 4])
    spec = IndicatorSpec.model_validate(broken("transform", transform))
    np.testing.assert_allclose(apply_transform(spec.transform, x, {"fred:Y": y}), direct(x, y))


def test_custom_dispatch_passes_params_and_series(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(x: pd.Series, y: pd.Series, k: float) -> pd.Series:
        return x * k - y

    monkeypatch.setitem(tf.CUSTOM, "fake", fake)
    spec = IndicatorSpec.model_validate(
        broken("transform", {"type": "custom", "function": "fake", "params": {"k": 2.0},
                             "others": [OTHER]})
    )  # fmt: skip
    x, y = s([1, 2]), s([1, 1])
    np.testing.assert_allclose(apply_transform(spec.transform, x, {"fred:Y": y}), [1, 3])
    monkeypatch.delitem(tf.CUSTOM, "fake")
    with pytest.raises(ConfigError, match="not implemented"):
        apply_transform(spec.transform, x, {"fred:Y": y})


def test_unreadable_and_bad_yaml(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_indicator(tmp_path / "missing.yaml", set())
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_indicator(bad, set())


def test_input_series_subtracts_minus() -> None:
    data = broken("source.minus", {"provider": "fred", "series": "GS10"})
    data["source"]["series"] = "BAA"
    data["source"]["provider"] = "fred"
    spec = IndicatorSpec.model_validate(data)
    baa, gs10 = s([7, 8, 9]), s([4, 4, 5])
    out = input_series(spec, {"fred:BAA": baa, "fred:GS10": gs10})
    np.testing.assert_allclose(out, [3, 4, 4])
    with pytest.raises(ConfigError, match="not supplied"):
        input_series(spec, {"fred:BAA": baa})
    plain = IndicatorSpec.model_validate(EXAMPLE)
    assert input_series(plain, {"alfred:IC4WSA": baa}) is baa


@pytest.mark.parametrize(
    ("provider", "series", "expected"),
    [("fred", "T10Y3M", "fred:T10Y3M"), ("alfred", "IC4WSA", "fred:IC4WSA"),
     ("prices", "^GSPC", "yahoo:^GSPC:close"), ("prices", "^GSPC:volume", "yahoo:^GSPC:volume"),
     ("cboe", "VIX3M", "cboe:VIX3M"),
     ("shiller", "cape", "shiller:cape"), ("fed_ebp", "ebp", "fed_ebp:ebp"),
     ("aaii", "bearish", None), ("finra", "margin_debt", "finra:margin_debt")],
)  # fmt: skip
def test_store_series_id(provider: str, series: str, expected: str | None) -> None:
    ref = SeriesRef.model_validate({"provider": provider, "series": series})
    assert store_series_id(ref) == expected


def test_repository_indicators_all_validate() -> None:
    # Every committed YAML passes the schema and registry checks (CLAUDE.md 15.3).
    specs = load_indicators()
    assert len(specs) >= 35


PANEL = {"provider": "french", "series": "49_Industry_Portfolios_daily:*"}


def panel_spec(transform: dict[str, Any], minus: dict[str, str] | None = None) -> dict[str, Any]:
    data = copy.deepcopy(EXAMPLE)
    data["source"].update({"provider": PANEL["provider"], "series": PANEL["series"]})
    if minus is not None:
        data["source"]["minus"] = minus
    data["transform"] = transform
    return data


def test_panel_source_needs_a_custom_transform() -> None:
    ok = IndicatorSpec.model_validate(panel_spec({"type": "custom", "function": "f"}))
    assert SeriesRef.model_validate(PANEL).is_panel
    assert ok.source.series.endswith(":*")
    with pytest.raises(pydantic.ValidationError, match="panel"):
        IndicatorSpec.model_validate(panel_spec({"type": "level"}))
    with pytest.raises(pydantic.ValidationError, match="panel"):
        IndicatorSpec.model_validate(
            panel_spec({"type": "custom", "function": "f"}, {"provider": "fred", "series": "X"})
        )


def test_panels_reach_custom_transforms_only(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 5.0]}, index=s([0, 0]).index)

    def row_sum(x: pd.DataFrame, y: pd.Series) -> pd.Series:
        return x.sum(axis=1) + y

    monkeypatch.setitem(tf.CUSTOM, "row_sum", row_sum)
    spec = IndicatorSpec.model_validate(
        panel_spec({"type": "custom", "function": "row_sum", "others": [OTHER]})
    )
    x = input_series(spec, {"french:49_Industry_Portfolios_daily:*": frame})
    assert x is frame
    np.testing.assert_allclose(apply_transform(spec.transform, x, {"fred:Y": s([1, 1])}), [5, 8])
    with pytest.raises(ConfigError, match="panel"):
        apply_transform(IndicatorSpec.model_validate(EXAMPLE).transform, frame)
    two = IndicatorSpec.model_validate(broken("transform", {"type": "ratio", "other": OTHER}))
    with pytest.raises(ConfigError, match="panel"):
        apply_transform(two.transform, s([1, 2]), {"fred:Y": frame})
