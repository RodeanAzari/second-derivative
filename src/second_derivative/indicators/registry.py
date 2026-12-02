"""Load indicator YAMLs (`config/indicators/<id>.yaml`) and apply their transforms."""

import csv
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pydantic
import yaml

from second_derivative.errors import ConfigError
from second_derivative.indicators import custom as _custom  # noqa: F401  # registers CUSTOM
from second_derivative.indicators import transforms as tf
from second_derivative.indicators.schema import (
    AboveMa,
    Change,
    CountInWindow,
    Custom,
    Distance,
    Drawdown,
    ExcessOver,
    IndicatorSpec,
    Level,
    MaCrossCount,
    SeriesRef,
    Streak,
    Transform,
    TwoSeries,
    WindowSpec,
    Yoy,
    ZScore,
    splice_ref,
)
from second_derivative.sectors.registry import DEFAULT_DIR as SECTORS_DIR
from second_derivative.sectors.registry import load_sectors

INDICATOR_DIR = Path("config/indicators")
REGISTRY_CSV = Path("research/indicator_registry.csv")


def registry_ids(path: Path = REGISTRY_CSV) -> set[str]:
    """Return every indicator id in the research registry."""
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["id"] for row in csv.DictReader(handle)}


def _custom_functions(t: Transform) -> list[str]:
    if isinstance(t, Custom):
        return [t.function]
    if isinstance(t, Streak | CountInWindow):
        return _custom_functions(t.of)
    return []


def load_indicator(path: Path, known_ids: set[str]) -> IndicatorSpec:
    """Return one validated indicator; any problem raises `ConfigError` naming the file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = IndicatorSpec.model_validate(raw)
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML: {exc}") from exc
    except pydantic.ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if spec.id != path.stem:
        raise ConfigError(f"{path}: id {spec.id!r} does not match the file name")
    if spec.id not in known_ids:
        raise ConfigError(f"{path}: id {spec.id!r} is not in {REGISTRY_CSV}")
    missing = [name for name in _custom_functions(spec.transform) if name not in tf.CUSTOM]
    if missing:
        raise ConfigError(f"{path}: custom transform not implemented: {missing}")
    return spec


MARKET = frozenset({"market"})
SECTOR = frozenset({"sector_generic", "sector_specific"})


def load_indicators(
    directory: Path = INDICATOR_DIR,
    registry: Path = REGISTRY_CSV,
    scopes: frozenset[str] = MARKET,
    sectors_dir: Path = SECTORS_DIR,
) -> dict[str, IndicatorSpec]:
    """Return the indicators in `directory` whose scope is in `scopes` (market by default, so
    the market scores never see sector indicators), keyed by id. Every file is validated,
    whatever its scope; a sector-generic indicator must give signs for exactly the sectors in
    `sectors_dir`, a sector-specific one for exactly the sectors it lists (which must exist)."""
    known = registry_ids(registry)
    specs = [load_indicator(p, known) for p in sorted(directory.glob("*.yaml"))]
    sector_specs = [s for s in specs if s.scope != "market"]
    if sector_specs:
        sector_ids = {c.id for c in load_sectors(sectors_dir)}
        for spec in sector_specs:
            signed = set(spec.sector_feeds)
            if spec.scope == "sector_generic" and signed != sector_ids:
                raise ConfigError(
                    f"{spec.id}: sector_feeds must cover exactly the sectors in {sectors_dir}: "
                    f"missing {sorted(sector_ids - signed)}, unknown {sorted(signed - sector_ids)}"
                )
            if spec.scope == "sector_specific" and signed != set(spec.sectors):
                raise ConfigError(f"{spec.id}: sector_feeds must cover exactly its sectors")
            if not signed <= sector_ids or not set(spec.sectors) <= sector_ids:
                raise ConfigError(f"{spec.id}: unknown sectors")
    return {s.id: s for s in specs if s.scope in scopes}


def series_key(ref: SeriesRef) -> str:
    """Return the key under which a second input series is passed to `apply_transform`."""
    return f"{ref.provider}:{ref.series}"


# How a YAML provider maps onto the store's series ids (`config/publication_lags.yaml`).
_STORE_PREFIX = {"fred": "fred", "alfred": "fred", "cboe": "cboe", "shiller": "shiller",
                 "fed_ebp": "fed_ebp", "french": "french", "finra": "finra",
                 "iacoviello": "iacoviello", "epu": "epu", "philly_fed": "philly_fed",
                 "ludvigson": "ludvigson", "fed_gsw": "fed_gsw", "gfz": "gfz",
                 "goyal": "goyal", "barnichon": "barnichon", "ritter": "ritter",
                 "frbsf": "frbsf", "fed_fci": "fed_fci", "worldbank": "worldbank",
                 "eia": "eia", "noaa": "noaa", "dol": "dol", "bls": "bls",
                 "oecd": "oecd", "sports": "sports", "wsts": "wsts", "nahb": "nahb"}  # fmt: skip


def store_series_id(ref: SeriesRef) -> str | None:
    """Return the store's series id for a YAML series, or None if that source is not ingested.

    Prices are Yahoo index closes (`prices` + `^GSPC` -> `yahoo:^GSPC:close`); another field
    is named after a colon (`^GSPC:volume` -> `yahoo:^GSPC:volume`).
    """
    if ref.provider == "prices":
        return f"yahoo:{ref.series}" if ":" in ref.series else f"yahoo:{ref.series}:close"
    prefix = _STORE_PREFIX.get(ref.provider)
    return f"{prefix}:{ref.series}" if prefix else None


Data = pd.Series | pd.DataFrame  # a series, or a panel (every series of a dataset, ":*")


def input_series(spec: IndicatorSpec, data: Mapping[str, Data]) -> Data:
    """Return the series an indicator's transform starts from: its source series, minus
    `source.minus` (aligned to the source's dates) when given, or joined after
    `source.splice` (the older series before it starts) when given. `data` is keyed by `series_key`;
    a panel source (series ending ":*") is a frame with one column per series."""
    refs = [SeriesRef(provider=spec.source.provider, series=spec.source.series)]
    if spec.source.minus is not None:
        refs.append(spec.source.minus)
    if spec.source.splice is not None:
        refs.append(splice_ref(spec.source.splice))
    missing = [series_key(r) for r in refs if series_key(r) not in data]
    if missing:
        raise ConfigError(f"{spec.id}: series not supplied: {missing}")
    x = data[series_key(refs[0])]
    tf.check_series(x, spec.id)
    if len(refs) == 1:
        return x
    if spec.source.splice is not None:
        old = data[series_key(refs[1])]
        if isinstance(x, pd.DataFrame) or isinstance(old, pd.DataFrame):
            raise ConfigError(f"{spec.id}: splice needs single series, not panels")
        return tf.splice(x, old, ratio=spec.source.splice.method == "ratio")
    y = data[series_key(refs[1])]
    if isinstance(x, pd.DataFrame) or isinstance(y, pd.DataFrame):
        raise ConfigError(f"{spec.id}: source.minus needs single series, not panels")
    return tf.spread(x, y)


def _window(w: WindowSpec) -> tf.Window:
    return tf.Window(periods=w.periods, days=w.days)


def apply_transform(t: Transform, x: Data, others: Mapping[str, Data] | None = None) -> pd.Series:
    """Return transform `t` of `x`; `others` holds second inputs keyed by `series_key`.

    Panels (frames) are accepted only by custom transforms, which receive them as they are."""
    tf.check_series(x)
    extra = others or {}

    def other(ref: SeriesRef) -> Data:
        key = series_key(ref)
        if key not in extra:
            raise ConfigError(f"transform needs series {key!r}, which was not supplied")
        return extra[key]

    if isinstance(t, Custom):
        fn_custom = tf.CUSTOM.get(t.function)
        if fn_custom is None:
            raise ConfigError(f"custom transform not implemented: {t.function!r}")
        return fn_custom(x, *[other(r) for r in t.others], **t.params)
    if isinstance(t, Streak):
        return tf.streak(apply_transform(t.of, x, others), t.negative)
    if isinstance(t, CountInWindow):
        inner = apply_transform(t.of, x, others)
        return tf.count_in_window(inner, t.threshold, t.above, _window(t.window))
    if isinstance(x, pd.DataFrame):
        raise ConfigError(f"transform {t.type!r} needs a single series, not a panel")

    def single(ref: SeriesRef) -> pd.Series:
        y = other(ref)
        if isinstance(y, pd.DataFrame):
            raise ConfigError(f"transform {t.type!r} needs a single series, not a panel")
        return y

    if isinstance(t, Level):
        return tf.level(x)
    if isinstance(t, Change):
        if t.type == "change":
            return tf.change(x, _window(t.window))
        return tf.pct_change(x, _window(t.window))
    if isinstance(t, Yoy):
        return tf.yoy(x)
    if isinstance(t, Distance):
        if t.type == "distance_from_rolling_min":
            return tf.distance_from_rolling_min(x, _window(t.window), t.ratio)
        return tf.distance_from_rolling_max(x, _window(t.window), t.ratio)
    if isinstance(t, Drawdown):
        return tf.drawdown(x, _window(t.window))
    if isinstance(t, ZScore):
        return tf.zscore_rolling(x, _window(t.window))
    if isinstance(t, AboveMa):
        return tf.above_ma(x, t.periods)
    if isinstance(t, MaCrossCount):
        return tf.ma_cross_count(x, t.periods, _window(t.window))
    if isinstance(t, TwoSeries):
        if t.type == "ratio":
            return tf.ratio(x, single(t.other))
        return tf.spread(x, single(t.other))
    if isinstance(t, ExcessOver):
        return tf.excess_over(x, single(t.other), _window(t.window))
    return tf.detrend(x, t.min_periods)
