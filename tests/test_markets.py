"""The held-out market assignment: rule, seed and split (spec/10 §10c.3)."""

from pathlib import Path

import pytest
import yaml

from second_derivative.errors import ConfigError
from second_derivative.validation.markets import DEFAULT_PATH, load_markets, split_markets


def test_committed_assignment_is_valid_and_matches_its_seed() -> None:
    cfg = load_markets()
    assert len(cfg.markets) == 15
    assert len(cfg.heldout) == cfg.n_heldout == 8
    assert set(cfg.discovery) | set(cfg.heldout) == set(cfg.markets)
    assert not set(cfg.discovery) & set(cfg.heldout)
    # The US is its own sample (US 2000-2026 is the US holdout), never one of these markets.
    assert "US" not in cfg.markets


def test_split_is_seeded_and_ignores_input_order() -> None:
    codes = ["AU", "BE", "CA", "DE", "FR", "JP"]
    a = split_markets(codes, 7, 3)
    assert a == split_markets(list(reversed(codes)), 7, 3)
    assert a != split_markets(codes, 8, 3) or a != split_markets(codes, 9, 3)
    with pytest.raises(ConfigError):
        split_markets(codes, 7, 6)


def _edited(tmp_path: Path, edit: dict[str, object]) -> Path:
    raw = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))
    raw.update(edit)
    p = tmp_path / "markets.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def test_hand_edited_split_is_refused(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))
    swapped_d = sorted([*raw["discovery"][1:], raw["heldout"][0]])
    swapped_h = sorted([*raw["heldout"][1:], raw["discovery"][0]])
    with pytest.raises(ConfigError, match="split differs"):
        load_markets(_edited(tmp_path, {"discovery": swapped_d, "heldout": swapped_h}))
    with pytest.raises(ConfigError, match="split differs"):
        load_markets(_edited(tmp_path, {"seed": raw["seed"] + 1}))


def test_short_coverage_is_refused(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))
    raw["markets"]["BE"]["share"]["start"] = "1987-01-01"
    with pytest.raises(ConfigError, match="BE"):
        load_markets(_edited(tmp_path, {"markets": raw["markets"]}))


def test_unquoted_norway_is_refused(tmp_path: Path) -> None:
    text = DEFAULT_PATH.read_text(encoding="utf-8").replace('"NO"', "NO")
    p = tmp_path / "markets.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="string"):
        load_markets(p)


def test_report_lists_the_split_and_seed() -> None:
    from datetime import datetime

    from second_derivative.validation.markets import markets_report

    text = markets_report(load_markets(), datetime(2026, 11, 19, 12, 0))
    assert "seed 20261119" in text
    assert "| Norway | NO | held out |" in text
    assert "| Japan | JP | discovery |" in text


def test_no_heldout_market_series_is_ingested() -> None:
    # Held-out markets stay closed until the frozen test (§2 rule 3, §10c.3): none of their
    # series may be in the ingestion list, and no OECD series names a held-out country code.
    from second_derivative.ingest.config import load_datasets

    cfg = load_markets()
    ingested = {d.dataset for d in load_datasets() if d.source == "fred"}
    for code in cfg.heldout:
        m = cfg.markets[code]
        assert m.share.id not in ingested
        assert not {r.id for r in m.rates} & ingested
        assert not any(i.endswith(f"01{code}M661N") or f"01{code}M" in i for i in ingested)
    # The discovery markets' share prices are ingested (they set the international labels).
    assert {cfg.markets[c].share.id for c in cfg.discovery} <= ingested
