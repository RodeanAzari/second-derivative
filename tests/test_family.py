"""The three scorecard runs share one false-discovery family (backtest/family.py)."""

import argparse
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from second_derivative import cli
from second_derivative.backtest import controls, family, scorecards_report
from second_derivative.backtest import scorecards as scs
from second_derivative.backtest import simulated_run as sr
from second_derivative.errors import DataError
from second_derivative.indicators import registry
from second_derivative.store import asof
from second_derivative.store.schema import connect
from second_derivative.validation.scorecard import Card


def _card(name: str, p: float, status: str = "tested", control: str = "") -> Card:
    return Card(name, "correction_risk", "A", True, "leading", False, control=control,
                status=status, p_hurdle=p)  # fmt: skip


def test_a_run_is_graded_with_the_other_two(tmp_path: Path) -> None:
    where = family.folder(tmp_path, "abc")
    third = 1 / 3
    family.save(where, "market", [
        _card("a", third), _card("b", 0.2), _card("u", float("nan"), "no data"),
        _card("c", 0.001, control="positive"),
    ])  # fmt: skip
    with pytest.raises(DataError, match="sector-scorecards` and `sd sector-scorecards --batch 2"):
        family.others(where, "market")
    family.save(where, "sectors-1", [_card("s", 0.03)])
    with pytest.raises(DataError, match="need `sd sector-scorecards --batch 2` at this code"):
        family.others(where, "market")
    family.save(where, "sectors-2", [])
    assert family.others(where, "market").tolist() == [0.03]
    assert family.others(where, "sectors-2").tolist() == [third, 0.2, 0.03]  # to the last digit
    # All three reports carry the same label until a run is repeated with other values.
    label = family.label(where)
    assert "one family of 3 tests" in label
    assert family.label(where) == label
    # A repeated run replaces its own values.
    family.save(where, "sectors-1", [_card("s", 0.04)])
    assert family.others(where, "market").tolist() == [0.04]
    assert family.label(where) != label


def test_runs_of_other_code_never_mix(tmp_path: Path) -> None:
    for run in family.COMMANDS:
        family.save(family.folder(tmp_path, "old"), run, [_card("a", 0.5)])
    with pytest.raises(DataError, match="no report written"):
        family.others(family.folder(tmp_path, "new"), "market")
    with pytest.raises(DataError, match="commit the code first"):
        family.folder(tmp_path, None)


def test_the_market_run_waits_for_the_sectors_and_is_graded_with_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sd scorecards` with stand-ins for the data and the cards."""
    connect(tmp_path / "second_derivative.duckdb").close()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "code_key", lambda: "abc")
    monkeypatch.setattr(cli, "SCORECARDS_CSV", tmp_path / "cards.csv")
    monkeypatch.setattr(cli, "SCORECARDS_REPORT", tmp_path / "cards.md")
    common = SimpleNamespace(grid=[date(1999, 12, 31)])
    monkeypatch.setattr(scs, "common_inputs", lambda _: common)
    monkeypatch.setattr(asof, "asof", lambda *_: pd.DataFrame({"value": [1.0]}))
    monkeypatch.setattr(controls, "drawdown_from_high", lambda *_: None)
    monkeypatch.setattr(registry, "load_indicators", dict)
    for module, name, value in (
        (scs, "prepare_all", {}), (scs, "control_jobs", ()), (sr, "build_study", None),
        (sr, "run_study", {}), (scs, "run_all", [_card("a", 0.004)]),
    ):  # fmt: skip
        monkeypatch.setattr(module, name, lambda *_, value=value, **__: value)
    labels: list[str] = []

    def build_report(*args: Any) -> str:
        labels.append(args[5])
        return "report"

    monkeypatch.setattr(scorecards_report, "build_report", build_report)
    args = argparse.Namespace(workers=1, seed=1)
    with pytest.raises(DataError, match="no report written"):
        cli._scorecards(args)
    assert not (tmp_path / "cards.md").exists()
    where = family.folder(tmp_path, "abc")
    family.save(where, "sectors-1", [_card(f"s{i}", 0.5) for i in range(60)])
    family.save(where, "sectors-2", [_card(f"t{i}", 0.5) for i in range(39)])
    assert cli._scorecards(args) == 0
    row = pd.read_csv(tmp_path / "cards.csv").iloc[0]
    assert len(labels) == 1
    assert labels[0].endswith(family.label(where))
    assert row.q == pytest.approx(0.004 * 100)
    assert not row.hurdle

    def unsimulated(_: pd.DataFrame) -> None:
        raise DataError("needs simulated markets")

    # A market run that may not be graded takes its p values back.
    monkeypatch.setattr(sr, "check_not_simulated", unsimulated)
    with pytest.raises(DataError, match=r"needs simulated markets.*do not count"):
        cli._scorecards(args)
    with pytest.raises(DataError, match="need `sd scorecards`"):
        family.others(where, "sectors-1")
