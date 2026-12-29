"""The three scorecard runs share one false-discovery family (backtest/family.py)."""

from pathlib import Path

import pytest

from second_derivative.backtest import family
from second_derivative.errors import DataError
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
    # A repeated run replaces its own values.
    family.save(where, "sectors-1", [_card("s", 0.04)])
    assert family.others(where, "market").tolist() == [0.04]


def test_runs_of_other_code_never_mix(tmp_path: Path) -> None:
    for run in family.COMMANDS:
        family.save(family.folder(tmp_path, "old"), run, [_card("a", 0.5)])
    with pytest.raises(DataError, match="no report written"):
        family.others(family.folder(tmp_path, "new"), "market")
    with pytest.raises(DataError, match="commit the code first"):
        family.folder(tmp_path, None)
