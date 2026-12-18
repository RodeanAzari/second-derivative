"""The append-only, hash-chained live log (CLAUDE.md §2 rule 7)."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from second_derivative import livelog
from second_derivative.errors import DataError

AT = datetime(2026, 12, 18, 23, 40, tzinfo=UTC)


def _log(tmp_path: Path) -> Path:
    path = livelog.log_path(tmp_path)
    livelog.append(path, "volatility", date(2026, 12, 17), {"x": 1.5}, AT, "abc")
    livelog.append(path, "volatility", date(2026, 12, 18), {"x": 2.5}, AT, "abc")
    return path


def test_append_chains_and_reads_back(tmp_path: Path) -> None:
    path = _log(tmp_path)
    entries = livelog.read(path)
    assert [e["seq"] for e in entries] == [0, 1]
    assert entries[0]["prev"] == livelog.GENESIS
    assert entries[1]["prev"] == entries[0]["hash"]
    assert entries[1]["payload"] == {"x": 2.5}
    assert entries[1]["logged_at"] == AT.isoformat()


def test_a_reading_is_never_redone(tmp_path: Path) -> None:
    path = _log(tmp_path)
    before = path.read_bytes()
    entry, new = livelog.append(path, "volatility", date(2026, 12, 17), {"x": 9.0}, AT, "def")
    assert not new
    assert entry["payload"] == {"x": 1.5}
    assert path.read_bytes() == before
    # Another kind on the same date is a new reading.
    assert livelog.append(path, "scores", date(2026, 12, 17), {"y": 1}, AT, "abc")[1]


@pytest.mark.parametrize("tamper", ["edit", "drop_first", "swap"])
def test_tampering_breaks_the_chain(tmp_path: Path, tamper: str) -> None:
    path = _log(tmp_path)
    lines = path.read_text().splitlines()
    if tamper == "edit":
        entry = json.loads(lines[0])
        entry["payload"]["x"] = 1.6
        lines[0] = json.dumps(entry)
    elif tamper == "drop_first":
        lines = lines[1:]
    else:
        lines = lines[::-1]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(DataError, match="does not match the chain"):
        livelog.read(path)
    with pytest.raises(DataError):
        livelog.append(path, "volatility", date(2026, 12, 21), {}, AT, "abc")


def test_refuses_bad_input(tmp_path: Path) -> None:
    path = livelog.log_path(tmp_path)
    assert livelog.read(path) == []
    with pytest.raises(DataError, match="finite"):
        livelog.append(path, "volatility", date(2026, 12, 17), {"x": float("nan")}, AT, "abc")
    with pytest.raises(DataError, match="timezone"):
        livelog.append(path, "volatility", date(2026, 12, 17), {}, datetime(2026, 12, 18), "abc")
    assert not path.exists()  # nothing half-written


def test_find(tmp_path: Path) -> None:
    path = _log(tmp_path)
    found = livelog.find(path, "volatility", date(2026, 12, 18))
    assert found is not None
    assert found["seq"] == 1
    assert livelog.find(path, "volatility", date(2026, 12, 19)) is None
    assert livelog.find(path, "scores", date(2026, 12, 18)) is None


def _rehash(entry: dict) -> dict:  # type: ignore[type-arg]
    body = {k: v for k, v in entry.items() if k != "hash"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    import hashlib

    return entry | {"hash": hashlib.sha256(text.encode()).hexdigest()}


def test_rewritten_entry_with_its_own_hash_is_caught(tmp_path: Path) -> None:
    """Editing an entry and recomputing its hash breaks the next entry's link."""
    path = _log(tmp_path)
    lines = path.read_text().splitlines()
    first = json.loads(lines[0])
    first["payload"]["x"] = 1.6
    lines[0] = json.dumps(_rehash(first))
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(DataError, match="entry 1"):
        livelog.read(path)


def test_deleted_first_entry_relinked_is_caught(tmp_path: Path) -> None:
    """Dropping the first entry and pointing the next at the start leaves a gap in seq."""
    path = _log(tmp_path)
    second = json.loads(path.read_text().splitlines()[1])
    second["prev"] = livelog.GENESIS
    path.write_text(json.dumps(_rehash(second)) + "\n")
    with pytest.raises(DataError, match="entry 0"):
        livelog.read(path)
