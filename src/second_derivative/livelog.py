"""The append-only live log (CLAUDE.md §2 rule 7; spec/decisions.md 2026-11-08 and 2026-12-18).

Every live reading is written once and never changed, so the real-time record cannot be
revised. One JSON object per line in `data/live/live_log.jsonl`; each entry carries the
SHA-256 of the previous one and its own, so an edit or a removed line breaks the chain and
`verify` finds it. Kept apart from the DuckDB store: the store's code is a market score-cache
input, and the log must stay readable whatever holds the store.
"""

import hashlib
import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import TypeAlias, cast

from second_derivative.errors import DataError

GENESIS = "0" * 64
FILE_NAME = "live_log.jsonl"

# A JSON-serialisable value.
JsonValue: TypeAlias = dict[str, "JsonValue"] | list["JsonValue"] | str | int | float | bool | None


def log_path(data_dir: Path) -> Path:
    """Return the live log's path under the data folder."""
    return data_dir / "live" / FILE_NAME


def _digest(entry: dict[str, JsonValue]) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read(path: Path) -> list[dict[str, JsonValue]]:
    """Return every entry in order, after checking the chain (`verify`)."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    entries = [cast(dict[str, JsonValue], json.loads(line)) for line in lines if line]
    verify(entries)
    return entries


def verify(entries: list[dict[str, JsonValue]]) -> None:
    """Raise `DataError` unless every entry's hash is its own and links to the one before."""
    prev = GENESIS
    for i, entry in enumerate(entries):
        if (
            entry.get("seq") != i
            or entry.get("prev") != prev
            or entry.get("hash") != _digest(entry)
        ):
            raise DataError(f"live log: entry {i} does not match the chain")
        prev = str(entry["hash"])


def find(path: Path, kind: str, as_of: date) -> dict[str, JsonValue] | None:
    """Return the logged reading of `kind` for `as_of`, or None."""
    for entry in read(path):
        if entry["kind"] == kind and entry["as_of"] == as_of.isoformat():
            return entry
    return None


def append(
    path: Path,
    kind: str,
    as_of: date,
    payload: dict[str, JsonValue],
    logged_at: datetime,
    code: str,
) -> tuple[dict[str, JsonValue], bool]:
    """Append one reading and return (entry, True); if a reading of `kind` for `as_of` is
    already logged, return (that entry, False) and write nothing: a reading is never redone.
    `logged_at` must be timezone-aware. NaN or infinity in `payload` is refused."""
    if logged_at.tzinfo is None:
        raise DataError("logged_at must be timezone-aware")
    existing = find(path, kind, as_of)
    if existing is not None:
        return existing, False
    entries = read(path)
    new: dict[str, JsonValue] = {
        "seq": len(entries),
        "kind": kind,
        "as_of": as_of.isoformat(),
        "logged_at": logged_at.isoformat(),
        "code": code,
        "payload": payload,
        "prev": entries[-1]["hash"] if entries else GENESIS,
    }
    try:
        new["hash"] = _digest(new)
    except ValueError as exc:
        raise DataError(f"live log: payload is not finite JSON ({exc})") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(new, sort_keys=True, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
    return new, True
