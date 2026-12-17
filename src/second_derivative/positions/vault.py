"""Encrypted storage of position snapshots under `data/private/positions/` (§15b).

Each snapshot is JSON encrypted with Fernet (AES-128-CBC with an HMAC-SHA256 tag) under the
key in the `POSITIONS_KEY` environment variable. Files are written owner-read/write only.
Account ids are replaced by an HMAC of the id under a key derived from the same secret, so a
copied file names no account and the keys cannot be reversed by trying every account number.
Losing the key makes the snapshots unreadable; re-import from the broker.
"""

import hashlib
import hmac
import json
import os
from collections.abc import Callable
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from second_derivative.errors import ConfigError, DataError
from second_derivative.positions.model import MarginReading, Snapshot

SUBDIR = Path("private") / "positions"
SUFFIX = ".enc"
MARGIN_SUBDIR = "margin"


def new_key() -> str:
    """Return a fresh random key (urlsafe base64 text) for `POSITIONS_KEY`."""
    return Fernet.generate_key().decode("ascii")


def _fernet(key: str) -> Fernet:
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, UnicodeEncodeError):
        raise ConfigError(
            "POSITIONS_KEY is not a valid key (make one with `sd positions init-key`)"
        ) from None


def seal(secret: str) -> Callable[[bytes], bytes]:
    """Return a function that encrypts bytes under `secret` (raw files of the private store)."""
    return _fernet(secret).encrypt


def account_key(secret: str, account_id: str) -> str:
    """Return the stored stand-in for `account_id`: 12 hex digits of an HMAC-SHA256 under a
    key derived from `secret` (the same id always gives the same stand-in)."""
    mac_key = hashlib.sha256(b"second-derivative/account-key/" + secret.encode("ascii")).digest()
    return hmac.new(mac_key, account_id.encode("utf-8"), hashlib.sha256).hexdigest()[:12]


def folder(data_dir: Path) -> Path:
    """Return the snapshot folder under `data_dir`."""
    return data_dir / SUBDIR


def save(snapshot: Snapshot, data_dir: Path, secret: str) -> tuple[Path, bool]:
    """Encrypt and write `snapshot`; return its path and whether it was new. Named by report
    date and generation time, so re-importing the same report writes nothing; a different
    report with the same name is an error (stored snapshots never change)."""
    target = folder(data_dir)
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = f"{snapshot.report_date:%Y%m%d}-{snapshot.generated_at:%Y%m%dT%H%M%S}{SUFFIX}"
    path = target / name
    if path.exists():
        if load(path, secret) == snapshot:
            return path, False
        raise DataError(f"{name}: a different snapshot with this report time is already stored")
    write_record(path, snapshot.to_json(), secret)
    return path, True


def write_record(path: Path, payload: dict[str, object], secret: str) -> None:
    """Encrypt `payload` as JSON into `path` (owner-only), via a temporary file."""
    token = _fernet(secret).encrypt(json.dumps(payload, sort_keys=True).encode())
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(token)
    tmp.replace(path)


def read_record(path: Path, secret: str) -> dict[str, object]:
    try:
        plain = _fernet(secret).decrypt(path.read_bytes())
    except InvalidToken:
        raise ConfigError(
            f"{path.name}: cannot decrypt (wrong POSITIONS_KEY or altered file)"
        ) from None
    data = json.loads(plain)
    if not isinstance(data, dict):
        raise DataError(f"{path.name}: not a stored record")
    return data


def load(path: Path, secret: str) -> Snapshot:
    """Return the snapshot in `path`; `ConfigError` if `secret` is not the key it was written
    with (or the file was altered)."""
    return Snapshot.from_json(read_record(path, secret))


def snapshots(data_dir: Path) -> list[Path]:
    """Return the stored snapshot files, oldest report first."""
    target = folder(data_dir)
    return sorted(target.glob(f"*{SUFFIX}")) if target.exists() else []


def latest(data_dir: Path, secret: str) -> Snapshot:
    """Return the newest stored snapshot; `DataError` if there is none."""
    paths = snapshots(data_dir)
    if not paths:
        raise DataError("no positions stored (run `sd positions import <flex report>`)")
    return load(paths[-1], secret)


def save_margin(reading: MarginReading, data_dir: Path, secret: str) -> Path:
    """Encrypt and write a margin reading, named by its time; `DataError` if one with that
    time is already stored (stored readings never change)."""
    target = folder(data_dir) / MARGIN_SUBDIR
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = target / f"{reading.read_at:%Y%m%dT%H%M%S}{SUFFIX}"
    if path.exists():
        raise DataError(f"{path.name}: a margin reading with this time is already stored")
    write_record(path, reading.to_json(), secret)
    return path


def latest_margin(data_dir: Path, secret: str) -> MarginReading | None:
    """Return the newest stored margin reading, or None if there is none."""
    target = folder(data_dir) / MARGIN_SUBDIR
    paths = sorted(target.glob(f"*{SUFFIX}")) if target.exists() else []
    if not paths:
        return None
    return MarginReading.from_json(read_record(paths[-1], secret))


def margin_readings(data_dir: Path, secret: str) -> list[MarginReading]:
    """Return every stored margin reading, oldest first."""
    target = folder(data_dir) / MARGIN_SUBDIR
    paths = sorted(target.glob(f"*{SUFFIX}")) if target.exists() else []
    return [MarginReading.from_json(read_record(p, secret)) for p in paths]


def delete_all(data_dir: Path) -> int:
    """Delete every stored snapshot and the folder's other files; return how many files were
    removed (§15b: deletable on request)."""
    target = folder(data_dir)
    if not target.exists():
        return 0
    removed = 0
    for p in sorted(target.rglob("*"), reverse=True):
        if p.is_dir():
            p.rmdir()
        else:
            p.unlink()
            removed += 1
    target.rmdir()
    return removed
