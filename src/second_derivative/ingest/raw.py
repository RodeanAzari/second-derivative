"""Keep every raw download unchanged on disk, with its checksum, in `raw_downloads` (§15.6)."""

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from second_derivative.errors import DataError

_SAFE_NAME = re.compile(r"^[A-Za-z0-9^._-]+$")


@dataclass(frozen=True)
class Download:
    """One downloaded file. `url` must not carry an API key."""

    source: str
    name: str
    url: str
    content: bytes


def save_raw(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path,
    download: Download,
    downloaded_at: datetime,
    seal: Callable[[bytes], bytes] | None = None,
) -> Path:
    """Store the file under `data_dir/raw/<source>/` and record it; return its path.

    If the newest stored download with the same source and name has the same checksum, nothing is
    written and that file's path is returned, so re-running an ingestion changes nothing.
    With `seal` (the owner's private store), the file on disk is `seal(content)`, named by a
    hash of its name and checksum instead of its name (a ticker would reveal a holding); the
    recorded checksum is of the content.
    """
    if not _SAFE_NAME.match(download.source) or not _SAFE_NAME.match(download.name):
        raise DataError(f"unsafe raw file name: {download.source}/{download.name}")
    if downloaded_at.tzinfo is None:
        raise DataError("downloaded_at must be timezone-aware")
    if "api_key" in download.url:
        raise DataError("a raw download URL must not carry an API key")
    sha256 = hashlib.sha256(download.content).hexdigest()
    previous = con.execute(
        """
        SELECT path, sha256 FROM raw_downloads WHERE source = ? AND name = ?
        ORDER BY downloaded_at DESC LIMIT 1
        """,
        [download.source, download.name],
    ).fetchone()
    if previous is not None and previous[1] == sha256:
        return data_dir / str(previous[0])
    stamp = downloaded_at.astimezone(UTC)
    # sealed: named by a hash of name and content, which says nothing without the content
    sealed = hashlib.sha256(f"{download.name}\n{sha256}".encode()).hexdigest()[:16]
    name = download.name if seal is None else f"{sealed}.enc"
    relative = Path("raw") / download.source / f"{stamp:%Y%m%dT%H%M%SZ}_{name}"
    target = data_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise DataError(f"raw file already exists: {target}")
    target.write_bytes(download.content if seal is None else seal(download.content))
    con.execute(
        "INSERT INTO raw_downloads VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            relative.as_posix(),
            download.source,
            download.name,
            download.url,
            sha256,
            len(download.content),
            stamp.replace(tzinfo=None),
        ],
    )
    return target
