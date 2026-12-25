"""Open the DuckDB store and apply numbered migrations in order (CLAUDE.md §15.6)."""

import functools
import re
from pathlib import Path

import duckdb

from second_derivative.errors import ConfigError

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_MIGRATION_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


def _migrations() -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        match = _MIGRATION_NAME.match(path.name)
        if match is None:
            raise ConfigError(f"migration file name must look like 0001_name.sql: {path.name}")
        found.append((int(match.group(1)), path))
    versions = [version for version, _ in found]
    if versions != list(range(1, len(versions) + 1)):
        raise ConfigError(f"migrations must be numbered 1, 2, 3... without gaps: {versions}")
    return found


def migrate(con: duckdb.DuckDBPyConnection) -> list[int]:
    """Apply migrations not yet applied; return the versions applied by this call."""
    con.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TIMESTAMP NOT NULL)"
    )
    done = {row[0] for row in con.execute("SELECT version FROM schema_migrations").fetchall()}
    applied: list[int] = []
    for version, path in _migrations():
        if version in done:
            continue
        con.begin()
        try:
            con.execute(path.read_text(encoding="utf-8"))
            con.execute(
                "INSERT INTO schema_migrations VALUES (?, ?, now() AT TIME ZONE 'UTC')",
                [version, path.name],
            )
        except duckdb.Error:
            con.rollback()
            raise
        con.commit()
        applied.append(version)
    return applied


def connect(path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open (or create) the store at `path` (":memory:" for a throwaway store), migrated."""
    con = duckdb.connect(str(path))
    migrate(con)
    return con


@functools.lru_cache(maxsize=1)
def worker_reader(path: str) -> duckdb.DuckDBPyConnection:
    """Return this worker process's read-only connection, open until the process ends. `asof`
    keeps the rows a connection has read, so one connection per job would read the same series
    again for every job. For worker processes only: an open reader blocks every writer."""
    return duckdb.connect(path, read_only=True)
