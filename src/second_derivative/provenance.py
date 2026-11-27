"""Provenance stamped on every generated report: git hash and library versions (§15.6)."""

import importlib.metadata
import platform
import subprocess
from collections.abc import Sequence
from pathlib import Path

REPORT_LIBRARIES = ("duckdb", "pandas", "numpy", "requests", "yfinance", "python-calamine")


def git_hash() -> str:
    """Return the current commit hash, with "-dirty" if the working tree has changes."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],  # noqa: S607
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not a git checkout)"
    return f"{head}-dirty" if dirty else head


def library_versions(names: tuple[str, ...] = REPORT_LIBRARIES) -> dict[str, str]:
    """Return Python's and each named library's installed version."""
    versions = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def matching_cache(root: Path, paths: Sequence[str], depth: int = 500) -> Path | None:
    """Return `root/<commit>` for the newest commit of HEAD's history that has such a folder and
    whose `paths` are identical to the working tree's, or None.

    For derived caches keyed by commit (§15.6): a later commit that changed none of the code or
    config that produced the cache can reuse it; any change to `paths` invalidates it.
    """
    try:
        # Arguments are git's own output and the caller's constant paths, never user input.
        commits = subprocess.run(  # noqa: S603
            ["git", "rev-list", f"--max-count={depth}", "HEAD"],  # noqa: S607
            capture_output=True, text=True, check=True,
        ).stdout.split()  # fmt: skip
        for commit in commits:
            folder = root / commit
            if not folder.is_dir():
                continue
            same = subprocess.run(  # noqa: S603
                ["git", "diff", "--quiet", commit, "--", *paths],  # noqa: S607
                capture_output=True, check=False,
            )  # fmt: skip
            return folder if same.returncode == 0 else None
    except (OSError, subprocess.CalledProcessError):
        return None
    return None
