"""Provenance stamped on every generated report: git hash and library versions (§15.6)."""

import importlib.metadata
import platform
import subprocess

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
