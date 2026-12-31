"""Holdout guard and freeze check (phase 4 step 1; CLAUDE.md §2 rule 3).

`open_holdout` is the one gate every holdout computation goes through: it refuses unless HEAD is
the frozen tag's commit with no code or config change in the working tree, and unless this
component has not been opened under that tag before; then it appends the opening to
`reports/holdout_log.md` before anything is computed. `freeze_checks` and `cutoff_literals`
back `sd freeze-check`, run before the tag is set.
"""

import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, get_args

from second_derivative.errors import HoldoutError

FROZEN_TAG = "frozen-v1"
HOLDOUT_LOG = Path("reports/holdout_log.md")
FROZEN_REPORT = Path("reports/frozen_v1.md")
# What the holdout opens (docs/buildplan.md §13 phase 4 step 4); each is opened once per tag.
Component = Literal[
    "market_scores",
    "scorecards",
    "sectors",
    "analogs",
    "volatility",
    "portfolio",
    "outcomes",
    "heldout_markets",
    "recession_curve",
    "sector_ranking",
]
COMPONENTS: tuple[str, ...] = get_args(Component)
# Everything a computed result can depend on in the checkout; a report generated at a commit
# whose copy of these differs from HEAD's is stale.
CODE_PATHS = ("src", "config", "pyproject.toml", "uv.lock")
# Generated output: the guard tolerates changes here (each component writes reports, and the
# log itself), never anywhere else.
GENERATED_DIR = "reports/"
# Reports the freeze check does not compare with HEAD's code, with the reason. Every other
# report in reports/ must carry a clean code hash whose code equals HEAD's.
NOT_CHECKED: Mapping[str, str] = {
    "events_v0.md": "superseded by events_v1.md",
    "scorecards_v1.md": "superseded by scorecards_v2.md",
    "sector_scorecards_v2.md": (
        "owner, spec/decisions.md 2026-12-19 (b): not rerun; five pre-1970 replication p "
        "values known wrong, stated in the frozen report"
    ),
}
_LOG_HEADER = (
    "# Holdout openings\n\n"
    "Append-only record of every opening of the holdout (CLAUDE.md §2 rule 3), written by "
    "`backtest/holdout.py` before the component is computed. Do not edit by hand.\n\n"
    "| Opened | Tag | Commit | Component | What |\n"
    "|---|---|---|---|---|\n"
)
_HASH = re.compile(r"[Cc]ode:? `([0-9a-f]{40}(?:-dirty)?)`")
# Date literals near the training boundary: the cut-offs themselves (1999-12-31, 2000-01-01)
# and the later as-of dates label reads use (labels of 1999 need 2000-2003 prices).
_CUTOFF = re.compile(r"\b(?:1999|200[0-3])-\d{2}-\d{2}\b|date\((?:1999|200[0-3]),\s*\d+,\s*\d+\)")


@dataclass(frozen=True)
class Opening:
    """One row of the holdout log: when (ISO 8601 with offset), under which tag and commit, which
    component and a one-line description."""

    opened_at: str
    tag: str
    commit: str
    component: str
    what: str


@dataclass(frozen=True)
class Check:
    """One line of the freeze check: a name, whether it passed and why."""

    name: str
    ok: bool
    detail: str


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # Arguments are this module's constants, git's own output and report hashes matched by
    # `_HASH`, never free user input.
    try:
        return subprocess.run(  # noqa: S603
            ["git", "-C", str(repo), *args],  # noqa: S607
            capture_output=True, text=True, check=False,
        )  # fmt: skip
    except OSError as e:
        raise HoldoutError(f"git could not be run: {e}") from e


def _out(repo: Path, *args: str) -> str:
    done = _git(repo, *args)
    if done.returncode != 0:
        raise HoldoutError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def head_commit(repo: Path) -> str:
    """Return HEAD's full commit hash."""
    return _out(repo, "rev-parse", "HEAD")


def tag_commit(repo: Path, tag: str) -> str | None:
    """Return the commit `tag` points to, or None if there is no such tag."""
    done = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")
    return done.stdout.strip() if done.returncode == 0 else None


def changed_paths(repo: Path) -> list[str]:
    """Return every path with a change in the working tree or index, untracked files included."""
    done = _git(repo, "status", "--porcelain", "--untracked-files=all")
    if done.returncode != 0:
        raise HoldoutError(f"git status failed: {done.stderr.strip()}")
    # Not stripped: the first column (" M" for an unstaged change) is part of the format.
    lines = done.stdout.splitlines()
    # "XY path" or "XY old -> new": the path the tree now holds is the last one.
    return [line[3:].split(" -> ")[-1] for line in lines if line.strip()]


def openings(log_path: Path) -> list[Opening]:
    """Return the openings recorded in the holdout log, oldest first ([] if there is none)."""
    if not log_path.exists():
        return []
    rows = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) != 5 or cells[0] in ("Opened", "---"):
            continue
        rows.append(Opening(*cells))
    return rows


def open_holdout(
    component: str,
    what: str,
    opened_at: datetime,
    repo: Path,
    log_path: Path,
    tag: str = FROZEN_TAG,
) -> Opening:
    """Record one opening of the holdout and return it; raise `HoldoutError` instead if HEAD is
    not `tag`'s commit, the working tree has a change outside reports/, the component is
    unknown or was already opened under `tag`, or `what` does not fit one table cell.

    Call it before computing anything on holdout data: the opening counts from here, whether or
    not the computation then succeeds. `opened_at` must be timezone-aware.
    """
    if component not in COMPONENTS:
        raise HoldoutError(f"unknown holdout component {component!r}; one of {COMPONENTS}")
    if not what.strip() or any(c in what for c in "|\n\r"):
        raise HoldoutError("what: one non-empty line without '|'")
    if opened_at.tzinfo is None:
        raise HoldoutError("opened_at must be timezone-aware")
    frozen = tag_commit(repo, tag)
    if frozen is None:
        raise HoldoutError(f"no tag {tag}: the holdout opens only on the frozen commit")
    head = head_commit(repo)
    if head != frozen:
        raise HoldoutError(f"HEAD {head[:12]} is not {tag} ({frozen[:12]})")
    dirty = [p for p in changed_paths(repo) if not p.startswith(GENERATED_DIR)]
    if dirty:
        raise HoldoutError(f"the working tree has changes outside {GENERATED_DIR}: {dirty[:5]}")
    done = [o for o in openings(log_path) if o.tag == tag and o.component == component]
    if done:
        raise HoldoutError(
            f"{component} was already opened under {tag} on {done[0].opened_at}: a second look "
            "needs a new frozen version (CLAUDE.md §2 rule 3)"
        )
    opening = Opening(opened_at.isoformat(timespec="seconds"), tag, head, component, what.strip())
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", encoding="utf-8") as f:
        if new:
            f.write(_LOG_HEADER)
        f.write(f"| {' | '.join(vars(opening).values())} |\n")
    return opening


def report_hash(text: str) -> str | None:
    """Return the code hash a report was generated at (with "-dirty" if so), or None."""
    found = _HASH.search(text)
    return found.group(1) if found else None


def report_checks(repo: Path, reports_dir: Path) -> list[Check]:
    """Return one check per Markdown report: passed when it carries a clean code hash and the
    code and config at that commit (`CODE_PATHS`) equal HEAD's, or it is listed in
    `NOT_CHECKED` (passed, with the reason). The holdout log and the frozen report are skipped.
    """
    checks = []
    skip = {HOLDOUT_LOG.name, FROZEN_REPORT.name}
    for path in sorted(p for p in reports_dir.glob("*.md") if p.name not in skip):
        name = f"report {path.name}"
        if path.name in NOT_CHECKED:
            checks.append(Check(name, True, f"not checked: {NOT_CHECKED[path.name]}"))
            continue
        commit = report_hash(path.read_text(encoding="utf-8"))
        if commit is None:
            checks.append(Check(name, False, "no code hash"))
        elif commit.endswith("-dirty"):
            checks.append(Check(name, False, f"generated from a dirty tree ({commit[:12]})"))
        elif _git(repo, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
            checks.append(Check(name, False, f"commit {commit[:12]} is not in this repository"))
        else:
            diff = _out(repo, "diff", "--name-only", commit, "HEAD", "--", *CODE_PATHS)
            files = diff.splitlines()
            if files:
                more = f" and {len(files) - 3} more" if len(files) > 3 else ""
                shown = ", ".join(files[:3]) + more
                checks.append(Check(name, False, f"code changed since {commit[:12]}: {shown}"))
            else:
                checks.append(Check(name, True, f"generated at {commit[:12]}, code equals HEAD"))
    return checks


def cache_checks(caches: Mapping[str, Path | None]) -> list[Check]:
    """Return one check per derived cache: passed when a cache folder matching the working
    tree's code was found (the caller's `provenance.matching_cache` result is not None)."""
    checks = []
    for name, folder in caches.items():
        if folder is None:
            checks.append(Check(f"cache {name}", False, "no cache matches the code: rebuild it"))
        else:
            checks.append(Check(f"cache {name}", True, f"matches the code ({folder.name[:12]})"))
    return checks


def tree_check(repo: Path) -> Check:
    """Return a check that passes when the working tree has no change at all."""
    changed = changed_paths(repo)
    detail = "clean" if not changed else f"{len(changed)} changed paths, e.g. {changed[:3]}"
    return Check("working tree", not changed, detail)


def cutoff_literals(src_root: Path) -> list[tuple[str, int, str]]:
    """Return (path, line number, line) for every date literal from 1999 to 2003 in the Python
    sources under `src_root`: the training cut-offs and the later label as-of dates, which the
    holdout run must move together."""
    found = []
    for path in sorted(src_root.rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if _CUTOFF.search(line):
                found.append((str(path), number, line.strip()))
    return found


def all_passed(checks: Sequence[Check]) -> bool:
    """Return True when every check passed (and there is at least one)."""
    return bool(checks) and all(c.ok for c in checks)
