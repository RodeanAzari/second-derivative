"""Holdout guard and freeze check (phase 4 step 1; CLAUDE.md §2 rule 3).

Every test works on a throwaway git repository: the guard's whole job is to read git state.
"""

import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from second_derivative.backtest import holdout as ho
from second_derivative.errors import HoldoutError

WHEN = datetime(2027, 1, 4, 10, 0, tzinfo=ZoneInfo("America/New_York"))


def git(repo: Path, *args: str) -> str:
    # Test-local git on a temporary repository; arguments are the tests' own constants.
    done = subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",  # noqa: S607
         "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


def commit_all(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "reports").mkdir()
    (root / "docs").mkdir()
    (root / "src" / "engine.py").write_text("CUT = 1\n")
    (root / "docs" / "notes.md").write_text("notes\n")
    git(root, "init", "-q")
    commit_all(root, "first")
    return root


@pytest.fixture
def frozen(repo: Path) -> Path:
    """The repository with an annotated frozen-v1 tag on HEAD."""
    git(repo, "tag", "-a", ho.FROZEN_TAG, "-m", "freeze")
    return repo


def log_of(repo: Path) -> Path:
    return repo / ho.HOLDOUT_LOG


def test_opening_is_logged_with_the_tag_commit(frozen: Path) -> None:
    opening = ho.open_holdout("market_scores", "weekly scores 2000-2026", WHEN, frozen,
                              log_of(frozen))  # fmt: skip
    head = git(frozen, "rev-parse", "HEAD")
    assert opening.commit == head
    assert opening.opened_at == "2027-01-04T10:00:00-05:00"
    assert ho.openings(log_of(frozen)) == [opening]
    text = log_of(frozen).read_text()
    assert text.startswith("# Holdout openings")
    assert f"| 2027-01-04T10:00:00-05:00 | frozen-v1 | {head} | market_scores |" in text


def test_refuses_without_the_tag(repo: Path) -> None:
    with pytest.raises(HoldoutError, match="no tag frozen-v1"):
        ho.open_holdout("market_scores", "x", WHEN, repo, log_of(repo))
    assert not log_of(repo).exists()


def test_refuses_on_a_commit_after_the_tag(frozen: Path) -> None:
    (frozen / "src" / "engine.py").write_text("CUT = 2\n")
    commit_all(frozen, "retune after the freeze")
    with pytest.raises(HoldoutError, match="is not frozen-v1"):
        ho.open_holdout("market_scores", "x", WHEN, frozen, log_of(frozen))
    assert not log_of(frozen).exists()


def test_refuses_on_a_commit_before_the_tag(frozen: Path) -> None:
    git(frozen, "tag", "-d", ho.FROZEN_TAG)
    first = git(frozen, "rev-parse", "HEAD")
    (frozen / "src" / "engine.py").write_text("CUT = 2\n")
    commit_all(frozen, "the frozen commit")
    git(frozen, "tag", ho.FROZEN_TAG)  # a lightweight tag works too
    git(frozen, "checkout", "-q", first)
    with pytest.raises(HoldoutError, match="is not frozen-v1"):
        ho.open_holdout("market_scores", "x", WHEN, frozen, log_of(frozen))


@pytest.mark.parametrize(
    ("path", "content"),
    [("src/engine.py", "CUT = 2\n"), ("src/new.py", "X = 1\n"), ("docs/notes.md", "edited\n")],
)
def test_refuses_any_change_outside_reports(frozen: Path, path: str, content: str) -> None:
    (frozen / path).write_text(content)
    with pytest.raises(HoldoutError, match="changes outside reports/"):
        ho.open_holdout("market_scores", "x", WHEN, frozen, log_of(frozen))
    assert not log_of(frozen).exists()


def test_refuses_a_staged_change(frozen: Path) -> None:
    (frozen / "src" / "engine.py").write_text("CUT = 2\n")
    git(frozen, "add", "src/engine.py")
    with pytest.raises(HoldoutError, match="changes outside reports/"):
        ho.open_holdout("market_scores", "x", WHEN, frozen, log_of(frozen))


def test_tolerates_generated_reports(frozen: Path) -> None:
    (frozen / "reports" / "holdout_v1.md").write_text("# results\n")
    ho.open_holdout("market_scores", "x", WHEN, frozen, log_of(frozen))
    # The log and the first component's reports are changes too: the next component still opens.
    ho.open_holdout("sectors", "y", WHEN, frozen, log_of(frozen))
    assert [o.component for o in ho.openings(log_of(frozen))] == ["market_scores", "sectors"]


def test_tolerates_an_unstaged_change_to_a_tracked_report(frozen: Path) -> None:
    # " M reports/x.md": the status line starts with a space that must not be lost.
    (frozen / "reports" / "gate.md").write_text("v1\n")
    commit_all(frozen, "report")
    git(frozen, "tag", "-f", "-a", ho.FROZEN_TAG, "-m", "freeze")
    (frozen / "reports" / "gate.md").write_text("v2\n")
    assert ho.changed_paths(frozen) == ["reports/gate.md"]
    ho.open_holdout("market_scores", "x", WHEN, frozen, log_of(frozen))


def test_changed_paths_reads_renames_as_the_new_path(frozen: Path) -> None:
    git(frozen, "mv", "src/engine.py", "src/motor.py")
    assert ho.changed_paths(frozen) == ["src/motor.py"]


def test_refuses_a_second_opening_of_a_component(frozen: Path) -> None:
    first = ho.open_holdout("scorecards", "grades", WHEN, frozen, log_of(frozen))
    before = log_of(frozen).read_text()
    with pytest.raises(HoldoutError, match="already opened under frozen-v1"):
        ho.open_holdout("scorecards", "grades again", WHEN, frozen, log_of(frozen))
    assert log_of(frozen).read_text() == before
    assert ho.openings(log_of(frozen)) == [first]


def test_a_new_frozen_version_may_open_again(frozen: Path) -> None:
    ho.open_holdout("scorecards", "grades", WHEN, frozen, log_of(frozen))
    commit_all(frozen, "holdout reports")
    (frozen / "src" / "engine.py").write_text("CUT = 2\n")
    commit_all(frozen, "v2")
    git(frozen, "tag", "frozen-v2")
    with pytest.raises(HoldoutError, match="is not frozen-v1"):
        ho.open_holdout("scorecards", "grades", WHEN, frozen, log_of(frozen))
    second = ho.open_holdout("scorecards", "second look", WHEN, frozen, log_of(frozen),
                             tag="frozen-v2")  # fmt: skip
    rows = ho.openings(log_of(frozen))
    assert [(o.tag, o.component) for o in rows] == [("frozen-v1", "scorecards"),
                                                    ("frozen-v2", "scorecards")]  # fmt: skip
    assert rows[1] == second
    assert rows[0].commit != rows[1].commit


@pytest.mark.parametrize(
    ("component", "what", "when", "message"),
    [
        ("market", "x", WHEN, "unknown holdout component"),
        ("market_scores", "a | b", WHEN, "one non-empty line"),
        ("market_scores", "a\nb", WHEN, "one non-empty line"),
        ("market_scores", "  ", WHEN, "one non-empty line"),
        ("market_scores", "x", datetime(2027, 1, 4, 10), "timezone-aware"),
    ],
)
def test_refuses_bad_arguments(
    frozen: Path, component: str, what: str, when: datetime, message: str
) -> None:
    with pytest.raises(HoldoutError, match=message):
        ho.open_holdout(component, what, when, frozen, log_of(frozen))
    assert not log_of(frozen).exists()


def test_openings_of_a_missing_log_is_empty(tmp_path: Path) -> None:
    assert ho.openings(tmp_path / "none.md") == []


def test_every_component_opens_once(frozen: Path) -> None:
    for c in ho.COMPONENTS:
        ho.open_holdout(c, f"{c} 2000-2026", WHEN, frozen, log_of(frozen))
    assert [o.component for o in ho.openings(log_of(frozen))] == list(ho.COMPONENTS)


# Freeze check -----------------------------------------------------------------------------


def write_report(repo: Path, name: str, code: str) -> None:
    (repo / "reports" / name).write_text(f"# R\n\n- Generated: today; code `{code}`\n")


def by_name(checks: list[ho.Check]) -> dict[str, ho.Check]:
    return {c.name: c for c in checks}


def test_report_hash_reads_both_styles() -> None:
    h = "a" * 40
    assert ho.report_hash(f"- Generated: x; code `{h}`; seed 1") == h
    assert ho.report_hash(f"- Code: `{h}-dirty`") == f"{h}-dirty"
    assert ho.report_hash("- Code: `unknown (not a git checkout)`") is None
    assert ho.report_hash("no hash here") is None


def test_report_at_head_code_passes_and_stale_code_fails(repo: Path) -> None:
    old = git(repo, "rev-parse", "HEAD")
    write_report(repo, "a_gate.md", old)
    (repo / "docs" / "notes.md").write_text("docs only\n")
    docs_only = commit_all(repo, "docs")
    write_report(repo, "b_gate.md", docs_only)
    commit_all(repo, "reports")
    checks = by_name(ho.report_checks(repo, repo / "reports"))
    assert checks["report a_gate.md"].ok, "a docs-only change does not make a report stale"
    assert checks["report b_gate.md"].ok

    (repo / "src" / "engine.py").write_text("CUT = 2\n")
    commit_all(repo, "code change")
    checks = by_name(ho.report_checks(repo, repo / "reports"))
    for name in ("report a_gate.md", "report b_gate.md"):
        assert not checks[name].ok
        assert "src/engine.py" in checks[name].detail


def test_config_and_lock_changes_make_reports_stale(repo: Path) -> None:
    write_report(repo, "a.md", git(repo, "rev-parse", "HEAD"))
    commit_all(repo, "report")
    (repo / "config").mkdir()
    (repo / "config" / "lags.yaml").write_text("x: 1\n")
    (repo / "uv.lock").write_text("lock\n")
    commit_all(repo, "config")
    detail = by_name(ho.report_checks(repo, repo / "reports"))["report a.md"].detail
    assert "config/lags.yaml" in detail
    assert "uv.lock" in detail


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("HEAD-dirty", "dirty tree"),
        ("b" * 40, "not in this repository"),
        ("unknown (not a git checkout)", "no code hash"),
    ],
)
def test_bad_report_hashes_fail(repo: Path, code: str, message: str) -> None:
    if code == "HEAD-dirty":
        code = git(repo, "rev-parse", "HEAD") + "-dirty"
    write_report(repo, "a.md", code)
    check = by_name(ho.report_checks(repo, repo / "reports"))["report a.md"]
    assert not check.ok
    assert message in check.detail


def test_listed_reports_pass_with_their_reason_and_logs_are_skipped(repo: Path) -> None:
    write_report(repo, "sector_scorecards_v2.md", "c" * 40)
    (repo / "reports" / "holdout_log.md").write_text("# Holdout openings\n")
    (repo / "reports" / "frozen_v1.md").write_text("# Frozen\n")
    (repo / "reports" / "table.csv").write_text("a,b\n")
    checks = ho.report_checks(repo, repo / "reports")
    assert [c.name for c in checks] == ["report sector_scorecards_v2.md"]
    assert checks[0].ok
    assert "2026-12-19 (b)" in checks[0].detail


def test_every_listed_report_exists_in_the_repo() -> None:
    # A stale entry would excuse a report name that no longer exists, or a typo.
    reports = Path(__file__).resolve().parents[1] / "reports"
    assert all((reports / name).exists() for name in ho.NOT_CHECKED)


def test_cache_checks_fail_on_a_missing_cache(tmp_path: Path) -> None:
    checks = ho.cache_checks({"scores": tmp_path / ("d" * 40), "vol": None})
    assert [c.ok for c in checks] == [True, False]
    assert "rebuild" in checks[1].detail


def test_tree_check(repo: Path) -> None:
    assert ho.tree_check(repo).ok
    (repo / "reports" / "new.md").write_text("x\n")
    assert not ho.tree_check(repo).ok, "the freeze itself needs a fully clean tree"


def test_all_passed() -> None:
    assert not ho.all_passed([])
    assert ho.all_passed([ho.Check("a", True, "")])
    assert not ho.all_passed([ho.Check("a", True, ""), ho.Check("b", False, "")])


def test_cutoff_literals(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text(
        'END = date(1999, 12, 31)\n'
        'START = pd.Timestamp("2000-01-01")\n'
        'LABELS = date(2003, 1, 31)\n'
        'OLD = date(1998, 12, 31)\n'
        'LATER = "2004-01-01"\n'
        'WINDOW = ("1990-01-01", "1999-12-31")\n'
    )  # fmt: skip
    found = ho.cutoff_literals(tmp_path)
    assert [n for _, n, _ in found] == [1, 2, 3, 6]


def test_cutoff_literals_finds_the_repo_training_end() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    lines = [line for _, _, line in ho.cutoff_literals(src)]
    assert any("TRAINING_END = date(1999, 12, 31)" in line for line in lines)
