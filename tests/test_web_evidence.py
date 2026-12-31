"""The evidence pages (spec/12 screens 3, 11 and 15; spec/decisions.md 2026-12-26). The scorecard
run is made up, for real indicators; what the pages must say is worked out from it by hand."""

import ast
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from shutil import copytree

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from second_derivative.errors import DataError
from second_derivative.indicators.registry import load_indicators
from second_derivative.ingest.config import load_datasets
from second_derivative.web import build, evidence, pages
from second_derivative.web.app import create_app
from test_web import WEEKS, write_app

REAL = Path("reports/scorecards_v2.csv")
NO_SKILL, NOISE = "no evidence of skill", "indistinguishable from noise"
# indicator, score, status, events, accuracy, raw, grade, gates, hurdle, control
ROWS = [
    ("mood_safe_haven", "bottoming", "tested", 10, 77.0, 77.0, "A", "", True, ""),
    ("curve_10y3m", "correction_risk", "tested", 35, 20.0, 23.65, "U", NO_SKILL, False, ""),
    ("curve_10y3m", "recession_risk", "tested", 4, 20.0, 78.48, "U", NO_SKILL, False, ""),
    ("nfci", "recession_risk", "tested", 4, 20.0, 31.43, "U", NO_SKILL, False, ""),
    ("sahm", "recession_risk", "tested", 5, 79.0, 79.0, "C", "", True, ""),
    ("cfnai_ma3", "recession_risk", "tested", 4, 49.0, 78.27, "C", "rests on one episode", True,
     ""),
    ("absorption", "correction_risk", "tested", 35, 9.0, 9.0, "U", f"{NO_SKILL}; {NOISE}", False,
     ""),
    ("vix_term", "bottoming", "no usable data before 2000 (vix_term: no values)", 0, None, None,
     "U", "", False, ""),
    ("placebo_random_walk_01", "bottoming", "tested", 10, 1.0, 1.0, "U", NO_SKILL, False,
     "negative"),
    ("placebo_random_walk_02", "bottoming", "tested", 10, 1.0, 1.0, "U", "", True, "negative"),
    ("placebo_random_walk_03", "rebound", "too few events", 0, None, None, "U", "", False,
     "negative"),
    ("control_noisy_outcome", "bottoming", "tested", 10, 90.0, 90.0, "A", "", True, "positive"),
]  # fmt: skip


def run_files(where: Path, commit: str) -> tuple[Path, Path]:
    """Write a scorecard run of `ROWS`, made at `commit`, with the real file's columns."""
    keys = ["indicator", "score", "status", "n_events", "accuracy", "raw", "grade", "gates",
            "hurdle", "control"]  # fmt: skip
    frame = pd.DataFrame(ROWS, columns=keys)
    tested = frame.status == "tested"
    frame["auc_train"] = frame.accuracy.where(~tested, 0.88)
    frame["p_hurdle"] = frame.accuracy.where(~tested, 0.0042)
    frame["decade_aucs"] = ["1970s=0.8803; 1990s=0.7950" if t else None for t in tested]
    frame["hit_rate"] = frame.accuracy.where(~tested, 0.36)
    seen = frame.indicator == "sahm"
    frame["detect_delay_weeks"] = frame.accuracy.where(seen).where(~seen, 18.0)
    frame["false_detection"] = frame.accuracy.where(seen).where(~seen, 0.142)
    frame = frame.reindex(columns=pd.read_csv(REAL, nrows=0).columns)
    csv, report = where / "cards.csv", where / "cards.md"
    frame.to_csv(csv, index=False)
    report.write_text(f"# Cards\n\n- Generated: 2026-12-20 06:05 EST; code `{commit}`; seed 1\n")
    return csv, report


def recorded(where: Path, commit: str) -> evidence.Record:
    return evidence.record(*run_files(where, commit), load_indicators(), load_datasets())


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("evidence")
    write_app(out, WEEKS)
    build.write_json(recorded(out, "a" * 40), out / build.EVIDENCE)
    return out


@pytest.fixture
def client(folder: Path) -> Iterator[TestClient]:
    with TestClient(create_app(folder, folder), base_url="http://127.0.0.1") as c:
        yield c


def words(html: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    return text.replace("&#39;", "'").replace("&amp;", "&")


def listed(html: str) -> list[str]:
    return re.findall(r'<th scope="row"><a href="/evidence/([a-z0-9_]+)"', html)


@pytest.mark.parametrize("path", ["/evidence", "/evidence?show=kept&find=zzz",
                                  "/evidence/curve_10y3m?range=5y", "/evidence/mood_safe_haven",
                                  "/evidence/vix_term", "/evidence/aaii_bears"])  # fmt: skip
def test_the_pages_carry_the_notice_and_nothing_inline(client: TestClient, path: str) -> None:
    r = client.get(path)
    assert r.status_code == 200
    assert "Not investment advice" in r.text
    assert not re.search(r"\sstyle=|<style|<script|https?://(?!www\.w3\.org)", r.text)
    assert not {"nan", "none"} & set(re.sub(r"<[^>]+>", " ", r.text).lower().split())


def test_every_registered_indicator_is_listed_with_its_result(client: TestClient) -> None:
    # spec/10 §10b.10(f): every candidate, failures and untested ones included; controls apart.
    want = {i for i, s in load_indicators().items() if s.tier != "N"}
    html = client.get("/evidence").text
    assert sorted(listed(html)) == sorted(want)
    text = words(html)
    for chip in (f"All {len(want)}", "Kept 3", "Rejected 3", f"Not tested {len(want) - 6}"):
        assert chip in text
    assert "super_bowl" not in html
    assert "placebo" not in html
    # One of the two random walks passed: the page must say so, not hide it.
    assert "1 of 2 series built to fail did fail, and 1 of 1 built to pass did pass" in text
    assert "1 more checks could not run" in text


def test_kept_come_first_then_the_strongest_mark_before_it_was_held(client: TestClient) -> None:
    order = listed(client.get("/evidence").text)
    assert order[:4] == ["sahm", "mood_safe_haven", "cfnai_ma3", "curve_10y3m"]


def test_filter_and_search_narrow_the_list_and_not_the_counts(client: TestClient) -> None:
    html = client.get("/evidence", params={"show": "rejected", "find": " TREASURY "}).text
    assert listed(html) == ["curve_10y3m"]
    assert "Rejected 3" in words(html)
    assert "/evidence?show=kept&amp;find=TREASURY" in html  # a filter keeps the search
    assert 'name="show" value="rejected"' in html  # and a search keeps the filter
    assert "Nothing matches" in client.get("/evidence?find=zzz").text


def test_what_was_searched_for_is_escaped(client: TestClient) -> None:
    html = client.get("/evidence", params={"find": '"><script>alert(1)</script>&show=x'}).text
    assert "<script" not in html
    assert "&show=x" not in html


def test_a_mark_held_down_by_a_failed_test_is_shown_with_it(client: TestClient) -> None:
    # §10c.7 gate 2: a failed hurdle caps the score at 20. The page shows both numbers.
    assert client.get("/evidence?show=rejected").text.count("held from") == 3  # two rows, one note
    html = client.get("/evidence/curve_10y3m").text
    assert "Not proven, 20 of 100" in html
    assert "Its mark was 78 before" in html
    rows = re.findall(r"<tr><th scope=\"row\">.*?</tr>", html)
    assert [words(r).split()[0] for r in rows] == ["Recession", "Correction"]  # registered first
    assert "held from 24" in words(rows[1])
    assert "0.004" in rows[0]
    assert "1970s 0.88" in rows[0]
    assert "held" not in words(client.get("/evidence/absorption").text)


def test_every_reason_a_test_failed_is_given(client: TestClient) -> None:
    html = client.get("/evidence/absorption").text
    assert "Did not clear the bar against luck; Accuracy Score below the noise line" in html
    page = words(client.get("/evidence/vix_term").text)
    assert "it could not be tested. No usable data before 2000." in page
    assert "no values" not in page
    assert "It was not in the last test run." in client.get("/evidence/aaii_bears").text


def test_an_indicator_shows_the_percentile_its_score_page_shows(folder: Path) -> None:
    d = pages.load(folder)
    found = {x["id"]: x for x in recorded(folder, "a" * 40)["indicators"]}
    seen = set()
    for s in build.OWN_SCORES:
        for row in pages.indicators(d, s, d.weeks[-1]):
            x = found[str(row["id"])]
            if x["score"] == s:
                pct = evidence.percentiles(d, x)
                assert pct is not None
                assert pages.num(float(pct.iloc[-1]), 0) == row["pct"], x["id"]
                seen.add(bool(row["turned"]))
    assert seen == {True, False}


def test_an_indicator_no_score_uses_has_no_percentile(client: TestClient) -> None:
    html = client.get("/evidence/aaii_bears").text
    assert "Used in no score" in html
    assert "<figure" not in html


def test_the_score_pages_link_to_each_indicator(client: TestClient) -> None:
    links = re.findall(r'href="(/evidence/[a-z0-9_]+)"', client.get("/scores/recession_risk").text)
    assert "/evidence/curve_10y3m" in links
    assert all(client.get(x).status_code == 200 for x in links)


@pytest.mark.parametrize(("path", "span"), [("curve_10y3m", "Max"), ("mood_safe_haven", "2Y"),
                                            ("curve_10y3m?range=1y", "1Y")])  # fmt: skip
def test_the_range_first_shown_and_the_range_asked_for(
    client: TestClient, path: str, span: str
) -> None:
    html = client.get(f"/evidence/{path}").text
    assert re.findall(r'range=\w+" aria-current="true">(\w+)<', html) == [span]


def test_unknown_requests_are_refused(client: TestClient) -> None:
    assert client.get("/evidence/super_bowl").status_code == 404
    assert client.get("/evidence/nope").status_code == 404
    assert client.get("/evidence?show=best").status_code == 422
    assert client.get("/evidence", params={"find": "x" * 81}).status_code == 422


def test_before_the_first_update_the_pages_say_what_to_run(folder: Path, tmp_path: Path) -> None:
    copytree(folder, tmp_path, dirs_exist_ok=True)
    (tmp_path / build.EVIDENCE).unlink()
    with TestClient(create_app(tmp_path, tmp_path), base_url="http://127.0.0.1") as c:
        for path in ("/evidence", "/evidence/curve_10y3m"):
            assert "sd ui-data" in c.get(path).text


def test_the_lag_shown_is_the_one_applied() -> None:
    # The indicator's own file says 25 days for margin debt; the store applies 55.
    specs, datasets = load_indicators(), load_datasets()
    assert dict(evidence.applied_lags(specs["margin_excess"], datasets))["finra:margin_debt"] == 55
    curve = evidence.applied_lags(specs["curve_10y3m"], datasets)
    assert curve == [("fred:GS10", 35), ("fred:TB3MS", 35)]
    assert evidence.applied_lags(specs["aaii_bears"], datasets) == [("aaii:bearish", None)]


def repo(where: Path) -> str:
    """Make a git repository with one file per kind and return its commit."""
    for f in ("src/second_derivative/validation/score.py", "src/second_derivative/web/app.py",
              "config/hurdles.yaml", "config/regime.yaml"):  # fmt: skip
        (where / f).parent.mkdir(parents=True, exist_ok=True)
        (where / f).write_text("one\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "x"]):
        subprocess.run([*git, *args], cwd=where, check=True)  # noqa: S603
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=where, check=True,  # noqa: S607
                         capture_output=True, text=True)  # fmt: skip
    return out.stdout.strip()


@pytest.mark.parametrize(("changed", "stale"), [
    (None, False), ("src/second_derivative/web/app.py", False), ("config/regime.yaml", False),
    ("src/second_derivative/validation/score.py", True), ("config/hurdles.yaml", True),
])  # fmt: skip
def test_grades_are_out_of_date_only_when_the_test_itself_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str | None, stale: bool
) -> None:
    specs, datasets, commit = load_indicators(), load_datasets(), repo(tmp_path)
    files = tuple(p.resolve() for p in run_files(tmp_path, commit))
    monkeypatch.chdir(tmp_path)
    if changed:
        (tmp_path / changed).write_text("two\n")
    assert evidence.record(files[0], files[1], specs, datasets)["stale"] is stale


def test_a_change_shown_to_leave_the_cards_alone_is_the_only_one_let_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs, datasets, run = load_indicators(), load_datasets(), repo(tmp_path)
    files = tuple(p.resolve() for p in run_files(tmp_path, run))
    (tmp_path / "src/second_derivative/validation/score.py").write_text("two\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "commit", "-qam", "y"], cwd=tmp_path, check=True)  # noqa: S603
    later = subprocess.run([*git, "rev-parse", "HEAD"], cwd=tmp_path, check=True,  # noqa: S603
                           capture_output=True, text=True).stdout.strip()  # fmt: skip
    monkeypatch.chdir(tmp_path)

    def stale() -> bool:
        return evidence.record(files[0], files[1], specs, datasets)["stale"]

    assert stale()
    monkeypatch.setattr(evidence, "SAME_CARDS", {run: later})
    assert not stale()
    (tmp_path / "config/hurdles.yaml").write_text("two\n")
    assert stale()


def test_grades_of_an_unknown_commit_are_out_of_date(folder: Path, client: TestClient) -> None:
    assert recorded(folder, "a" * 40)["stale"]
    assert "These grades are from 2026-12-20" in client.get("/evidence").text


def test_a_report_without_its_commit_is_refused(tmp_path: Path) -> None:
    csv, report = run_files(tmp_path, "unknown")
    with pytest.raises(DataError, match="code hash"):
        evidence.record(csv, report, load_indicators(), load_datasets())


def test_an_indicator_that_sees_a_recession_begun_is_never_said_to_warn_of_one(
    client: TestClient,
) -> None:
    sahm = words(client.get("/evidence/sahm").text)
    assert "Grade C, 79 of 100, for Recession under way. It passed its test. It says when" in sahm
    row = sahm.split("Its tests on the years before 2000")[1].split("Ranking is how often")[0]
    assert "Recession under way" in row
    assert "36%" not in row  # flagged weeks of a recession are not weeks it warned ahead
    assert "18 weeks into a recession at the median, and 14% of the times it was on" in sahm
    curve = words(client.get("/evidence/curve_10y3m").text)
    assert "under way" not in curve
    assert "36%" in curve
    listing = words(client.get("/evidence?find=sahm").text)
    assert "Recession under way" in listing.split("Accuracy runs from")[0]


def test_a_pass_that_was_held_down_says_why(client: TestClient) -> None:
    one = words(client.get("/evidence/cfnai_ma3").text)
    assert "Grade C, 49 of 100, held from 78, for Recession under way." in one
    assert "It passed its test, but rested on one past episode." in one
    assert "Passed, but rested on one past episode" in one
    assert "Kept, but rested on one past episode" in words(client.get("/evidence").text)


def test_everything_the_scorecards_run_on_is_watched() -> None:
    # A module missing from the list would leave old grades marked as current.
    src, seen = Path("src"), set()
    todo = [src / "second_derivative/backtest" / f"{m}.py" for m in ("scorecards", "simulated_run")]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("second_"):
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
                files = [src / f"{str(n).replace('.', '/')}.py" for n in names]
                todo += [f for f in files if f.exists()]
    missed = {str(p) for p in seen
              if not any(p.is_relative_to(w) for w in evidence.SCORECARD_INPUTS)}  # fmt: skip
    # Read by sector indicators only, or without effect on a number.
    base = "src/second_derivative"
    assert missed <= {f"{base}/errors.py", f"{base}/provenance.py", f"{base}/ingest/config.py",
                      f"{base}/sectors/history.py", f"{base}/sectors/inputs.py",
                      f"{base}/sectors/registry.py"}  # fmt: skip
    assert all(Path(w).exists() for w in evidence.SCORECARD_INPUTS)


def test_only_the_curve_is_said_to_be_used_in_recession_risk(client: TestClient) -> None:
    assert "Used in Recession Risk, " in words(client.get("/evidence/curve_10y3m").text)
    sahm = words(client.get("/evidence/sahm").text)
    assert "Used in no score, only to find similar past weeks." in sahm
