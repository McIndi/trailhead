"""th review: changed functions in a git working tree."""
from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

from trailhead.cli.app import main
from trailhead.services.indexing.review import ReviewError, changed_lines, review
from trailhead.services.indexing.sqlite_store import persist_graph, persist_indexed_files
from trailhead.services.indexing.walker import index_directory

BASE = {
    "pkg/__init__.py": "",
    "pkg/core.py": """\
        def stable():
            return 1


        def target(x):
            if x:
                return 1
            return 2


        def lonely():
            return 3
    """,
    "pkg/api.py": """\
        from pkg.core import target


        def handler():
            return target(1)
    """,
    "tests/test_api.py": """\
        from pkg.api import handler


        def test_handler():
            assert handler() == 1
    """,
}


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    *args], check=True, capture_output=True)


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))


def _index(root: Path) -> Path:
    db = root / ".trailhead" / "db.sqlite"
    persist_graph(index_directory(root), db)
    persist_indexed_files(root, db)
    return db


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _write(root, BASE)
    (root / ".gitignore").write_text(".trailhead/\n")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    _git(root, "switch", "-q", "-c", "work")
    return root


def test_changed_lines_cover_commits_worktree_untracked_and_deletions(repo):
    core = repo / "pkg" / "core.py"
    text = core.read_text().replace("return 2", "return 22")      # line 8, committed
    core.write_text(text)
    _git(repo, "commit", "-qam", "change")
    text = core.read_text().replace("    return 3\n", "")          # deletes line 12, uncommitted
    core.write_text(text)
    (repo / "pkg" / "new.py").write_text("def fresh():\n    return 0\n")  # untracked

    changed = changed_lines(repo, "main")
    # The deletion is reported "after line 11": line 11 is inside lonely().
    assert changed[str(core.resolve())] == {8, 11}
    assert changed[str((repo / "pkg" / "new.py").resolve())] == {1, 2}
    assert str((repo / "pkg" / "api.py").resolve()) not in changed


def test_review_maps_changes_to_functions_with_callers_and_tests(repo):
    core = repo / "pkg" / "core.py"
    core.write_text(core.read_text().replace("return 2", "return 22").replace("return 3", "return 33"))
    db = _index(repo)

    result = review(db, repo, "main")
    by_name = {f.impact.name: f for f in result.functions}
    assert set(by_name) == {"target", "lonely"}
    assert by_name["target"].untested is False
    assert [t.name for t in by_name["target"].impact.tests] == ["test_handler"]
    assert by_name["lonely"].untested is True
    assert [Path(p).name for p in result.test_files] == ["test_api.py"]
    assert result.stale_files == []


def test_review_warns_about_stale_index_and_bad_refs(repo):
    db = _index(repo)
    core = repo / "pkg" / "core.py"
    core.write_text(core.read_text() + "\n\ndef later():\n    return 4\n")
    assert [Path(p).name for p in review(db, repo, "main").stale_files] == ["core.py"]
    with pytest.raises(ReviewError):
        review(db, repo, "no-such-branch")


def test_review_cli_outputs(repo, capsys, monkeypatch):
    core = repo / "pkg" / "core.py"
    core.write_text(core.read_text().replace("return 2", "return 22").replace("return 3", "return 33"))
    _index(repo)
    monkeypatch.chdir(repo)

    assert main(["review", "--tests-only"]) == 0
    assert capsys.readouterr().out.split() == ["tests/test_api.py"]

    assert main(["review", "--output", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert {(f["name"], f["flag"]) for f in data["functions"]} == {
        ("target", None), ("lonely", "no test found")}

    assert main(["review", "--output", "markdown"]) == 0
    out = capsys.readouterr().out
    assert "### Changed functions (2; 1 flagged)" in out and "`lonely`" in out

    assert main(["review"]) == 0
    assert "[no test found]" in capsys.readouterr().out

    assert main(["review", "--base", "nope"]) == 1
