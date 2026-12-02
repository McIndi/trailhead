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


def test_depth_shortens_the_callers_but_not_the_search_for_tests(repo, capsys, monkeypatch):
    # test_handler is two steps from target: handler, then the test
    core = repo / "pkg" / "core.py"
    core.write_text(core.read_text().replace("return 2", "return 22"))
    db = _index(repo)

    result = review(db, repo, "main", max_depth=1)
    target = next(f for f in result.functions if f.impact.name == "target")
    assert [c.name for c in target.impact.callers] == ["handler"]
    assert [t.name for t in target.tests] == ["test_handler"]
    assert target.untested is False
    assert [Path(p).name for p in result.test_files] == ["test_api.py"]

    monkeypatch.chdir(repo)
    assert main(["review", "--depth", "1", "--output", "json"]) in (0, None)
    row = next(r for r in json.loads(capsys.readouterr().out)["functions"]
               if r["name"] == "target")
    assert (row["all_callers"], row["tests"], row["untested"]) == (1, 1, False)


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


def test_a_decorator_only_change_counts_for_its_function(repo):
    core = repo / "pkg" / "core.py"
    core.write_text(core.read_text().replace("def target(x):", "@cache(maxsize=1)\ndef target(x):"))
    _git(repo, "commit", "-qam", "decorate")
    _git(repo, "switch", "-q", "-c", "deco")
    db = _index(repo)
    core.write_text(core.read_text().replace("maxsize=1", "maxsize=2"))
    _index(repo)
    result = review(db, repo, "work")
    assert [f.impact.name for f in result.functions] == ["target"]
    assert [Path(p).name for p in result.test_files] == ["test_api.py"]


def test_paths_with_spaces_and_non_ascii_characters(repo):
    for name in ("space name.py", "naïve.py"):
        path = repo / "pkg" / name
        path.write_text("def thing():\n    return 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "odd names")
    for name in ("space name.py", "naïve.py"):
        path = repo / "pkg" / name
        path.write_text("def thing():\n    return 2\n")
    changed = changed_lines(repo, "HEAD")
    for name in ("space name.py", "naïve.py"):
        assert changed[str((repo / "pkg" / name).resolve())] == {2}


def test_a_deleted_module_selects_its_callers_tests(repo):
    db = _index(repo)                      # the index still has pkg/core.py
    (repo / "pkg" / "core.py").unlink()
    result = review(db, repo, "main")
    assert [Path(p).name for p in result.deleted_files] == ["core.py"]
    assert {f.impact.name for f in result.functions} == {"stable", "target", "lonely"}
    assert [Path(p).name for p in result.test_files] == ["test_api.py"]


def test_a_function_removed_from_a_surviving_file_selects_its_callers_tests(repo):
    db = _index(repo)                      # built before the removal
    core = repo / "pkg" / "core.py"
    text = core.read_text()
    start, end = text.index("def target"), text.index("def lonely")
    core.write_text(text[:start] + text[end:])
    result = review(db, repo, "main")
    removed = [f for f in result.functions if f.removed]
    assert [f.impact.name for f in removed] == ["target"]
    assert "stable" not in {f.impact.name for f in result.functions}
    assert [Path(p).name for p in result.test_files] == ["test_api.py"]


def test_deleted_test_files_are_not_selected(repo):
    db = _index(repo)
    (repo / "tests" / "test_api.py").unlink()
    result = review(db, repo, "main")
    assert result.test_files == []
    assert [Path(p).name for p in result.deleted_files] == ["test_api.py"]


def test_shortening_a_function_does_not_report_the_next_one_removed(tmp_path):
    pytest.importorskip("tree_sitter_javascript")
    root = tmp_path / "js"
    root.mkdir()
    app = root / "app.js"
    app.write_text("function first(x) {\n  let a = 1;\n  let b = 2;\n  let c = 3;\n  let d = 4;\n"
                   "  return a + b + c + d + x;\n}\n\nfunction second(y) {\n  return y;\n}\n")
    (root / ".gitignore").write_text(".trailhead/\n")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    app.write_text("function first(x) {\n  return x;\n}\n\nfunction second(y) {\n  return y;\n}\n")
    db = _index(root)                       # fresh: spans use the new line numbers
    result = review(db, root, "main")
    assert [(f.impact.name, f.removed) for f in result.functions] == [("first", False)]


def test_tests_only_lists_runnable_test_modules(repo):
    data = repo / "tests" / "data"
    data.mkdir()
    (data / "input.json").write_text("{}\n")
    (repo / "tests" / "conftest.py").write_text("X = 1\n")
    (repo / "tests" / "helpers.py").write_text("def helper():\n    return 1\n")
    db = _index(repo)
    result = review(db, repo, "main")
    assert result.test_files == []


def test_a_removed_method_is_found_although_another_class_has_one_of_that_name(repo):
    core = repo / "pkg" / "jobs.py"
    core.write_text("class A:\n    def run(self):\n        return 1\n\n\n"
                    "class B:\n    def run(self):\n        return 2\n")
    (repo / "tests" / "test_jobs.py").write_text(
        "from pkg.jobs import A\n\n\ndef test_a():\n    assert A().run() == 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "jobs")
    _git(repo, "switch", "-q", "-c", "drop-a")
    db = _index(repo)                      # built before A is removed
    core.write_text("class B:\n    def run(self):\n        return 2\n")
    result = review(db, repo, "work")
    assert [(f.impact.name, f.impact.line, f.removed) for f in result.functions if f.removed] == [("run", 2, True)]


def test_removing_a_functions_last_statement_counts_for_it(repo):
    core = repo / "pkg" / "core.py"
    core.write_text(core.read_text().replace("    return 2\n", "    setup = 1\n\n    return 2\n"))
    _git(repo, "commit", "-qam", "longer target")
    _git(repo, "switch", "-q", "-c", "trim")
    core.write_text(core.read_text().replace("\n    return 2\n", "\n"))
    db = _index(repo)                       # fresh
    result = review(db, repo, "work")
    assert [f.impact.name for f in result.functions] == ["target"]


def test_tests_only_paths_are_relative_to_the_current_directory(repo, capsys, monkeypatch):
    core = repo / "pkg" / "core.py"
    core.write_text(core.read_text().replace("return 2", "return 22"))
    _index(repo)
    monkeypatch.chdir(repo / "pkg")
    assert main(["review", "--tests-only"]) == 0
    assert capsys.readouterr().out.split() == [str(Path("..") / "tests" / "test_api.py")]


def test_added_lines_that_look_like_headers_and_mnemonic_prefixes(repo):
    core = repo / "pkg" / "core.py"
    core.write_text(core.read_text()
                    .replace("def stable():\n    return 1",
                             'def stable():\n    text = """\n++ payload\n-- gone\n"""\n    return 1')
                    .replace("return 3", "return 33"))
    _git(repo, "config", "diff.mnemonicPrefix", "true")
    db = _index(repo)
    names = {f.impact.name for f in review(db, repo, "main").functions}
    assert names == {"stable", "lonely"}


def test_inter_hunk_context_in_the_users_config(repo):
    _git(repo, "config", "diff.interHunkContext", "3")
    core = repo / "pkg" / "core.py"
    # Lines 2 and 5 change with two unchanged lines between: within 3, so
    # git merges them into one hunk with those lines as context.
    core.write_text(core.read_text().replace("return 1\n\n\ndef target(x):",
                                             "return 11\n\n\ndef target(x, y=0):"))
    # A file whose diff comes after the merged hunk, so a parser that
    # mis-counts the hunk swallows it.
    test = repo / "tests" / "test_api.py"
    test.write_text(test.read_text().replace("== 1", "== 1  # checked"))
    db = _index(repo)
    assert {f.impact.name for f in review(db, repo, "main").functions} == {
        "stable", "target", "test_handler"}
