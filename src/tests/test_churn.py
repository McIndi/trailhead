"""th churn import and the hotspot templates."""
from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import pytest

from trailhead.cli.app import main
from trailhead.services.indexing.churn import import_churn, read_churn
from trailhead.services.indexing.git import GitError
from trailhead.services.indexing.query import execute_sql_query
from trailhead.services.indexing.query_templates import get_query_template
from trailhead.services.indexing.sqlite_store import persist_graph
from trailhead.services.indexing.walker import index_directory

BUSY = """\
def busy(x):
    if x == 1:
        return 1
    if x == 2:
        return 2
    return {n}
"""
QUIET = """\
def quiet(x):
    if x:
        return 1
    return 0
"""


def _commit(root: Path, message: str, author: str = "a@example.com") -> None:
    for args in (["add", "-A"], ["commit", "-q", "-m", message]):
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", f"user.email={author}", *args],
                       check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    (root / ".gitignore").write_text(".trailhead/\n")
    _commit(root, "ignore")
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "quiet.py").write_text(QUIET)
    (root / "pkg" / "busy.py").write_text(BUSY.format(n=0))
    _commit(root, "start")
    for n in range(1, 4):
        (root / "pkg" / "busy.py").write_text(BUSY.format(n=n))
        _commit(root, f"busy {n}", author=f"dev{n % 2}@example.com")
    # A sweep that touches every file, like a license header change.
    for name in ("__init__.py", "quiet.py", "busy.py"):
        path = root / "pkg" / name
        path.write_text("# header\n" + path.read_text())
    (root / ".gitignore").write_text("# header\n.trailhead/\n")
    _commit(root, "sweep")
    db = root / ".trailhead" / "db.sqlite"
    persist_graph(index_directory(root), db)
    return root, db


def test_read_churn_counts_commits_lines_and_authors(repo):
    root, _ = repo
    commits, skipped, files = read_churn(root, None, max_files=None)
    assert (commits, skipped) == (6, 0)
    busy = files[str((root / "pkg" / "busy.py").resolve())]
    assert (busy.commits, len(busy.authors)) == (5, 3)
    assert busy.added == 6 + 3 + 1 and busy.deleted == 3

    commits, skipped, files = read_churn(root, None, max_files=3)   # the 4-file sweep goes
    assert (commits, skipped) == (5, 1)
    assert files[str((root / "pkg" / "quiet.py").resolve())].commits == 1


def test_hotspot_templates(repo):
    root, db = repo
    result = import_churn(db, root, since=None, max_files=3)
    assert (result.commits, result.skipped_commits) == (5, 1)

    _, rows = execute_sql_query(db, get_query_template("file_hotspots").sql)
    assert [(Path(r["path"]).name, r["commits"]) for r in rows] == [("busy.py", 4), ("quiet.py", 1)]

    _, rows = execute_sql_query(db, get_query_template("function_hotspots").sql)
    assert [r["name"] for r in rows] == ["busy", "quiet"]
    assert rows[0]["score"] == 3 * 4


def test_churn_cli(repo, capsys, monkeypatch):
    root, db = repo
    monkeypatch.chdir(root)
    assert main(["churn", "import", "--since", "", "--max-files", "3"]) == 0
    out = capsys.readouterr().out
    assert "5 commits" in out and "Skipped 1 commit" in out


def test_not_a_repository(tmp_path):
    with pytest.raises(GitError):
        read_churn(tmp_path, None)
    assert main(["churn", "import", "--root", str(tmp_path)]) == 1


def test_names_git_quotes_are_decoded(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    names = ['quote"name.py', "back\\slash.py", "naïve.py", "space name.py"]
    for name in names:
        (root / name).write_text("x = 1\n")
    _commit(root, "odd names")
    _, _, files = read_churn(root, None)
    assert {Path(p).name for p in files} == set(names)
