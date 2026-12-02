"""Duplicate bodies, oversized functions, module cycles and th impact."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from trailhead.cli.app import main
from trailhead.services.indexing.coverage import import_coverage
from trailhead.services.indexing.impact import find_functions, impact_of
from trailhead.services.indexing.query import execute_sql_query
from trailhead.services.indexing.query_templates import get_query_template
from trailhead.services.indexing.sqlite_store import persist_graph
from trailhead.services.indexing.walker import index_directory


@pytest.fixture
def indexed(tmp_path):
    def make(files: dict[str, str]) -> Path:
        root = tmp_path / "proj"
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(text))
        db = tmp_path / "db.sqlite"
        persist_graph(index_directory(root), db)
        return db
    return make


def _rows(db: Path, template: str) -> list[dict]:
    return execute_sql_query(db, get_query_template(template).sql)[1]


BODY = """
    total = 0
    for item in items:
        if item:
            total += item
    return total
"""


def test_duplicate_bodies_ignore_comments_docstrings_and_whitespace(indexed):
    db = indexed({
        "pkg/__init__.py": "",
        "pkg/a.py": "def first(items):\n" + textwrap.indent(BODY, "    "),
        "pkg/b.py": 'def second(items):\n    """Add them."""\n    # sum\n'
                    + textwrap.indent(BODY.replace("total += item", "total  +=  item"), "    "),
        "pkg/c.py": "def different(items):\n" + textwrap.indent(BODY.replace("+=", "-="), "    "),
        "tests/test_a.py": "def copy(items):\n" + textwrap.indent(BODY, "    "),
    })
    rows = _rows(db, "duplicate_function_bodies")
    assert sorted(r["name"] for r in rows) == ["first", "second"]
    assert {r["copies"] for r in rows} == {2}


def test_oversized_functions(indexed):
    long_body = "".join(f"    x{i} = {i}\n" for i in range(70))
    branches = "".join(f"    if x == {i}:\n        return {i}\n" for i in range(16))
    db = indexed({
        "mod.py": f"def long():\n{long_body}\n\ndef branchy(x):\n{branches}    return -1\n\n"
                  "def small():\n    return 1\n",
    })
    rows = _rows(db, "oversized_functions")
    assert {r["name"] for r in rows} == {"long", "branchy"}


def test_module_call_cycles(indexed):
    db = indexed({
        "pkg/__init__.py": "",
        "pkg/a.py": "from pkg import b\n\ndef fa():\n    b.fb()\n",
        "pkg/b.py": "from pkg import c\n\ndef fb():\n    c.fc()\n",
        "pkg/c.py": "from pkg import a\n\ndef fc():\n    a.fa()\n",
        "pkg/d.py": "from pkg import a\n\ndef fd():\n    a.fa()\n",
    })
    rows = _rows(db, "module_call_cycles")
    assert sorted(Path(r["path"]).name for r in rows) == ["a.py", "b.py", "c.py"]
    assert {r["files"] for r in rows} == {3}


IMPACT_FILES = {
    "pkg/__init__.py": "",
    "pkg/core.py": """
        class Store:
            def save(self):
                pass

        def target(x):
            if x:
                return 1
            return 2
    """,
    "pkg/api.py": """
        from pkg.core import target

        def handler():
            return target(1)

        def register(table):
            table["t"] = target
    """,
    "tests/test_api.py": """
        from pkg.api import handler
        from pkg.core import target

        def test_handler():
            handler()

        def test_direct():
            target(0)

        def helper():
            handler()
    """,
}


def test_impact_walks_callers_and_finds_tests(indexed):
    db = indexed(IMPACT_FILES)
    [match] = find_functions(db, "target")
    [result] = impact_of(db, [match["id"]])
    assert {(c.name, c.depth) for c in result.direct_callers} == {
        ("handler", 1), ("register", 1), ("test_direct", 1)}
    assert sorted(t.name for t in result.tests) == ["test_direct", "test_handler"]
    assert list(result.test_files.values()) == [2]

    [shallow] = impact_of(db, [match["id"]], max_depth=1)
    assert sorted(t.name for t in shallow.tests) == ["test_direct"]


def test_impact_finds_methods_by_class_and_reports_coverage(indexed, tmp_path):
    db = indexed(IMPACT_FILES)
    assert [m["name"] for m in find_functions(db, "Store.save")] == ["save"]
    assert find_functions(db, "Other.save") == []
    assert len(find_functions(db, "target", "core")) == 1
    assert find_functions(db, "target", "nowhere") == []

    root = tmp_path / "proj"
    report = root / "coverage.json"
    report.write_text(json.dumps({"files": {"pkg/core.py": {
        "executed_lines": [6, 7, 8], "missing_lines": [9]}}}))
    import_coverage(db, report)
    [result] = impact_of(db, [find_functions(db, "target")[0]["id"]])
    assert (result.measured, result.coverage_pct) == (True, pytest.approx(66.7))


def test_path_filters_accept_either_slash(indexed):
    import sqlite3

    from trailhead.services.indexing.graph_query import search_vertices
    db = indexed(IMPACT_FILES)
    # Store Windows-style paths, as the indexer does on Windows.
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE vertices SET properties_json = json_set(properties_json, '$.path',"
                     " replace(json_extract(properties_json, '$.path'), '/', char(92)))"
                     " WHERE json_extract(properties_json, '$.path') IS NOT NULL")
    for where in ("pkg/core", r"pkg\core"):
        assert len(find_functions(db, "target", where)) == 1
        assert [v["properties"]["name"] for v in search_vertices(
            db, name="target", label="function", path_contains=where)] == ["target"]


def test_django_tests_py_counts_as_test_code(indexed):
    db = indexed({
        "pki/workflows.py": """
            def issue_signed_certificate(request):
                total = 0
                for item in request:
                    total += item
                return total
        """,
        "pki/tests.py": """
            from pki.workflows import issue_signed_certificate

            def test_issue():
                issue_signed_certificate([1])
        """,
        "pki/tests_workflows.py": """
            from pki.workflows import issue_signed_certificate

            def test_issue_twice():
                issue_signed_certificate([1, 2])
        """,
    })
    untested = {r["name"] for r in _rows(db, "largest_untested_symbols")}
    assert not untested & {"issue_signed_certificate", "test_issue", "test_issue_twice"}


def test_impact_cli(indexed, capsys):
    db = indexed(IMPACT_FILES)
    assert main(["impact", "target", "--sqlite-db", str(db), "--output", "json"]) == 0
    [data] = json.loads(capsys.readouterr().out)
    assert data["direct_callers"] == 3 and len(data["tests"]) == 2

    assert main(["impact", "target", "--sqlite-db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "callers: 3 direct" in out and "tests that reach it: 2 in 1 files" in out

    assert main(["impact", "missing", "--sqlite-db", str(db)]) == 1


def test_same_tokens_nested_differently_are_not_duplicates(indexed):
    inside = "def inside(x):\n    result = 0\n    if x:\n        result = 1\n        return result\n    pass\n"
    after = "def after(x):\n    result = 0\n    if x:\n        result = 1\n    return result\n    pass\n"
    db = indexed({"a.py": inside, "b.py": after})
    assert _rows(db, "duplicate_function_bodies") == []


def test_a_leading_f_string_is_not_a_docstring(indexed):
    body = "    total = 0\n    for i in range(3):\n        total += i\n    return total\n"
    db = indexed({
        "a.py": 'def first():\n    f"{save()}"\n' + body,
        "b.py": 'def second():\n    f"{delete()}"\n' + body,
        "c.py": 'def third():\n    """Same body, a real docstring."""\n' + body,
        "d.py": 'def fourth():\n' + body,
    })
    assert sorted(r["name"] for r in _rows(db, "duplicate_function_bodies")) == ["fourth", "third"]


@pytest.mark.parametrize("name,path,expected", [
    ("test_save", "/p/tests/test_store.py", True),
    ("helper", "/p/tests/test_store.py", False),
    ("test_save", "/p/pkg/store.py", False),
    ("TestTarget", "/p/core_test.go", True),
    ("BenchmarkTarget", "/p/core_test.go", True),
    ("helper", "/p/core_test.go", False),
    ("testSave", "/p/tests/StoreTest.php", True),
    ("savesTheRecord", "/p/src/test/StoreTest.java", True),
    ("anonymous", "/p/tests/store.test.js", True),
    ("test_issue", "/p/pki/tests.py", True),
    ("setUp", "/p/pki/tests.py", False),
    ("test_issue", "/p/pki/tests_workflows.py", True),
    ("test_issue", r"C:\p\pki\tests_workflows.py", True),
])
def test_is_test_function_by_language(name, path, expected):
    from trailhead.services.indexing.paths import is_test_function
    assert is_test_function(name, path) is expected


@pytest.mark.parametrize("path,expected", [
    ("/p/web/store.test.js", True), ("/p/web/store.spec.ts", True),
    ("/p/src/StoreTest.java", True), ("/p/src/StoreTests.cs", True),
    ("/p/core_test.go", True), ("/p/pkg/store.py", False), ("/p/src/Testing.java", False),
    ("/p/pki/tests.py", True), ("/p/pki/tests_workflows.py", True),
    ("/p/pki/latests.py", False),
    (r"C:\p\pki\tests.py", True), (r"C:\p\pki\test_store.py", True),
    (r"C:\p\pki\store.py", False),
])
def test_is_test_path_and_the_sql_filter_agree(path, expected, tmp_path):
    import sqlite3

    from trailhead.services.indexing.paths import is_test_path
    from trailhead.services.indexing.query_templates import _NOT_TEST_PATH
    assert is_test_path(path) is expected
    with sqlite3.connect(tmp_path / "x.db") as conn:
        kept = conn.execute(f"SELECT 1 FROM (SELECT ? AS path) WHERE 1 = 1 {_NOT_TEST_PATH}",
                            (path,)).fetchone()
    assert (kept is None) is expected


def test_a_concatenated_docstring_is_ignored_like_any_docstring(indexed):
    body = "    total = 0\n    for i in range(3):\n        total += i\n    return total\n"
    db = indexed({
        "a.py": 'def first():\n    "First " "description."\n' + body,
        "b.py": 'def second():\n    "Another " "text."\n' + body,
    })
    assert sorted(r["name"] for r in _rows(db, "duplicate_function_bodies")) == ["first", "second"]
