"""The testing, calls, coverage and refactoring templates on small projects."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from trailhead.cli.app import main
from trailhead.services.indexing.coverage import import_coverage
from trailhead.services.indexing.query import execute_sql_query
from trailhead.services.indexing.query_templates import get_query_template
from trailhead.services.indexing.sqlite_store import persist_graph
from trailhead.services.indexing.walker import index_directory


@pytest.fixture
def project(tmp_path):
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


# A test under testsuite/ (not tests/) reaches `used` through `helper`;
# nothing reaches `unused` or the module `orphan`.
REACH = {
    "pkg/core.py": """
        def helper():
            return used()


        def used():
            return 1


        def unused():
            return 2
        """,
    "pkg/orphan.py": """
        def lonely():
            return 3
        """,
    "pkg/testsuite/unit/test_core.py": """
        from pkg.core import helper


        def test_helper():
            assert helper() == 1
        """,
}


def test_untested_symbols_follow_the_call_graph_from_any_test_directory(project):
    db = project(REACH)
    rows = _rows(db, "symbols_not_represented_by_tests")
    assert sorted((r["symbol_kind"], r["name"]) for r in rows) == [
        ("function", "lonely"), ("function", "unused"), ("module", "orphan")]

    largest = _rows(db, "largest_untested_symbols")
    assert {r["name"] for r in largest} == {"lonely", "unused", "orphan"}

    ratio = {Path(r["path"]).name: r for r in _rows(db, "test_coverage_ratio_by_file")}
    assert set(ratio) == {"core.py", "orphan.py"}
    assert (ratio["core.py"]["total_symbols"], ratio["core.py"]["represented_symbols"]) == (4, 3)
    assert ratio["orphan.py"]["represented_pct"] == 0.0


def test_a_call_cycle_does_not_stop_the_reach(project):
    db = project({
        "pkg/loop.py": """
            def ping(n):
                return pong(n - 1) if n else 0


            def pong(n):
                return ping(n - 1) if n else 1
            """,
        "tests/test_loop.py": """
            from pkg.loop import ping


            def test_ping():
                assert ping(3) in (0, 1)
            """,
    })
    assert [r["name"] for r in _rows(db, "symbols_not_represented_by_tests")] == []


def test_html_elements_are_not_untested_symbols(project):
    pytest.importorskip("tree_sitter_html")
    db = project({"web/page.html": '<html><body><div id="main"></div></body></html>\n'})
    assert _rows(db, "symbols_not_represented_by_tests") == []


CALLS = {
    "pkg/core.py": """
        def target():
            return 1


        def a():
            return target()


        def b():
            return target()
        """,
    "tests/test_core.py": """
        from pkg.core import target


        def test_one():
            assert target() == 1


        def test_two():
            assert target() == 1


        def test_three():
            assert target() == 1


        def fixture_helper():
            return 0
        """,
}


def test_most_called_counts_production_callers_and_leaves_test_code_out(project):
    db = project(CALLS)
    rows = _rows(db, "most_called_functions")
    assert [(r["name"], r["caller_count"], r["test_caller_count"]) for r in rows] == [
        ("target", 2, 3)]


def test_call_graph_hubs_leave_test_code_out(project):
    db = project(CALLS)
    rows = {r["name"]: r for r in _rows(db, "call_graph_hubs")}
    assert set(rows) == {"target", "a", "b"}
    assert (rows["target"]["calls_in"], rows["target"]["calls_out"]) == (2, 0)


def test_unmeasured_files_only_lists_languages_the_report_measures(project, tmp_path):
    pytest.importorskip("tree_sitter_javascript")
    db = project({
        "pkg/measured.py": "def f():\n    return 1\n",
        "pkg/never_imported.py": "def g():\n    return 2\n",
        "web/app.js": "function h() { return 3; }\n",
    })
    report = tmp_path / "coverage.json"
    report.write_text(json.dumps({"files": {
        "pkg/measured.py": {"executed_lines": [1, 2], "missing_lines": []}}}))
    import_coverage(db, report, root=tmp_path / "proj")
    assert [Path(r["path"]).name for r in _rows(db, "unmeasured_files")] == ["never_imported.py"]


def test_oversized_functions_leave_migrations_out(project):
    long_body = "".join(f"    op.execute('step {i}')\n" for i in range(70))
    db = project({
        "app/migrations/versions/0001_init.py": f"def upgrade():\n{long_body}\n\ndef downgrade():\n{long_body}",
        "app/build.py": f"def build():\n{long_body}",
    })
    assert [r["name"] for r in _rows(db, "oversized_functions")] == ["build"]


def test_impact_labels_a_module_that_uses_the_function(project, capsys):
    db = project({
        "pkg/handlers.py": """
            def handle():
                return 1


            HANDLERS = {"x": handle}
            """,
    })
    assert main(["impact", "handle", "--sqlite-db", str(db)]) == 0
    assert "handlers (module)" in capsys.readouterr().out


def test_module_cycle_links_list_each_link_of_a_cycle_fewest_calls_first(project):
    db = project({
        "pkg/__init__.py": "",
        "pkg/a.py": """
            from pkg import b


            def one():
                return b.two() + b.three()
            """,
        "pkg/b.py": """
            from pkg import a


            def two():
                return 2


            def three():
                return a.one()
            """,
        "pkg/c.py": """
            from pkg import a


            def outside():
                return a.one()
            """,
    })
    rows = _rows(db, "module_cycle_links")
    links = [(Path(r["from_path"]).name, Path(r["to_path"]).name, r["links"],
              set(r["functions"].split(","))) for r in rows]
    # c.py calls into the cycle but is not part of it.
    assert links == [("b.py", "a.py", 1, {"one"}), ("a.py", "b.py", 2, {"two", "three"})]
    assert {r["files"] for r in rows} == {2}
