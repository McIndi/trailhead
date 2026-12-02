"""Importing measured coverage and the queries built on it."""
from __future__ import annotations

import json
import sqlite3
import textwrap
from pathlib import Path

import pytest

from trailhead.cli.app import main
from trailhead.services.indexing.coverage import CoverageMismatch
from trailhead.services.indexing.coverage import import_coverage
from trailhead.services.indexing.coverage import parse_report
from trailhead.services.indexing.query import execute_sql_query
from trailhead.services.indexing.query_templates import get_query_template
from trailhead.services.indexing.query_templates import list_query_templates
from trailhead.services.indexing.sqlite_store import persist_graph
from trailhead.services.indexing.sqlite_store import reindex_file
from trailhead.services.indexing.walker import index_directory

SOURCE = textwrap.dedent("""\
    def covered(x):
        if x:
            return 1
        return 2


    def never(x):
        if x:
            return 1
        for i in range(x):
            x += i
        return x
""")
# Lines 2-4 of covered() ran (3 did not); none of never()'s body ran.
EXECUTED = [1, 2, 4, 7]
MISSING = [3, 8, 9, 10, 11, 12]


@pytest.fixture
def indexed(tmp_path):
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "mod.py").write_text(SOURCE)
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_mod.py").write_text("def test_it():\n    assert True\n")
    db = tmp_path / "db.sqlite"
    persist_graph(index_directory(root), db)
    return root, db


def _coverage_json(root: Path) -> Path:
    report = root / "coverage.json"
    report.write_text(json.dumps({
        "meta": {"version": "7"},
        "files": {
            "pkg/mod.py": {"executed_lines": EXECUTED, "missing_lines": MISSING},
            "pkg/__init__.py": {"executed_lines": [], "missing_lines": []},
        },
    }))
    return report


def _function_rows(db: Path) -> dict[str, dict]:
    _, rows = execute_sql_query(db, "SELECT * FROM function_coverage WHERE label = 'function'")
    return {row["name"]: row for row in rows}


def test_function_coverage_counts_only_body_lines(indexed):
    root, db = indexed
    result = import_coverage(db, _coverage_json(root))
    assert (result.format, result.files_in_report, result.matched_files) == ("coverage.py-json", 2, 2)

    rows = _function_rows(db)
    assert (rows["covered"]["statements"], rows["covered"]["covered"]) == (3, 2)
    assert rows["covered"]["coverage_pct"] == pytest.approx(66.7)
    # The def line ran at import time but must not count as covering never().
    assert (rows["never"]["statements"], rows["never"]["covered"]) == (5, 0)
    assert rows["never"]["measured"] == 1


def test_lcov_and_cobertura_give_the_same_lines(indexed, tmp_path):
    root, _ = indexed
    hits = {n: 1 for n in EXECUTED} | {n: 0 for n in MISSING}
    lcov = "TN:\nSF:pkg/mod.py\n" + "".join(f"DA:{n},{h}\n" for n, h in hits.items()) + "end_of_record\n"
    cobertura = (
        '<?xml version="1.0" ?><coverage><sources><source>' + str(root) + "</source></sources>"
        '<packages><package name="pkg"><classes><class name="mod.py" filename="pkg/mod.py"><lines>'
        + "".join(f'<line number="{n}" hits="{h}"/>' for n, h in hits.items())
        + "</lines></class></classes></package></packages></coverage>"
    )
    as_json = json.dumps({"files": {"pkg/mod.py": {"executed_lines": EXECUTED, "missing_lines": MISSING}}})
    parsed = {fmt: lines for fmt, lines in (parse_report(t, root) for t in (lcov, cobertura, as_json))}
    assert set(parsed) == {"lcov", "cobertura-xml", "coverage.py-json"}
    expected = {str((root / "pkg" / "mod.py").resolve()): hits}
    for lines in parsed.values():
        assert lines == expected


def test_unrecognized_report_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Unrecognized"):
        parse_report("just some text", tmp_path)


def test_a_report_that_matches_nothing_keeps_the_stored_coverage(indexed, tmp_path):
    root, db = indexed
    import_coverage(db, _coverage_json(root))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(CoverageMismatch):
        import_coverage(db, _coverage_json(root), root=elsewhere)
    assert _function_rows(db)["covered"]["covered"] == 2


def test_coverage_survives_reindexing_a_file(indexed):
    root, db = indexed
    import_coverage(db, _coverage_json(root))
    reindex_file(db, root / "pkg" / "mod.py", initialize_vector_extension=False)
    assert _function_rows(db)["never"]["statements"] == 5


def test_coverage_templates(indexed):
    root, db = indexed
    import_coverage(db, _coverage_json(root))

    _, rows = execute_sql_query(db, get_query_template("coverage_risk_hotspots").sql)
    assert [r["name"] for r in rows] == ["never", "covered"]
    assert rows[0]["risk"] == pytest.approx(3.0)  # complexity 3, nothing ran

    _, rows = execute_sql_query(db, get_query_template("uncovered_functions").sql)
    assert [r["name"] for r in rows] == ["never"]

    _, rows = execute_sql_query(db, get_query_template("coverage_by_file").sql)
    # 4 of the file's 10 measurable lines ran; the empty __init__.py has none.
    assert [(Path(r["path"]).name, r["coverage_pct"]) for r in rows] == [
        ("mod.py", pytest.approx(40.0)), ("__init__.py", None)]
    assert all("tests" not in Path(r["path"]).parts for r in rows)

    _, rows = execute_sql_query(db, get_query_template("unmeasured_files").sql)
    assert rows == []  # the only file not in the report is a test file


def test_every_template_runs_on_a_fresh_index(indexed):
    _, db = indexed
    for template in list_query_templates():
        execute_sql_query(db, get_query_template(template["name"]).sql)


def test_cli_import_and_template(indexed, capsys):
    root, db = indexed
    report = _coverage_json(root)
    assert main(["coverage", "import", str(report), "--sqlite-db", str(db)]) == 0
    assert "2 of them are in the index" in capsys.readouterr().out

    assert main(["query", "template", "uncovered_functions", "--sqlite-db", str(db),
                 "--output", "json", "--columns", "name,statements"]) == 0
    assert json.loads(capsys.readouterr().out) == [{"name": "never", "statements": 5}]

    assert main(["query", "template", "no_such_template", "--sqlite-db", str(db)]) == 1
    assert main(["coverage", "import", str(report), "--sqlite-db", str(db),
                 "--root", str(root / "tests")]) == 1


def test_cli_lists_templates(capsys):
    assert main(["query", "templates", "--output", "json"]) == 0
    names = {t["name"] for t in json.loads(capsys.readouterr().out)}
    assert {"coverage_risk_hotspots", "uncovered_functions", "function_complexity"} <= names


def test_old_databases_gain_the_coverage_table(tmp_path, indexed):
    _, db = indexed
    with sqlite3.connect(db) as conn:
        conn.execute("DROP VIEW function_coverage")
        conn.execute("DROP TABLE line_coverage")
    root = indexed[0]
    import_coverage(db, _coverage_json(root))
    assert "never" in _function_rows(db)


def test_functions_without_body_line_count_their_first_line(tmp_path):
    """Other adapters don't set body_line: a one-line function such as
    ``const f = x => x + 1`` is measured on its only line."""
    from trailhead.services.indexing.graph import PropertyGraph

    root = tmp_path / "web"
    root.mkdir()
    script = root / "app.js"
    script.write_text("const transform = x => x + 1;\n")
    graph = PropertyGraph()
    module = graph.add_vertex("module", name="app", path=str(script))
    func = graph.add_vertex("function", name="transform", path=str(script), line=1,
                            end_line=1, complexity=1, source="x => x + 1")
    graph.add_edge("defines", module, func)
    db = tmp_path / "db.sqlite"
    persist_graph(graph, db)

    report = root / "lcov.info"
    report.write_text("SF:app.js\nDA:1,0\nend_of_record\n")
    import_coverage(db, report)

    _, rows = execute_sql_query(db, get_query_template("uncovered_functions").sql)
    assert [(r["name"], r["statements"]) for r in rows] == [("transform", 1)]


def test_a_multi_line_signature_is_not_part_of_the_body(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "mod.py").write_text("def f(\n    a,\n    b,\n):\n    return a + b\n")
    db = tmp_path / "db.sqlite"
    persist_graph(index_directory(root), db)
    report = root / "coverage.json"
    report.write_text(json.dumps({"files": {"mod.py": {"executed_lines": [1], "missing_lines": [5]}}}))
    import_coverage(db, report)
    row = _function_rows(db)["f"]
    assert (row["statements"], row["covered"]) == (1, 0)

