"""Decorators, references and the templates built on them (Python)."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from trailhead.services.indexing.query import execute_sql_query
from trailhead.services.indexing.query_templates import get_query_template
from trailhead.services.indexing.sqlite_store import persist_graph
from trailhead.services.indexing.walker import index_directory


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))


def _edges(graph, label: str) -> set[tuple[str, str]]:
    return {(e.out_v.properties["name"], e.in_v.properties["name"]) for e in graph.edges(label)}


@pytest.fixture
def project(tmp_path):
    def make(files: dict[str, str]):
        _write(tmp_path, files)
        return index_directory(tmp_path)
    return make


def _function(graph, name: str):
    return next(v for v in graph.vertices("function") if v.properties["name"] == name)


def test_decorators_are_recorded_in_order_on_one_line(project):
    graph = project({
        "mod.py": """
            import functools

            @app.route(
                "/x",
                methods=["GET"],
            )
            @functools.cache
            def handler():
                pass

            @dataclass(frozen=True)
            class Point:
                pass

            def plain():
                pass
        """,
    })
    assert _function(graph, "handler").properties["decorators"] == [
        'app.route( "/x", methods=["GET"], )', "functools.cache"]
    point = next(v for v in graph.vertices("class") if v.properties["name"] == "Point")
    assert point.properties["decorators"] == ["dataclass(frozen=True)"]
    assert _function(graph, "plain").properties["decorators"] == []


def test_functions_used_as_values_are_references_not_calls(project):
    graph = project({
        "mod.py": """
            import threading

            def callback():
                pass

            def handler():
                pass

            def worker():
                pass

            HANDLERS = {"x": handler}

            class Runner:
                def run(self):
                    pass

                def start(self):
                    threading.Thread(target=self.run).start()

            def main():
                register(callback)
                threading.Thread(target=worker)
        """,
    })
    refs = _edges(graph, "references")
    assert {("main", "callback"), ("main", "worker"), ("mod", "handler"), ("start", "run")} <= refs
    assert not any(callee in ("callback", "worker", "handler", "run")
                   for _, callee in _edges(graph, "calls"))


def test_module_level_calls_and_decorators_count_as_references(project):
    graph = project({
        "pkg/__init__.py": "",
        "pkg/rules.py": """
            def rule(name):
                def wrap(fn):
                    return fn
                return wrap

            def build():
                return 1
        """,
        "pkg/use.py": """
            from pkg.rules import rule, build

            VALUE = build()

            @rule("x")
            def checked():
                pass
        """,
    })
    refs = _edges(graph, "references")
    assert ("use", "build") in refs and ("use", "rule") in refs


def test_all_and_module_attr_strings_and_pyproject_entry_points(project, tmp_path):
    graph = project({
        "pyproject.toml": """
            [project.scripts]
            tool = "pkg.cli:entry"
        """,
        "pkg/__init__.py": "",
        "pkg/cli.py": """
            __all__ = ["public"]

            def entry():
                pass

            def public():
                pass

            def retained():
                pass
        """,
        "pkg/plugin.py": """
            MANIFEST = {"prune": "pkg.cli:retained", "login": "user:password"}
        """,
    })
    refs = _edges(graph, "references")
    assert ("cli", "public") in refs
    assert ("plugin", "retained") in refs
    assert _function(graph, "entry").properties["config_references"] == [
        str(tmp_path / "pyproject.toml")]


def test_nested_function_calls_are_not_credited_to_the_outer_function(project):
    graph = project({
        "mod.py": """
            def helper():
                pass

            def outer():
                def inner():
                    helper()
                return inner
        """,
    })
    calls = _edges(graph, "calls")
    assert ("inner", "helper") in calls
    assert ("outer", "helper") not in calls
    assert ("outer", "inner") in _edges(graph, "references")


def test_definitions_inside_blocks_and_conditional_alternatives(project):
    graph = project({
        "mod.py": """
            import sys

            if sys.platform == "win32":
                def main():
                    pass
            else:
                def main():
                    pass

            def run(items):
                with open("x") as handle:
                    def count():
                        return 1
                    total = count()
                main()
        """,
    })
    calls = [(e.out_v.properties["name"], e.in_v.properties["name"], e.in_v.properties["line"])
             for e in graph.edges("calls")]
    assert ("run", "count", 13) in calls
    assert {line for caller, callee, line in calls if callee == "main"} == {5, 8}


def test_entry_points_and_possibly_dead_templates(project, tmp_path):
    graph = project({
        "pyproject.toml": '[project.scripts]\ntool = "pkg.cli:entry"\n',
        "pkg/__init__.py": "",
        "pkg/cli.py": """
            @blueprint.get("/items")
            def items():
                return helper()

            def helper():
                return 1

            def entry():
                pass

            def unused(x):
                if x:
                    return 1
                return 2

            class Widget:
                @property
                def size(self):
                    return 1

                def never_called(self):
                    pass
        """,
        "pkg/migrations/versions/0001.py": """
            def upgrade():
                pass
        """,
        "tests/test_cli.py": """
            def test_orphan_helper():
                pass

            def orphan():
                pass
        """,
    })
    db = tmp_path / "db.sqlite"
    persist_graph(graph, db)

    _, rows = execute_sql_query(db, get_query_template("entry_points").sql)
    found = {(r["decorator_name"], r["name"]) for r in rows}
    assert found == {("blueprint.get", "items"), ("pyproject.toml", "entry")}

    _, rows = execute_sql_query(db, get_query_template("possibly_dead_functions").sql)
    assert [r["name"] for r in rows] == ["unused"]


def test_calls_in_assignment_target_receivers_and_indexes_are_kept(project):
    graph = project({
        "mod.py": """
            def factory():
                pass

            def key():
                pass

            def use(table):
                factory().value = 1
                table[key()] = 2
                first, second = 3, 4
        """,
    })
    calls = _edges(graph, "calls")
    assert {("use", "factory"), ("use", "key")} <= calls


def test_a_later_definition_replaces_an_earlier_one(project):
    graph = project({
        "pkg/__init__.py": "",
        "pkg/mod.py": """
            def helper():
                return 1

            def helper():
                return 2

            def use():
                helper()
        """,
        "pkg/other.py": """
            from pkg.mod import helper

            def elsewhere():
                helper()
        """,
    })
    lines = {(e.out_v.properties["name"], e.in_v.properties["line"])
             for e in graph.edges("calls") if e.in_v.properties["name"] == "helper"}
    assert lines == {("use", 5), ("elsewhere", 5)}


def test_lambda_defaults_and_computed_all_keep_their_calls(project):
    graph = project({
        "mod.py": """
            def build():
                return 1

            def make_exports():
                return []

            __all__ = make_exports()

            def outer():
                return lambda value=build(): value
        """,
    })
    assert ("outer", "build") in _edges(graph, "calls")
    assert ("mod", "make_exports") in _edges(graph, "references")


def test_incremental_reindex_keeps_config_references(tmp_path):
    from trailhead.services.indexing.sqlite_store import reindex_file
    from trailhead.services.indexing.query import execute_sql_query

    _write(tmp_path, {
        "pyproject.toml": '[project.scripts]\ntool = "pkg.cli:entry"\n',
        "pkg/__init__.py": "",
        "pkg/cli.py": "def entry():\n    return helper()\n\n\ndef helper():\n    return 1\n",
    })
    db = tmp_path / "db.sqlite"
    persist_graph(index_directory(tmp_path), db)
    cli = tmp_path / "pkg" / "cli.py"
    cli.write_text(cli.read_text() + "\n\ndef added():\n    return entry()\n")
    reindex_file(db, cli, initialize_vector_extension=False)

    _, rows = execute_sql_query(db, "SELECT name, json_extract(properties_json, '$.config_references') AS refs "
                                    "FROM vertices WHERE label = 'function' ORDER BY name")
    refs = {r["name"]: r["refs"] for r in rows}
    assert json.loads(refs["entry"]) == [str(tmp_path / "pyproject.toml")]
    _, rows = execute_sql_query(db, get_query_template("possibly_dead_functions").sql)
    assert [r["name"] for r in rows] == ["added"]


def test_class_body_code_sees_the_class_namespace_but_methods_do_not(project):
    graph = project({
        "mod.py": """
            def build():
                return "module"

            class C:
                def build():
                    return "class"

                VALUE = build()

                def method(self):
                    return build()
        """,
    })
    refs = {(e.out_v.properties["name"], e.in_v.properties["line"]) for e in graph.edges("references")}
    calls = {(e.out_v.properties["name"], e.in_v.properties["line"]) for e in graph.edges("calls")}
    # The module's build() is on line 2, the class's on line 6.
    assert ("C", 6) in refs and ("C", 2) not in refs   # VALUE = build(): the class's build
    assert ("method", 2) in calls                       # a method sees the module's build


def test_every_conditional_definition_of_an_entry_point_is_config_referenced(project, tmp_path):
    graph = project({
        "pyproject.toml": '[project.scripts]\ntool = "pkg.cli:entry"\n',
        "pkg/__init__.py": "",
        "pkg/cli.py": """
            import sys

            if sys.platform == "win32":
                def entry():
                    pass
            else:
                def entry():
                    pass
        """,
    })
    entries = [v for v in graph.vertices("function") if v.properties["name"] == "entry"]
    assert len(entries) == 2
    assert all(v.properties.get("config_references") == [str(tmp_path / "pyproject.toml")]
               for v in entries)


def test_json_export_works_with_conditional_definitions(tmp_path, capsys):
    from trailhead.cli.app import main

    _write(tmp_path, {"mod.py": """
        import sys

        if sys.platform == "win32":
            def main():
                pass
        else:
            def main():
                pass
    """})
    assert main(["index", str(tmp_path), "--in-memory", "--output", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert not any(k.startswith("_") for v in data["vertices"] for k in v)


@pytest.mark.parametrize("use_tomllib", [True, False])
def test_commented_out_entry_points_do_not_count(project, tmp_path, monkeypatch, use_tomllib):
    import builtins
    if not use_tomllib:
        real_import = builtins.__import__
        def no_tomllib(name, *args, **kwargs):
            if name == "tomllib":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)
        monkeypatch.setattr(builtins, "__import__", no_tomllib)
    graph = project({
        "pyproject.toml": '[project.scripts]\ntool = "pkg.cli:entry"  # live\n# retired = "pkg.cli:retired"\n',
        "pkg/__init__.py": "",
        "pkg/cli.py": "def entry():\n    pass\n\n\ndef retired():\n    pass\n",
    })
    refs = {v.properties["name"]: v.properties.get("config_references") for v in graph.vertices("function")}
    assert refs["entry"] == [str(tmp_path / "pyproject.toml")]
    assert refs["retired"] is None
