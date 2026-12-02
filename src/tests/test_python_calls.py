"""Call-edge resolution for Python: scope, imports, classes and inference."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from trailhead.services.indexing.walker import index_directory


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))


def _calls(graph) -> set[tuple[str, str, str]]:
    """``(caller, callee "file:name", resolution)`` for every call edge."""
    found = set()
    for edge in graph.edges("calls"):
        callee = edge.in_v.properties
        found.add((
            edge.out_v.properties["name"],
            f"{Path(callee['path']).name}:{callee['name']}",
            edge.properties.get("resolution"),
        ))
    return found


def _pairs(graph) -> set[tuple[str, str]]:
    return {(caller, callee) for caller, callee, _ in _calls(graph)}


@pytest.fixture
def project(tmp_path):
    def make(files: dict[str, str]):
        _write(tmp_path, files)
        return index_directory(tmp_path)
    return make


def test_builtin_and_library_methods_do_not_become_project_calls(project):
    graph = project({
        "app/__init__.py": "",
        "app/a_users.py": """
            def get(user_id):
                return user_id

            def join(parts):
                return parts
        """,
        "app/z_other.py": """
            import os

            def work(mapping, words):
                mapping.get("x")
                ", ".join(words)
                os.path.join("a", "b")
        """,
    })
    # The callee file is parsed first, so the old by-name lookup did see them.
    assert ("work", "a_users.py:get") not in _pairs(graph)
    assert ("work", "a_users.py:join") not in _pairs(graph)


def test_same_file_function_and_nested_function(project):
    graph = project({
        "mod.py": """
            def helper():
                pass

            def outer():
                def inner():
                    helper()
                inner()
        """,
    })
    assert ("outer", "mod.py:inner", "exact") in _calls(graph)
    assert ("inner", "mod.py:helper", "exact") in _calls(graph)


def test_a_parameter_shadows_a_module_function(project):
    graph = project({
        "mod.py": """
            def get():
                pass

            def use(get):
                get()
        """,
    })
    assert ("use", "mod.py:get") not in _pairs(graph)


def test_self_calls_pick_the_method_of_the_right_class(project):
    graph = project({
        "mod.py": """
            class A:
                def run(self):
                    self.step()

                def step(self):
                    pass

            class B:
                def run(self):
                    self.step()

                def step(self):
                    pass
        """,
    })
    a_step = next(v for v in graph.vertices("function")
                  if v.properties["name"] == "step" and v.properties["line"] == 6)
    a_run = next(v for v in graph.vertices("function")
                 if v.properties["name"] == "run" and v.properties["line"] == 3)
    edges = [e for e in graph.out_edges(a_run, "calls")]
    assert [e.in_v.id for e in edges] == [a_step.id]


def test_inherited_and_super_calls_across_files(project):
    graph = project({
        "pkg/__init__.py": "",
        "pkg/base.py": """
            class Base:
                def setup(self):
                    pass

                def close(self):
                    pass
        """,
        "pkg/child.py": """
            from .base import Base

            class Child(Base):
                def close(self):
                    super().close()
                    self.setup()
        """,
    })
    calls = _calls(graph)
    assert ("close", "base.py:close", "exact") in calls
    assert ("close", "base.py:setup", "exact") in calls


def test_imports_absolute_aliased_and_module_attribute(project):
    graph = project({
        "pkg/__init__.py": "",
        "pkg/jobs/__init__.py": "",
        "pkg/jobs/queue.py": """
            def submit():
                pass

            def claim():
                pass
        """,
        "pkg/util.py": """
            def make():
                pass
        """,
        "pkg/cli.py": """
            import pkg.util
            from pkg.jobs import queue
            from pkg.jobs.queue import claim as take
            import pkg.jobs.queue as q

            def main():
                queue.submit()
                take()
                q.claim()
                pkg.util.make()
        """,
    })
    calls = _calls(graph)
    assert ("main", "queue.py:submit", "exact") in calls
    assert ("main", "queue.py:claim", "exact") in calls
    assert ("main", "util.py:make", "exact") in calls


def test_relative_import_star_import_and_package_reexport(project):
    graph = project({
        "pkg/__init__.py": "from .impl import public\n",
        "pkg/impl.py": """
            def public():
                pass

            def starred():
                pass
        """,
        "pkg/sub/__init__.py": "",
        "pkg/sub/use.py": """
            from .. import public
            from ..impl import *

            def caller():
                public()
                starred()
        """,
        "outside.py": """
            from pkg import public

            def entry():
                public()
        """,
    })
    calls = _calls(graph)
    assert ("caller", "impl.py:public", "exact") in calls
    assert ("caller", "impl.py:starred", "exact") in calls
    assert ("entry", "impl.py:public", "exact") in calls


def test_constructor_and_classmethod_calls(project):
    graph = project({
        "pkg/__init__.py": "",
        "pkg/model.py": """
            class Thing:
                def __init__(self):
                    pass

                @classmethod
                def build(cls):
                    return cls()
        """,
        "pkg/use.py": """
            from pkg.model import Thing

            def make():
                Thing()
                Thing.build()
        """,
    })
    calls = _calls(graph)
    assert ("make", "model.py:__init__", "exact") in calls
    assert ("make", "model.py:build", "exact") in calls


def test_resolution_does_not_depend_on_file_order(project):
    # "a_caller.py" is parsed before "z_callee.py".
    graph = project({
        "pkg/__init__.py": "",
        "pkg/a_caller.py": """
            from pkg.z_callee import later

            def first():
                later()
        """,
        "pkg/z_callee.py": """
            def later():
                pass
        """,
    })
    assert ("first", "z_callee.py:later", "exact") in _calls(graph)


def test_inferred_calls_need_a_unique_uncommon_method_name(project):
    graph = project({
        "pkg/__init__.py": "",
        "pkg/store.py": """
            class Store:
                def reconcile_ledger(self):
                    pass

                def get(self):
                    pass

            class One:
                def shared(self):
                    pass

            class Two:
                def shared(self):
                    pass
        """,
        "pkg/use.py": """
            def work(store):
                store.reconcile_ledger()
                store.get()
                store.shared()
        """,
    })
    calls = _calls(graph)
    assert ("work", "store.py:reconcile_ledger", "inferred") in calls
    assert ("work", "store.py:get") not in _pairs(graph)
    assert ("work", "store.py:shared") not in _pairs(graph)


def test_product_code_is_not_inferred_to_call_test_code(project):
    graph = project({
        "pkg/__init__.py": "",
        "pkg/z_run.py": """
            def work(session):
                session.fetch_rows_for_report()
        """,
        "a_tests/tests/test_run.py": """
            class FakeSession:
                def fetch_rows_for_report(self):
                    pass

            def test_it(fake):
                fake.fetch_rows_for_report()
        """,
    })
    pairs = _pairs(graph)
    assert ("work", "test_run.py:fetch_rows_for_report") not in pairs
    assert ("test_it", "test_run.py:fetch_rows_for_report") in pairs


def test_ambiguous_module_names_are_not_guessed(project):
    graph = project({
        "one/helpers.py": "def thing():\n    pass\n",
        "two/helpers.py": "def thing():\n    pass\n",
        "main.py": """
            from helpers import thing

            def go():
                thing()
        """,
    })
    assert not any(caller == "go" for caller, _ in _pairs(graph))


def test_incremental_parse_keeps_same_file_calls(tmp_path):
    from trailhead.services.indexing.graph import PropertyGraph
    from trailhead.services.indexing.parser import parse_python_file

    path = tmp_path / "mod.py"
    path.write_text("class A:\n    def a(self):\n        self.b()\n    def b(self):\n        helper()\n\n"
                    "def helper():\n    pass\n")
    graph = PropertyGraph()
    parse_python_file(path, graph)  # no finalize, as in reindex_file
    assert _pairs(graph) == {("a", "mod.py:b"), ("b", "mod.py:helper")}


def test_functions_and_classes_record_their_end_line(project):
    graph = project({"mod.py": "class A:\n    def f(self):\n        pass\n\n\ndef g():\n    return 1\n"})
    ends = {v.properties["name"]: v.properties["end_line"]
            for v in graph.vertices() if v.label in ("class", "function")}
    assert ends == {"A": 3, "f": 3, "g": 7}


def test_function_local_imports_stay_in_their_function(project):
    graph = project({
        "pkg/__init__.py": "",
        "pkg/acts.py": """
            def alpha():
                pass

            def beta():
                pass
        """,
        "pkg/use.py": """
            def first():
                from pkg.acts import alpha as action
                action()

            def second():
                from pkg.acts import beta as action
                action()

            def third():
                action()
        """,
    })
    pairs = _pairs(graph)
    assert ("first", "acts.py:alpha") in pairs
    assert ("second", "acts.py:beta") in pairs
    assert ("first", "acts.py:beta") not in pairs
    assert ("second", "acts.py:alpha") not in pairs
    assert not any(caller == "third" for caller, _ in pairs)


def test_comprehension_and_lambda_names_stay_in_their_own_scope(project):
    graph = project({
        "mod.py": """
            def helper():
                pass

            def get():
                pass

            def use(items):
                names = [helper for helper in items]
                helper()
                pick = lambda get: get()
                return names, pick

            def shadowed(items):
                return [helper() for helper in items]
        """,
    })
    pairs = _pairs(graph)
    assert ("use", "mod.py:helper") in pairs
    assert ("use", "mod.py:get") not in pairs
    assert ("shadowed", "mod.py:helper") not in pairs


# ── namespace packages (no __init__.py) ────────────────────────────────────


def test_an_import_from_a_namespace_package_is_resolved(project):
    graph = project({
        "pkg/core.py": "def helper():\n    return 1\n",
        "pkg/sub/deep.py": "def leaf():\n    return 2\n",
        "tests/test_core.py": (
            "from pkg.core import helper\n"
            "import pkg.sub.deep\n\n\n"
            "def test_helper():\n"
            "    assert helper() == 1\n"
            "    assert pkg.sub.deep.leaf() == 2\n"
        ),
    })
    assert {("test_helper", "core.py:helper"), ("test_helper", "deep.py:leaf")} <= _pairs(graph)


def test_an_ambiguous_namespace_module_is_not_resolved(project):
    graph = project({
        "one/pkg/core.py": "def helper():\n    return 1\n",
        "two/pkg/core.py": "def helper():\n    return 2\n",
        "tests/test_core.py": (
            "from pkg.core import helper\n\n\n"
            "def test_helper():\n"
            "    assert helper()\n"
        ),
    })
    assert not {pair for pair in _pairs(graph) if pair[0] == "test_helper"}
