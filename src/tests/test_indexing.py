"""Tests for the indexing service (property graph model + tree-sitter parser)."""
from __future__ import annotations

import json
import sqlite3

import pytest


# ── PropertyGraph unit tests ──────────────────────────────────────────────────

class TestPropertyGraph:
    def test_add_vertex_stores_label_and_properties(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        v = graph.add_vertex("module", name="mymodule", path="/foo/mymodule.py")
        assert v.label == "module"
        assert v.properties["name"] == "mymodule"
        assert v.properties["path"] == "/foo/mymodule.py"
        assert v.id is not None

    def test_add_edge_stores_label_and_endpoints(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        v1 = graph.add_vertex("module", name="a")
        v2 = graph.add_vertex("class", name="MyClass")
        e = graph.add_edge("defines", v1, v2)
        assert e.label == "defines"
        assert e.out_v.id == v1.id
        assert e.in_v.id == v2.id

    def test_vertices_filter_by_label(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        graph.add_vertex("module", name="a")
        graph.add_vertex("class", name="Foo")
        graph.add_vertex("class", name="Bar")
        assert len(graph.vertices("module")) == 1
        assert len(graph.vertices("class")) == 2
        assert len(graph.vertices()) == 3

    def test_edges_filter_by_label(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        v1 = graph.add_vertex("module", name="m")
        v2 = graph.add_vertex("class", name="C")
        v3 = graph.add_vertex("function", name="f")
        ext = graph.add_vertex("external", name="os")
        graph.add_edge("defines", v1, v2)
        graph.add_edge("defines", v1, v3)
        graph.add_edge("imports", v1, ext)
        assert len(graph.edges("defines")) == 2
        assert len(graph.edges("imports")) == 1
        assert len(graph.edges()) == 3

    def test_out_edges_filtered_by_label(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        mod = graph.add_vertex("module", name="m")
        cls = graph.add_vertex("class", name="C")
        fn = graph.add_vertex("function", name="f")
        graph.add_edge("defines", mod, cls)
        graph.add_edge("defines", mod, fn)
        assert len(graph.out_edges(mod, "defines")) == 2
        assert len(graph.out_edges(cls, "defines")) == 0

    def test_in_edges_filtered_by_label(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        mod = graph.add_vertex("module", name="m")
        cls = graph.add_vertex("class", name="C")
        graph.add_edge("defines", mod, cls)
        assert len(graph.in_edges(cls, "defines")) == 1
        assert len(graph.in_edges(mod, "defines")) == 0

    def test_vertex_ids_are_unique(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        vertices = [graph.add_vertex("module", name=str(i)) for i in range(100)]
        assert len({v.id for v in vertices}) == 100

    def test_get_vertex_returns_vertex_by_id(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        v = graph.add_vertex("module", name="m")
        assert graph.get_vertex(v.id) is v

    def test_get_vertex_returns_none_for_missing_id(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        assert graph.get_vertex("nonexistent") is None

    def test_out_edges_no_label_filter_returns_all(self):
        from trailhead.services.indexing.graph import PropertyGraph

        graph = PropertyGraph()
        a = graph.add_vertex("module", name="a")
        b = graph.add_vertex("external", name="b")
        c = graph.add_vertex("class", name="c")
        graph.add_edge("imports", a, b)
        graph.add_edge("defines", a, c)
        assert len(graph.out_edges(a)) == 2


class TestAdapterDispatch:
    def test_exclusive_matcher_wins_regardless_of_registration_order(self, monkeypatch, tmp_path):
        from trailhead.services.indexing.adapters.base import LanguageAdapter
        from trailhead.services.indexing.adapters.registry import get_adapter
        from trailhead.services.indexing.adapters.registry import register

        class RejectingAdapter(LanguageAdapter):
            extensions = frozenset({".xlang"})

            @classmethod
            def matches(cls, path):
                return False

            def parse(self, path, graph):
                raise NotImplementedError

        class AcceptingAdapter(LanguageAdapter):
            extensions = frozenset({".xlang"})

            @classmethod
            def matches(cls, path):
                return True

            def parse(self, path, graph):
                raise NotImplementedError

        candidate = tmp_path / "demo.xlang"

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(RejectingAdapter())
        register(AcceptingAdapter())
        assert isinstance(get_adapter(candidate), AcceptingAdapter)

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AcceptingAdapter())
        register(RejectingAdapter())
        assert isinstance(get_adapter(candidate), AcceptingAdapter)

    def test_tie_prefers_first_registered_adapter(self, monkeypatch, tmp_path):
        from trailhead.services.indexing.adapters.base import LanguageAdapter
        from trailhead.services.indexing.adapters.registry import get_adapter
        from trailhead.services.indexing.adapters.registry import register

        class FirstAdapter(LanguageAdapter):
            extensions = frozenset({".xlang"})

            @classmethod
            def matches(cls, path):
                return True

            def parse(self, path, graph):
                raise NotImplementedError

        class SecondAdapter(LanguageAdapter):
            extensions = frozenset({".xlang"})

            @classmethod
            def matches(cls, path):
                return True

            def parse(self, path, graph):
                raise NotImplementedError

        candidate = tmp_path / "demo.xlang"

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(FirstAdapter())
        register(SecondAdapter())
        assert isinstance(get_adapter(candidate), FirstAdapter)

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(SecondAdapter())
        register(FirstAdapter())
        assert isinstance(get_adapter(candidate), SecondAdapter)

    def test_has_adapter_false_when_every_candidate_declines(self, monkeypatch, tmp_path):
        from trailhead.services.indexing.adapters.base import LanguageAdapter
        from trailhead.services.indexing.adapters.registry import has_adapter
        from trailhead.services.indexing.adapters.registry import register

        class RejectingAdapter(LanguageAdapter):
            extensions = frozenset({".xlang"})

            @classmethod
            def matches(cls, path):
                return False

            def parse(self, path, graph):
                raise NotImplementedError

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(RejectingAdapter())
        assert has_adapter(tmp_path / "demo.xlang") is False

    def test_instance_method_matches_is_supported(self, monkeypatch, tmp_path):
        from trailhead.services.indexing.adapters.base import LanguageAdapter
        from trailhead.services.indexing.adapters.registry import has_adapter
        from trailhead.services.indexing.adapters.registry import register

        class InstanceMatchAdapter(LanguageAdapter):
            extensions = frozenset({".xlang"})

            def matches(self, path):
                return True

            def parse(self, path, graph):
                raise NotImplementedError

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(InstanceMatchAdapter())
        assert has_adapter(tmp_path / "demo.xlang") is True

    def test_should_index_path_skips_ignored_file_without_matching(self, monkeypatch, tmp_path):
        from trailhead.services.indexing.adapters.base import LanguageAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.discovery import load_ignore_spec
        from trailhead.services.indexing.discovery import should_index_path

        class ExplodingAdapter(LanguageAdapter):
            extensions = frozenset({".xlang"})

            @classmethod
            def matches(cls, path):
                raise AssertionError("matches() should not be called for ignored paths")

            def parse(self, path, graph):
                raise NotImplementedError

        root = tmp_path / "src"
        root.mkdir()
        blocked = root / "blocked.xlang"
        blocked.write_text("hello")
        (root / ".gitignore").write_text("blocked.xlang\n")

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(ExplodingAdapter())
        ignore_spec = load_ignore_spec(root)

        assert (
            should_index_path(
                blocked,
                root,
                spec=ignore_spec,
                suffixes=frozenset({".xlang"}),
            )
            is False
        )

    def test_unclaimed_path_never_reaches_parse_file(self, monkeypatch, tmp_path):
        from trailhead.services.indexing.adapters.base import LanguageAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        class RejectingAdapter(LanguageAdapter):
            extensions = frozenset({".xlang"})

            @classmethod
            def matches(cls, path):
                return False

            def parse(self, path, graph):
                raise NotImplementedError

        root = tmp_path / "src"
        root.mkdir()
        (root / "candidate.xlang").write_text("ignored")

        called = False

        def fail_if_called(path, graph):
            nonlocal called
            called = True
            raise AssertionError("parse_file should not be called")

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        monkeypatch.setattr("trailhead.services.indexing.walker.parse_file", fail_if_called)
        register(RejectingAdapter())

        graph = index_directory(root)

        assert called is False
        assert graph.vertices() == []


# ── Parser tests ──────────────────────────────────────────────────────────────

class TestParsePythonFile:
    def test_parses_module_docstring(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "docmod.py"
        f.write_text('"""module docs"""\n\nimport os\n')
        graph = PropertyGraph()
        module_v = parse_python_file(f, graph)

        assert module_v.properties["docstring"] == "module docs"

    def test_parses_module_vertex(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "mymodule.py"
        f.write_text("")
        graph = PropertyGraph()
        module_v = parse_python_file(f, graph)
        assert module_v.label == "module"
        assert module_v.properties["name"] == "mymodule"
        assert module_v.properties["path"] == str(f)

    def test_parses_top_level_function(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "funcs.py"
        f.write_text("def greet(name):\n    return 'hi'\n")
        graph = PropertyGraph()
        parse_python_file(f, graph)

        funcs = graph.vertices("function")
        assert len(funcs) == 1
        assert funcs[0].properties["name"] == "greet"
        assert funcs[0].properties["line"] == 1

    def test_function_source_and_docstring_are_captured(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "funcs.py"
        f.write_text(
            "def greet(name):\n"
            "    \"\"\"Say hi\"\"\"\n"
            "    message = f'hi {name}'\n"
            "    return message\n"
        )
        graph = PropertyGraph()
        parse_python_file(f, graph)

        func = graph.vertices("function")[0]
        assert func.properties["docstring"] == "Say hi"
        assert "message = f'hi {name}'" in func.properties["source"]

    def test_method_source_and_docstring_are_captured(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "animal.py"
        f.write_text(
            "class Dog:\n"
            "    def bark(self):\n"
            "        \"\"\"Bark loudly\"\"\"\n"
            "        return 'woof'\n"
        )
        graph = PropertyGraph()
        parse_python_file(f, graph)

        method = graph.vertices("function")[0]
        assert method.properties["docstring"] == "Bark loudly"
        assert "return 'woof'" in method.properties["source"]

    def test_parses_class(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "classes.py"
        f.write_text("class Dog:\n    pass\n")
        graph = PropertyGraph()
        parse_python_file(f, graph)

        classes = graph.vertices("class")
        assert len(classes) == 1
        assert classes[0].properties["name"] == "Dog"
        assert classes[0].properties["line"] == 1

    def test_parses_class_methods(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "animal.py"
        f.write_text(
            "class Dog:\n"
            "    def bark(self):\n"
            "        pass\n"
            "    def sit(self):\n"
            "        pass\n"
        )
        graph = PropertyGraph()
        parse_python_file(f, graph)

        methods = graph.vertices("function")
        assert len(methods) == 2
        assert {v.properties["name"] for v in methods} == {"bark", "sit"}

    def test_method_edges_from_class(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "animal.py"
        f.write_text("class Dog:\n    def bark(self):\n        pass\n")
        graph = PropertyGraph()
        parse_python_file(f, graph)

        classes = graph.vertices("class")
        assert len(classes) == 1
        method_edges = graph.out_edges(classes[0], "has_method")
        assert len(method_edges) == 1
        assert method_edges[0].in_v.properties["name"] == "bark"

    def test_module_defines_edge_to_class(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "mod.py"
        f.write_text("class Foo:\n    pass\n")
        graph = PropertyGraph()
        module_v = parse_python_file(f, graph)

        define_edges = graph.out_edges(module_v, "defines")
        assert len(define_edges) == 1
        assert define_edges[0].in_v.label == "class"

    def test_module_defines_edge_to_top_level_function(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "mod.py"
        f.write_text("def foo():\n    pass\n")
        graph = PropertyGraph()
        module_v = parse_python_file(f, graph)

        define_edges = graph.out_edges(module_v, "defines")
        assert len(define_edges) == 1
        assert define_edges[0].in_v.label == "function"

    def test_parses_import_statement(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "importer.py"
        f.write_text("import os\nimport sys\n")
        graph = PropertyGraph()
        module_v = parse_python_file(f, graph)

        imported = {e.in_v.properties["name"] for e in graph.out_edges(module_v, "imports")}
        assert imported == {"os", "sys"}

    def test_parses_from_import_statement(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "importer.py"
        f.write_text("from pathlib import Path\n")
        graph = PropertyGraph()
        module_v = parse_python_file(f, graph)

        import_edges = graph.out_edges(module_v, "imports")
        assert len(import_edges) == 1
        assert import_edges[0].in_v.properties["name"] == "pathlib"

    def test_duplicate_imports_share_external_vertex(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f1 = tmp_path / "a.py"
        f2 = tmp_path / "b.py"
        f1.write_text("import os\n")
        f2.write_text("import os\n")
        graph = PropertyGraph()
        parse_python_file(f1, graph)
        parse_python_file(f2, graph)

        os_vertices = [v for v in graph.vertices("external") if v.properties["name"] == "os"]
        assert len(os_vertices) == 1

    def test_decorated_function_is_captured(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "deco.py"
        f.write_text("import functools\n\n@functools.cache\ndef expensive():\n    pass\n")
        graph = PropertyGraph()
        parse_python_file(f, graph)

        names = {v.properties["name"] for v in graph.vertices("function")}
        assert "expensive" in names

    def test_decorated_method_is_captured(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "cls.py"
        f.write_text(
            "class Foo:\n"
            "    @staticmethod\n"
            "    def helper():\n"
            "        pass\n"
        )
        graph = PropertyGraph()
        parse_python_file(f, graph)

        classes = graph.vertices("class")
        assert len(classes) == 1
        method_edges = graph.out_edges(classes[0], "has_method")
        assert len(method_edges) == 1
        assert method_edges[0].in_v.properties["name"] == "helper"

    def test_nested_function_are_captured(self, tmp_path):
        """Functions defined inside other functions are indexed."""
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.parser import parse_python_file

        f = tmp_path / "nested.py"
        f.write_text(
            "def outer():\n"
            "    def inner():\n"
            "        pass\n"
        )
        graph = PropertyGraph()
        parse_python_file(f, graph)

        func_names = {v.properties["name"] for v in graph.vertices("function")}
        assert "outer" in func_names
        assert "inner" in func_names


# ── Walker tests ──────────────────────────────────────────────────────────────

class TestIndexDirectory:
    def test_empty_directory(self, tmp_path):
        from trailhead.services.indexing.walker import index_directory

        graph = index_directory(tmp_path)
        assert graph.vertices() == []
        assert graph.edges() == []

    def test_indexes_single_file(self, tmp_path):
        from trailhead.services.indexing.walker import index_directory

        (tmp_path / "foo.py").write_text("def bar(): pass\n")
        graph = index_directory(tmp_path)
        assert len(graph.vertices("module")) == 1
        assert len(graph.vertices("function")) == 1

    def test_recurses_into_subdirectories(self, tmp_path):
        from trailhead.services.indexing.walker import index_directory

        sub = tmp_path / "sub"
        sub.mkdir()
        (tmp_path / "root.py").write_text("")
        (sub / "nested.py").write_text("")
        graph = index_directory(tmp_path)
        module_names = {v.properties["name"] for v in graph.vertices("module")}
        assert "root" in module_names
        assert "nested" in module_names

    def test_ignores_non_python_files(self, tmp_path):
        from trailhead.services.indexing.walker import index_directory

        (tmp_path / "README.md").write_text("# readme")
        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "script.py").write_text("")
        graph = index_directory(tmp_path)
        assert len(graph.vertices("module")) == 1

    def test_respects_ignore_files_with_trailheadignore_precedence(self, tmp_path):
        from trailhead.services.indexing.walker import index_directory

        (tmp_path / ".gitignore").write_text("*.py\n")
        (tmp_path / ".trailheadignore").write_text("!keep.py\n")
        (tmp_path / "keep.py").write_text("def keep():\n    pass\n")
        (tmp_path / "drop.py").write_text("def drop():\n    pass\n")

        graph = index_directory(tmp_path)

        module_names = {v.properties["name"] for v in graph.vertices("module")}
        assert module_names == {"keep"}

    def test_ignores_directories_listed_in_ignore_files(self, tmp_path):
        from trailhead.services.indexing.walker import index_directory

        generated = tmp_path / "generated"
        generated.mkdir()
        (tmp_path / ".gitignore").write_text("generated/\n")
        (tmp_path / "keep.py").write_text("def keep():\n    pass\n")
        (generated / "skip.py").write_text("def skip():\n    pass\n")

        graph = index_directory(tmp_path)

        module_names = {v.properties["name"] for v in graph.vertices("module")}
        assert module_names == {"keep"}

    def test_accepts_existing_graph(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.walker import index_directory

        (tmp_path / "a.py").write_text("")
        graph = PropertyGraph()
        result = index_directory(tmp_path, graph=graph)
        assert result is graph
        assert len(result.vertices("module")) == 1

    def test_multiple_files_accumulate_in_graph(self, tmp_path):
        from trailhead.services.indexing.walker import index_directory

        (tmp_path / "a.py").write_text("class A: pass\n")
        (tmp_path / "b.py").write_text("class B: pass\n")
        graph = index_directory(tmp_path)
        assert len(graph.vertices("module")) == 2
        assert len(graph.vertices("class")) == 2

    def test_parse_failure_logs_summary_and_continues(self, tmp_path, caplog):
        import logging
        from trailhead.services.indexing.walker import index_directory

        good = tmp_path / "good.py"
        bad = tmp_path / "bad.py"
        good.write_text("def ok(): pass\n")
        bad.write_text("def ok(): pass\n")

        with caplog.at_level(logging.WARNING):
            # Patch parse_file to raise on bad.py
            import trailhead.services.indexing.walker as walker_mod
            original = walker_mod.parse_file

            def patched(path, graph):
                if path == bad:
                    raise RuntimeError("simulated parse error")
                return original(path, graph)

            walker_mod.parse_file = patched
            try:
                graph = index_directory(tmp_path)
            finally:
                walker_mod.parse_file = original

        # Good file was indexed despite the failure
        assert len(graph.vertices("function")) == 1
        # Summary warning was emitted
        assert any("1 of 2" in r.message and "skipped" in r.message for r in caplog.records)


class TestSqliteStore:
    def test_persist_graph_creates_db_and_saves_rows(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.sqlite_store import persist_graph

        graph = PropertyGraph()
        mod = graph.add_vertex("module", name="m", path="/tmp/m.py")
        fn = graph.add_vertex("function", name="f", path="/tmp/m.py", line=1)
        graph.add_edge("defines", mod, fn)

        db = tmp_path / "graph.db"
        v_count, e_count = persist_graph(graph, db)

        assert db.exists()
        assert v_count == 2
        assert e_count == 1

    def test_load_graph_round_trip(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.sqlite_store import load_graph
        from trailhead.services.indexing.sqlite_store import persist_graph

        graph = PropertyGraph()
        mod = graph.add_vertex("module", name="m", path="/tmp/m.py")
        cls = graph.add_vertex("class", name="C", path="/tmp/m.py", line=2)
        graph.add_edge("defines", mod, cls)

        db = tmp_path / "graph.db"
        persist_graph(graph, db)
        loaded = load_graph(db)

        assert len(loaded.vertices("module")) == 1
        assert len(loaded.vertices("class")) == 1
        assert len(loaded.edges("defines")) == 1

    def test_persist_replace_mode_clears_existing_rows(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.sqlite_store import persist_graph

        db = tmp_path / "graph.db"

        g1 = PropertyGraph()
        a = g1.add_vertex("module", name="a", path="/tmp/a.py")
        b = g1.add_vertex("function", name="fa", path="/tmp/a.py", line=1)
        g1.add_edge("defines", a, b)
        persist_graph(g1, db)

        g2 = PropertyGraph()
        c = g2.add_vertex("module", name="c", path="/tmp/c.py")
        d = g2.add_vertex("function", name="fc", path="/tmp/c.py", line=1)
        g2.add_edge("defines", c, d)
        v_count, e_count = persist_graph(g2, db, append=False)

        assert v_count == 2
        assert e_count == 1

    def test_persist_append_mode_keeps_existing_rows(self, tmp_path):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.sqlite_store import persist_graph

        db = tmp_path / "graph.db"

        g1 = PropertyGraph()
        a = g1.add_vertex("module", name="a", path="/tmp/a.py")
        b = g1.add_vertex("function", name="fa", path="/tmp/a.py", line=1)
        g1.add_edge("defines", a, b)
        persist_graph(g1, db)

        g2 = PropertyGraph()
        c = g2.add_vertex("module", name="c", path="/tmp/c.py")
        d = g2.add_vertex("function", name="fc", path="/tmp/c.py", line=1)
        g2.add_edge("defines", c, d)
        v_count, e_count = persist_graph(g2, db, append=True)

        assert v_count == 4
        assert e_count == 2

    def test_persist_indexed_files_respects_ignore_files(self, tmp_path):
        from trailhead.services.indexing.sqlite_store import get_indexed_files
        from trailhead.services.indexing.sqlite_store import persist_indexed_files

        root = tmp_path / "src"
        root.mkdir()
        (root / ".gitignore").write_text("skip.py\n")
        (root / "keep.py").write_text("def keep():\n    pass\n")
        (root / "skip.py").write_text("def skip():\n    pass\n")
        db = tmp_path / "graph.db"

        count = persist_indexed_files(root, db)
        indexed_files = get_indexed_files(db)

        assert count == 1
        assert set(indexed_files) == {str((root / "keep.py").resolve())}

    def test_persist_vertex_embeddings_writes_rows(self, tmp_path, monkeypatch):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.sqlite_store import persist_graph
        from trailhead.services.indexing.sqlite_store import persist_vertex_embeddings

        graph = PropertyGraph()
        mod = graph.add_vertex("module", name="m", path="/tmp/m.py")
        fn = graph.add_vertex("function", name="f", path="/tmp/m.py", line=1)
        graph.add_edge("defines", mod, fn)

        monkeypatch.setattr(
            "trailhead.services.indexing.sqlite_store.generate_embeddings",
            lambda texts, model_name, cache_folder=None: [[0.1, 0.2, 0.3] for _ in texts],
        )
        monkeypatch.setattr(
            "trailhead.services.indexing.sqlite_store._try_initialize_sqlite_vector",
            lambda conn, dimension: True,
        )

        db = tmp_path / "graph.db"
        persist_graph(graph, db)
        rows, dim, vector_ready = persist_vertex_embeddings(
            graph,
            db,
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )

        assert rows == 2
        assert dim == 3
        assert vector_ready is True

        with sqlite3.connect(db) as conn:
            count = conn.execute("SELECT COUNT(*) FROM vertex_embeddings").fetchone()[0]
            stored_dim = conn.execute(
                "SELECT DISTINCT dimension FROM vertex_embeddings"
            ).fetchone()[0]
            assert count == 2
            assert stored_dim == 3

    def test_persist_vertex_embeddings_replace_mode_clears_previous(self, tmp_path, monkeypatch):
        from trailhead.services.indexing.graph import PropertyGraph
        from trailhead.services.indexing.sqlite_store import persist_graph
        from trailhead.services.indexing.sqlite_store import persist_vertex_embeddings

        monkeypatch.setattr(
            "trailhead.services.indexing.sqlite_store.generate_embeddings",
            lambda texts, model_name, cache_folder=None: [[0.1, 0.2] for _ in texts],
        )

        db = tmp_path / "graph.db"

        g1 = PropertyGraph()
        g1.add_vertex("module", name="a", path="/tmp/a.py")
        persist_graph(g1, db)
        persist_vertex_embeddings(g1, db, model_name="m1", append=False)

        g2 = PropertyGraph()
        g2.add_vertex("module", name="b", path="/tmp/b.py")
        persist_graph(g2, db, append=False)
        rows, _, _ = persist_vertex_embeddings(g2, db, model_name="m1", append=False)

        assert rows == 1


class TestIndexCommandSqlite:
    def test_index_command_writes_sqlite_file(self, tmp_path):
        from trailhead.cli import app as cli

        src = tmp_path / "src"
        src.mkdir()
        (src / "a.py").write_text("def hello():\n    pass\n")
        db = tmp_path / "graph.db"

        rc = cli.main(["index", str(src), "--sqlite-db", str(db)])

        assert rc == 0
        assert db.exists()

    def test_index_command_embed_model_uses_the_default_db(self, tmp_path, monkeypatch):
        """--embed-model without --sqlite-db indexes into <dir>/.trailhead/db.sqlite."""
        from trailhead.cli import app as cli

        src = tmp_path / "src"
        src.mkdir()
        (src / "a.py").write_text("def hello():\n    pass\n")
        used = {}

        class FakeIndexer:
            def __init__(self, *, root, db_path, model_name, cache_folder):
                used.update(db_path=db_path, model_name=model_name)

            def synchronize(self):
                used["synchronized"] = True

        monkeypatch.setattr("trailhead.cli.commands.index.LiveIndexer", FakeIndexer)

        rc = cli.main(["index", str(src), "--embed-model", "sentence-transformers/all-MiniLM-L6-v2"])
        assert rc == 0
        assert used == {
            "db_path": src.resolve() / ".trailhead" / "db.sqlite",
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "synchronized": True,
        }

    def test_index_command_embed_model_persists_vectors(self, tmp_path, monkeypatch):
        from trailhead.cli import app as cli

        src = tmp_path / "src"
        src.mkdir()
        (src / "a.py").write_text("def hello():\n    pass\n")
        db = tmp_path / "graph.db"

        monkeypatch.setattr(
            "trailhead.cli.commands.index.persist_vertex_embeddings",
            lambda graph, db_path, **kwargs: (2, 384, True),
        )

        rc = cli.main(
            [
                "index",
                str(src),
                "--sqlite-db",
                str(db),
                "--embed-model",
                "sentence-transformers/all-MiniLM-L6-v2",
            ]
        )
        assert rc == 0


class TestIndexCommandDryRun:
    def test_dry_run_lists_candidates_without_creating_db(self, tmp_path, capsys):
        from trailhead.cli import app as cli

        src = tmp_path / "src"
        src.mkdir()
        (src / ".gitignore").write_text("*.py\n")
        (src / ".trailheadignore").write_text("!keep.py\n")
        (src / "keep.py").write_text("def keep():\n    pass\n")
        (src / "drop.py").write_text("def drop():\n    pass\n")

        rc = cli.main(["index", str(src), "--dry-run"])
        output = capsys.readouterr().out

        assert rc == 0
        assert "Would index 1 file(s)" in output
        assert "keep.py" in output
        assert "drop.py" not in output
        assert not (src / ".trailhead").exists()

    def test_dry_run_json_uses_preview_schema(self, tmp_path, capsys):
        from trailhead.cli import app as cli

        src = tmp_path / "src"
        src.mkdir()
        (src / "keep.py").write_text("def keep():\n    pass\n")

        rc = cli.main(["index", str(src), "--dry-run", "--output", "json"])
        payload = json.loads(capsys.readouterr().out)

        assert rc == 0
        assert payload == {
            "root": str(src.resolve()),
            "count": 1,
            "files": ["keep.py"],
        }

    @pytest.mark.parametrize(
        "argv",
        [
            ["index", "src", "--dry-run", "--watch"],
            ["index", "src", "--dry-run", "--in-memory"],
            ["index", "src", "--dry-run", "--sqlite-db", "graph.db"],
            ["index", "src", "--dry-run", "--embed-model", "sentence-transformers/all-MiniLM-L6-v2"],
        ],
    )
    def test_dry_run_rejects_incompatible_flags(self, tmp_path, argv):
        from trailhead.cli import app as cli

        src = tmp_path / "src"
        src.mkdir()
        (src / "keep.py").write_text("def keep():\n    pass\n")

        normalized_argv = [str(src) if arg == "src" else arg for arg in argv]

        rc = cli.main(normalized_argv)

        assert rc == 1
