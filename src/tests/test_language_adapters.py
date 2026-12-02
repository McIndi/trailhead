"""Every optional language adapter, on a small file of its language.

CI installs all the languages, so each adapter is tested there; locally a
test is skipped when its tree-sitter package is not installed.
"""
from __future__ import annotations

import pytest

from trailhead.services.indexing.walker import index_directory

# language: (tree-sitter module, file name, source). Each source defines
# the functions `helper` and `entry`, and `entry` calls `helper`.
SOURCES = {
    "javascript": ("tree_sitter_javascript", "app.js",
                   "function helper(x) { return x + 1; }\n"
                   "function entry() { return helper(1); }\n"),
    "typescript": ("tree_sitter_typescript", "app.ts",
                   "function helper(x: number): number { return x + 1; }\n"
                   "function entry(): number { return helper(1); }\n"),
    "rust": ("tree_sitter_rust", "app.rs",
             "fn helper(x: i32) -> i32 { x + 1 }\n"
             "fn entry() -> i32 { helper(1) }\n"),
    "go": ("tree_sitter_go", "app.go",
           "package app\n\nfunc helper(x int) int { return x + 1 }\n\n"
           "func entry() int { return helper(1) }\n"),
    "java": ("tree_sitter_java", "App.java",
             "class App {\n"
             "    static int helper(int x) { return x + 1; }\n"
             "    static int entry() { return helper(1); }\n"
             "}\n"),
    "csharp": ("tree_sitter_c_sharp", "App.cs",
               "class App {\n"
               "    static int helper(int x) { return x + 1; }\n"
               "    static int entry() { return helper(1); }\n"
               "}\n"),
    "c": ("tree_sitter_c", "app.c",
          "int helper(int x) { return x + 1; }\n"
          "int entry(void) { return helper(1); }\n"),
    "cpp": ("tree_sitter_cpp", "app.cpp",
            "int helper(int x) { return x + 1; }\n"
            "int entry() { return helper(1); }\n"),
    "ruby": ("tree_sitter_ruby", "app.rb",
             "def helper(x)\n  x + 1\nend\n\ndef entry\n  helper(1)\nend\n"),
    "php": ("tree_sitter_php", "app.php",
            "<?php\nfunction helper($x) { return $x + 1; }\n"
            "function entry() { return helper(1); }\n"),
    "bash": ("tree_sitter_bash", "app.sh",
             "helper() {\n  echo \"$1\"\n}\n\nentry() {\n  helper 1\n}\n"),
}


def _functions(graph):
    return {v.properties["name"] for v in graph.vertices("function")}


@pytest.mark.parametrize("language", sorted(SOURCES))
def test_the_adapter_finds_the_functions_of_its_language(tmp_path, language):
    module, name, source = SOURCES[language]
    pytest.importorskip(module)
    (tmp_path / name).write_text(source)
    graph = index_directory(tmp_path)
    assert [v.properties["name"] for v in graph.vertices("module")] == [name.rsplit(".", 1)[0]]
    assert {"helper", "entry"} <= _functions(graph)


HTML = """<!DOCTYPE html>
<html>
<head>
  <title>Jobs</title>
  <link rel="stylesheet" href="css/site.css">
  <script src="js/app.js" defer></script>
  <script id="boot" src="js/boot.js"></script>
</head>
<body>
  <main id="jobs">
    <table id='job-table'></table>
    <div id=unquoted></div>
    <div id=""></div>
  </main>
</body>
</html>
"""


def test_html_reads_quoted_and_unquoted_attributes(tmp_path):
    pytest.importorskip("tree_sitter_html")
    (tmp_path / "jobs.html").write_text(HTML)
    graph = index_directory(tmp_path)
    (module,) = graph.vertices("module")
    assert module.properties["docstring"] == "Jobs"
    assert _functions(graph) == {"boot", "jobs", "job-table", "unquoted"}
    externals = {v.properties["name"] for v in graph.vertices("external")}
    # The script with an id keeps its src.
    assert externals == {"css/site.css", "js/app.js", "js/boot.js"}


# ── calls linked by name ───────────────────────────────────────────────────


def _calls(graph):
    return {
        (e.out_v.properties["name"], e.in_v.properties["name"],
         e.in_v.properties["path"].rsplit("/", 1)[-1], e.properties.get("resolution"))
        for e in graph.edges("calls")
    }


@pytest.mark.parametrize("language", sorted(SOURCES))
def test_a_call_within_the_file_is_exact(tmp_path, language):
    module, name, source = SOURCES[language]
    pytest.importorskip(module)
    (tmp_path / name).write_text(source)
    graph = index_directory(tmp_path)
    assert ("entry", "helper", name, "exact") in _calls(graph)


@pytest.fixture
def js(tmp_path):
    pytest.importorskip("tree_sitter_javascript")
    return tmp_path


def test_a_call_is_never_linked_to_another_language(js):
    # MAST's JavaScript called `api.get()`; it was linked to a Python `get`.
    (js / "users.py").write_text("def get(name):\n    return name\n\n\ndef rare_name():\n    return 1\n")
    # z_app.js is parsed after users.py, so the Python functions are known.
    (js / "z_app.js").write_text("function load() { api.get('x'); rare_name(); }\n")
    assert _calls(index_directory(js)) == set()


def test_a_call_to_a_file_parsed_later_is_linked(js):
    # The files are parsed in name order: a.js before z.js.
    (js / "a.js").write_text("function first() { return later(); }\n")
    (js / "z.js").write_text("function later() { return 1; }\n")
    assert _calls(index_directory(js)) == {("first", "later", "z.js", "inferred")}


def test_javascript_and_typescript_call_each_other(js):
    pytest.importorskip("tree_sitter_typescript")
    (js / "app.ts").write_text("function main(): number { return util(); }\n")
    (js / "util.js").write_text("function util() { return 1; }\n")
    assert _calls(index_directory(js)) == {("main", "util", "util.js", "inferred")}


def test_an_ambiguous_name_in_other_files_is_not_linked(js):
    (js / "a.js").write_text("function save() { return 1; }\n")
    (js / "b.js").write_text("function save() { return 2; }\n")
    (js / "main.js").write_text("function main() { return save(); }\n")
    assert _calls(index_directory(js)) == set()


def test_a_recursive_call_is_not_linked_to_another_file(js):
    (js / "other.js").write_text("function visit() { return 1; }\n")
    (js / "tree.js").write_text("function visit(n) { return n ? visit(n.next) : 0; }\n")
    assert _calls(index_directory(js)) == set()


def test_a_bare_call_is_exact_whatever_calls_came_before_it(js):
    for order in ("o.helper(); helper();", "helper(); o.helper();"):
        (js / "main.js").write_text(
            "function helper() { return 1; }\nfunction main(o) { " + order + " }\n")
        assert _calls(index_directory(js)) == {("main", "helper", "main.js", "exact")}, order


def test_the_own_file_wins_over_other_files(js):
    (js / "a.js").write_text("function save() { return 1; }\n")
    (js / "main.js").write_text("function save() { return 2; }\nfunction main() { return save(); }\n")
    assert _calls(index_directory(js)) == {("main", "save", "main.js", "exact")}


def test_a_method_call_with_a_common_name_is_not_linked_to_another_file(js):
    (js / "store.js").write_text("class Store { get(k) { return k; } refreshAll() { return 1; } }\n")
    (js / "main.js").write_text("function main(m) { m.get('x'); m.refreshAll(); }\n")
    assert _calls(index_directory(js)) == {("main", "refreshAll", "store.js", "inferred")}


def test_production_code_is_not_linked_to_test_code(js):
    (js / "tests").mkdir()
    (js / "tests" / "helpers.test.js").write_text("function makeFixture() { return 1; }\n")
    (js / "app.js").write_text("function main() { return makeFixture(); }\n")
    (js / "tests" / "app.test.js").write_text("function testMain() { return makeFixture(); }\n")
    assert _calls(index_directory(js)) == {
        ("testMain", "makeFixture", "helpers.test.js", "inferred")}


def test_c_and_cpp_are_one_family(tmp_path):
    pytest.importorskip("tree_sitter_c")
    pytest.importorskip("tree_sitter_cpp")
    (tmp_path / "util.c").write_text("int util(void) { return 1; }\n")
    (tmp_path / "main.cpp").write_text("int main() { return util(); }\n")
    assert _calls(index_directory(tmp_path)) == {("main", "util", "util.c", "inferred")}


def test_reindexing_one_file_keeps_its_own_calls(js, tmp_path):
    from trailhead.services.indexing.sqlite_store import load_graph, persist_graph, reindex_file

    app = js / "app.js"
    app.write_text("function helper() { return 1; }\nfunction main() { return helper(); }\n")
    db = tmp_path / "db.sqlite"
    persist_graph(index_directory(js), db)
    app.write_text("function helper() { return 2; }\n\nfunction main() { return helper(); }\n")
    reindex_file(db, app, initialize_vector_extension=False)
    assert _calls(load_graph(db)) == {("main", "helper", "app.js", "exact")}
