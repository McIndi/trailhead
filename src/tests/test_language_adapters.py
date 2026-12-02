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
