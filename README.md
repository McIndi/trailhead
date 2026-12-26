# trailhead

Command-line code indexing and semantic search tool. It parses source files into a **property graph** (modules, classes, functions, and their relationships) stored in SQLite, generates text embeddings with sentence-transformers, and exposes everything through a CLI and HTTP API.

- Single CLI command: `th`
- Text embeddings powered by sentence-transformers (models cached locally)
- Polyglot code indexing via tree-sitter (Python built-in; 12 additional languages optional)
- Property graph persisted in a single SQLite file with optional vector search
- Warm-model FastAPI server keeps the embedding model loaded in memory
- Background file watcher incrementally re-indexes on change
- Interactive browser UI for querying and visualizing the code graph

## Documentation

Read the full documentation at **https://www.mcindi.com/trailhead/**.

## Requirements

- Python 3.10+

## Install

```bash
pip install trailhead
```

### PyTorch: CPU or GPU

Embeddings use sentence-transformers, which needs PyTorch. On Linux, `pip install trailhead` pulls the CUDA build of PyTorch with its NVIDIA libraries, several gigabytes. trailhead's embedding model runs well on a CPU, so unless you want GPU embeddings, install the CPU build of PyTorch first; it is a fraction of the size:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install trailhead
```

With uv: `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`, then install trailhead. On Windows and macOS the default PyTorch wheels have no CUDA libraries, so this step isn't needed there.

### Language support

Python is supported out of the box. Additional languages are installed as optional extras. Only the packages you install will be active; missing ones are silently skipped at startup.

Install individual languages:

```bash
pip install "trailhead[javascript]"
pip install "trailhead[typescript]"
pip install "trailhead[rust]"
pip install "trailhead[go]"
pip install "trailhead[java]"
pip install "trailhead[csharp]"
pip install "trailhead[c]"
pip install "trailhead[cpp]"
pip install "trailhead[ruby]"
pip install "trailhead[php]"
pip install "trailhead[bash]"
pip install "trailhead[html]"
pip install "trailhead[ansible]"
```

Or install everything at once:

```bash
pip install "trailhead[all-languages]"
```

### Development install

To get the latest unreleased changes, install directly from the repository:

```bash
git clone https://github.com/McIndi/trailhead.git
cd trailhead
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

On Linux, install the CPU build of PyTorch first unless you want GPU embeddings (see [PyTorch: CPU or GPU](#pytorch-cpu-or-gpu)).

| Extra | Language | File extensions |
|-------|----------|-----------------|
| `python` *(built-in)* | Python | `.py` |
| `javascript` | JavaScript | `.js` `.mjs` `.cjs` |
| `typescript` | TypeScript / TSX | `.ts` `.tsx` |
| `rust` | Rust | `.rs` |
| `go` | Go | `.go` |
| `java` | Java | `.java` |
| `csharp` | C# | `.cs` |
| `c` | C | `.c` `.h` |
| `cpp` | C++ | `.cpp` `.cc` `.cxx` `.hpp` `.hxx` `.h++` |
| `ruby` | Ruby | `.rb` |
| `php` | PHP | `.php` |
| `bash` | Bash / Shell | `.sh` `.bash` |
| `html` | HTML | `.html` `.htm` |
| `ansible` | Ansible-shaped YAML | `.yml` `.yaml` |

Ansible only claims YAML files whose shape looks like Ansible: strong role paths under `roles/<name>/{tasks,handlers,defaults,vars,meta}/`, weak path hints under `group_vars/`, `host_vars/`, `tasks/`, or `handlers/`, then Tier 1 / Tier 2 sniffing for playbook or task markers. If a playbook is skipped, moving it under `roles/` or `tasks/` usually makes the path-shape check succeed immediately.

## Quick start

The typical workflow is: index your source tree once, then serve and query it.

```powershell
# 1. Index a project (writes .trailhead/db.sqlite by default)
th index . --sqlite-db ./.trailhead/graph.db --embed-model sentence-transformers/all-MiniLM-L6-v2

# 2. Start the server (watches for changes, keeps embeddings warm)
th serve . --sqlite-db ./.trailhead/graph.db --model sentence-transformers/all-MiniLM-L6-v2

# 3. Open the browser UI
start http://localhost:8000

# 4. Or query from the CLI or another terminal
th query similar "HTTP route registration"
curl "http://localhost:8000/api/query/similar?text=HTTP+route+registration"
```

The server re-indexes changed files automatically in the background. You do not need to re-run `th index` while the server is running.

## Usage

### embed

Generate an embedding for a piece of text:

```powershell
th embed "A short sentence to embed"
th embed "A short sentence to embed" --model sentence-transformers/all-mpnet-base-v2
```

The command prints the embedding as a JSON array of floats.

Optional cache override:

```powershell
$env:TRAILHEAD_CACHE_DIR = "C:\models\cache"
th embed "A short sentence to embed"
th embed "A short sentence to embed" --cache-dir "C:\another\cache"
```

### index

Index a directory of source files. The graph is persisted to `.trailhead/db.sqlite` by default (smart sync: full build on first run, incremental on subsequent runs):

```powershell
th index .
```

Use `--in-memory` to build the graph without writing to disk and print a summary:

```powershell
th index . --in-memory
th index . --in-memory --output json
```

Preview which files would be indexed without parsing or writing any SQLite state:

```powershell
th index . --dry-run
th index . --dry-run --output json
```

Watch for file changes and reindex incrementally (Ctrl-C to stop):

```powershell
th index . --watch
th index . --sqlite-db ./.trailhead/graph.db --embed-model sentence-transformers/all-MiniLM-L6-v2 --watch
```

Incremental reindexing updates the changed file in place. For languages that add cross-file edges during a finalize pass, such as Ansible, edges that depend on another file can disappear until the next full `th index` rebuild.

Use a custom database path or add embeddings:

```powershell
th index . --sqlite-db ./.trailhead/graph.db
th index . --sqlite-db ./.trailhead/graph.db --embed-model sentence-transformers/all-MiniLM-L6-v2
th index . --sqlite-db ./.trailhead/graph.db --embed-model sentence-transformers/all-MiniLM-L6-v2 --embed-cache-dir C:\models\cache
```

Each module, class and function is embedded from its name (also split into words: `getNormalBackup` → "get normal backup"), a short location, the first paragraph of its docstring and, for functions, its source without the docstring, up to about 1,000 characters. So `th query similar "fork the process into the background"` can find a function by what it does, not only by its name. Indexes whose embeddings were built from an older version of this text are re-embedded in full the next time `th index` or `th serve` runs with a model.

When `sqlite-vector` can be loaded, trailhead also initializes vector search for the `vertex_embeddings.embedding` column. If extension loading is unavailable on your platform build, embeddings are still stored as Float32 BLOBs in SQLite.

Source discovery respects `.gitignore` and `.trailheadignore` in the indexed directory. Both use gitignore-style patterns, and `.trailheadignore` is applied after `.gitignore` so Trailhead-specific rules take precedence. If you change either ignore file, delete `.trailhead/db.sqlite` and run `th index` again to rebuild the index with the new rules.

`th index --dry-run --output json` returns a file-preview payload with this schema:

```json
{
  "root": "C:/path/to/project",
  "count": 2,
  "files": ["src/app.py", "src/lib/util.py"]
}
```

### serve

Run the warm-model API server with a background indexer. The server watches the source tree, keeps the SQLite graph fresh, and reuses the loaded embedding model across index updates. The database defaults to `.trailhead/db.sqlite` under the watched directory:

```powershell
th serve .
th serve . --model sentence-transformers/all-MiniLM-L6-v2
th serve . --sqlite-db ./.trailhead/graph.db --model sentence-transformers/all-MiniLM-L6-v2
```

The browser UI is available at `http://localhost:8000` once the server starts.

### query

Run a read-only SQL query against the SQLite database (defaults to `./.trailhead/db.sqlite`):

```powershell
th query sql --sql "SELECT label, COUNT(*) AS n FROM vertices GROUP BY label ORDER BY label"
th query sql --sqlite-db ./.trailhead/graph.db --sql "SELECT label, COUNT(*) AS n FROM vertices GROUP BY label ORDER BY label"
```

Run a semantic similarity query against stored vertex embeddings:

```powershell
th query similar "find sqlite vector initialization code"
th query similar "find sqlite vector initialization code" --sqlite-db ./.trailhead/graph.db
th query similar "graph persistence" --sqlite-db ./.trailhead/graph.db --label function -k 5 --output json
```

List and run the built-in query templates (see [Built-in query templates](#built-in-query-templates)):

```powershell
th query templates
th query template function_complexity --limit 20
th query template coverage_risk_hotspots --columns name,path,line,complexity,coverage_pct,risk
th query template uncovered_functions --output json
```

Table output leaves out the long `source` and `docstring` columns unless you name them with `--columns`.

### impact

Show what depends on a function: every caller, direct or not (through `calls` and `references` edges), and the test functions among them. With coverage imported, it also shows the function's measured coverage.

```powershell
th impact send_request
th impact claim --path jobs/queue --depth 2
th impact Store.save --output json
```

Use `Class.method` to pick a method of one class, and `--path` when several files define the same name.

### review

Review a change before you merge it: the functions it touches, each one's callers, the tests that reach it and its coverage, and the test files to run. It compares the working tree, including uncommitted and untracked files, with the merge base of `--base`.

```powershell
th index .                                   # so line numbers match the working tree
th coverage import coverage.json             # optional: measured coverage instead of the call graph
th review --base main
th review --base origin/main --output markdown   # paste into a pull request
pytest $(th review --tests-only)             # run only the tests that reach the change
```

A changed function is flagged "not covered" when imported coverage says its body never ran. Without coverage, it is flagged "no test found" when no test reaches it through the call graph. Calls the graph can't follow, such as dynamic dispatch and `getattr`, are missed. `th review` warns when a changed file was modified after it was last indexed.

### churn

Import change history from git, so the hotspot templates can rank code that is both complex and changed often. That's where defects tend to concentrate.

```powershell
th churn import                        # the last 12 months
th churn import --since "2 years ago"
th churn import --since ""             # all history
th query template file_hotspots --limit 20
th query template function_hotspots --limit 20
```

It reads `git log --numstat` once and stores, per file, the commits that touched it, the lines added and deleted, the distinct authors and the last change. Merge commits are skipped, and renames are not followed. Commits that touch more than `--max-files` files (default 100), such as a license header or formatter sweep, are skipped because they would make every file look equally changed. Churn is per file; `function_hotspots` gives each function its file's commit count.

### coverage

Import a test coverage report so queries can use measured coverage. The format is detected from the content: coverage.py JSON (`coverage json`), LCOV (`lcov.info`), or Cobertura XML (`coverage xml`, Jest, coverlet, gocover-cobertura and others).

```powershell
coverage run -m pytest
coverage json                      # writes coverage.json
th index .
th coverage import coverage.json
th query template coverage_risk_hotspots --limit 25
```

Relative paths in the report are resolved against the directory that holds the report; pass `--root` when the tests ran somewhere else. If none of the report's files are in the index, nothing is imported and the stored coverage is kept.

Coverage is stored per file and line, so it survives re-indexing. Import again after each test run.

## HTTP API

When the server is running, the full API schema is available at:

```
http://localhost:8000/openapi.json
http://localhost:8000/docs
```

The schema documents every endpoint, parameter name, type, default, and constraint. **Check it first** before probing endpoints manually.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Browser UI |
| `GET` | `/api/health` | Server status and configuration |
| `POST` | `/api/embed` | Embed a single text string |
| `POST` | `/api/embed/batch` | Embed multiple texts |
| `POST` | `/api/query/sql` | Run a read-only SQL query |
| `GET` | `/api/query/templates` | List built-in query templates |
| `GET` | `/api/query/templates/{name}` | Get a template's SQL |
| `POST` | `/api/query/templates/{name}/run` | Run a template against the database |
| `GET` | `/api/query/similar` | Semantic similarity search (parameter: `text`, `k`) |
| `GET` | `/api/graph/vertices` | Search vertices by name, label, or path |
| `GET` | `/api/graph/traverse` | Traverse the graph from a vertex |

### SQL schema

The two core tables are:

**`vertices`** — one row per code symbol:

| Column | Type | Notes |
|--------|------|-------|
| `id` | TEXT | UUID, used for graph traversal |
| `label` | TEXT | `module`, `class`, `function`, `external` |
| `name` | TEXT | Symbol name |
| `path` | TEXT | Absolute file path |
| `line` | INTEGER | Line number (null for modules) |
| `complexity` | INTEGER | McCabe complexity (functions only) |
| `properties_json` | TEXT | JSON blob with `source`, `docstring`, and all other properties |

**`edges`** — relationships between vertices:

| Column | Type | Notes |
|--------|------|-------|
| `id` | TEXT | UUID |
| `label` | TEXT | `defines`, `has_method`, `imports`, `calls`, `references` |
| `out_v_id` | TEXT | Source vertex id |
| `in_v_id` | TEXT | Target vertex id |
| `properties_json` | TEXT | `{"resolution": "exact"}` or `{"resolution": "inferred"}` on `calls` edges and Python `references` edges (see below); `{}` otherwise |

Edge labels and their meaning:

| Label | Meaning |
|-------|---------|
| `defines` | Module → class or function it defines |
| `has_method` | Class → method |
| `imports` | Module → external symbol it imports |
| `calls` | Function → function it calls |
| `references` | Function, class or module → function it uses as a value (Python) |

For Python, `calls` edges are resolved the way Python resolves names: enclosing function scopes, then the module, then imports (absolute, relative, aliased, star imports and package re-exports); `self.`/`cls.` methods and `super()` through base classes; and `Class.method`. A call such as `mapping.get(...)` on a receiver whose type is unknown is linked only when exactly one method in the project has that name and the name is not a method of a builtin or common standard library type; production code is never linked to test code this way. Those edges have `{"resolution": "inferred"}`; all other Python call edges have `{"resolution": "exact"}`. Calls into builtins and third-party libraries get no edge.

The other languages link calls by name, after every file is parsed. A function in the caller's own file wins: a bare call (`helper()`) is linked to each function of that name in the file, `"exact"` when there is one; a call on a receiver or a path (`obj.save()`, `Foo::new()`) only when the file has exactly one. Otherwise a call is linked to another file only when exactly one function of that name exists in the same language family (JavaScript with TypeScript, C with C++, each other language alone), and these edges are `"inferred"`. A call on a receiver is not linked to another file when its name is a common method name (`get`, `push`, `ToString` and the like), production code is never linked to test code this way, and a call is never linked to another language.

Incremental re-indexing keeps the calls within the changed file; calls to and from other files come back on the next full `th index`.

`references` edges (Python) link a function, class or module to a function it uses as a value rather than calls: a callback (`register(handler)`, `Thread(target=self.run)`), a registry entry (`{"x": handler}`), a decorator, a module- or class-level call (`VALUE = build()`), a name in `__all__`, or a `"package.module:function"` string. They are resolved like calls but never inferred. A function named in a `"package.module:function"` value of the nearest `pyproject.toml` (entry points, plugin declarations) gets a `config_references` property listing that file. Python functions and classes also record `decorators` (the decorator expressions, in order), `end_line` and `body_line`; functions also record `body_hash`, a hash of the body that ignores comments, the docstring and whitespace (used by `duplicate_function_bodies`).

**Coverage** (filled by `th coverage import`):

| Table / view | Notes |
|--------------|-------|
| `line_coverage` | `path`, `line`, `hits`: one row per measurable line; `hits = 0` means it never ran |
| `coverage_files` | `path`: every file the report mentions, including files with no measurable lines |
| `file_churn` | `path`, `commits`, `added`, `deleted`, `authors`, `last_commit_at` (Unix seconds), filled by `th churn import` |
| `function_coverage` | View: each function and class with `statements`, `covered`, `coverage_pct` over its body (the lines after its `def`/`class` line, through `end_line`), and `measured` (0 when its file is not in the report). Nested definitions count toward the enclosing one. |

```sql
-- Complex functions that the tests barely run
SELECT name, path, line, complexity, coverage_pct
FROM function_coverage
WHERE label = 'function' AND measured = 1 AND coverage_pct < 50
ORDER BY complexity DESC;
```

`source` and `docstring` live inside `properties_json` rather than as top-level columns. To filter on them in SQL, use `json_extract`:

```sql
-- Functions whose source mentions "HTTPException"
SELECT name, path, line
FROM vertices
WHERE label = 'function'
  AND json_extract(properties_json, '$.source') LIKE '%HTTPException%'

-- Functions with a docstring
SELECT name, path
FROM vertices
WHERE label = 'function'
  AND json_extract(properties_json, '$.docstring') IS NOT NULL
```

### HTTP query examples

```powershell
# Health check
curl http://localhost:8000/api/health

# Embed text
curl -X POST http://localhost:8000/api/embed \
  -H "Content-Type: application/json" \
  -d '{"text": "hello world"}'

# Semantic search — note the parameter is "k", not "limit"
curl "http://localhost:8000/api/query/similar?text=route+registration&k=5"

# Filter semantic search to functions only
curl "http://localhost:8000/api/query/similar?text=route+registration&k=5&label=function"

# SQL query
curl -X POST http://localhost:8000/api/query/sql \
  -H "Content-Type: application/json" \
  -d '{"sql": "SELECT label, COUNT(*) AS n FROM vertices GROUP BY label"}'

# Find a vertex by name, then get its id for traversal
curl "http://localhost:8000/api/graph/vertices?name=ui_dashboard&label=function"

# Traverse outward along call edges only (shows what a function calls)
curl "http://localhost:8000/api/graph/traverse?vertex_id=<id>&direction=out&depth=2&edge_labels=calls"

# Traverse inward along call edges only (shows what calls a function)
curl "http://localhost:8000/api/graph/traverse?vertex_id=<id>&direction=in&depth=2&edge_labels=calls"

# Run a built-in query template
curl http://localhost:8000/api/query/templates
curl -X POST http://localhost:8000/api/query/templates/function_complexity/run
```

### Built-in query templates

Templates are pre-built SQL queries runnable without writing any SQL. Categories:

| Category | Templates |
|----------|-----------|
| `quality` | `function_complexity`, `missing_docstrings`, `undocumented_public_api`, `todo_fixme_inventory` |
| `testing` | `symbols_not_represented_by_tests`, `test_coverage_ratio_by_file`, `largest_untested_symbols` (reached from a test through the call graph; no measurement) |
| `coverage` | `coverage_risk_hotspots`, `uncovered_functions`, `coverage_by_file`, `unmeasured_files` (measured; need `th coverage import`) |
| `architecture` | `duplicate_symbol_names`, `dependency_hotspots`, `external_dependency_pressure`, `entry_points`, `possibly_dead_functions` |
| `calls` | `most_called_functions`, `call_graph_hubs` |
| `refactoring` | `duplicate_function_bodies`, `oversized_functions`, `module_call_cycles`, `module_cycle_links` |
| `history` | `file_hotspots`, `function_hotspots` (need `th churn import`) |
| `data_health` | `missing_source_for_functions`, `orphan_edges` |

### Typical workflow for code exploration

1. **Find a starting point** — use semantic search or `/api/graph/vertices?name=...` to locate a vertex and grab its `id`.
2. **Understand its call chain** — traverse outward with `edge_labels=calls` to see what it calls; inward to see its callers.
3. **Understand its structure** — traverse with `edge_labels=defines,has_method` to see what a module or class contains.
4. **Run quality checks** — use the built-in templates for complexity, missing docs, or dependency hotspots without writing SQL; import coverage to rank risky, untested code.
5. **Ad-hoc queries** — use `/api/query/sql` with `json_extract` to filter on source content, docstrings, or any property.

## Licences and SBOM

Trailhead is MIT licensed. The wheel bundles no third-party code. The
dependencies that pip installs are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). CI checks every installed
package against a licence allow list on each pull request, and each GitHub
release carries a CycloneDX SBOM. See [sbom/README.md](sbom/README.md).

## Tests

```powershell
pytest
```

## Project Layout

```text
.
|-- pyproject.toml
|-- README.md
|-- src/
|   `-- trailhead/
|       |-- __init__.py
|       |-- __main__.py
|       |-- cli/
|       |   |-- __init__.py
|       |   |-- __main__.py
|       |   |-- app.py
|       |   `-- commands/
|       |       |-- __init__.py
|       |       |-- embed.py
|       |       |-- index.py
|       |       |-- query.py
|       |       `-- serve.py
|       |-- server/
|       |   |-- __init__.py
|       |   |-- __main__.py
|       |   |-- app.py
|       |   `-- templates/
|       |       `-- query_ui.html
|       `-- services/
|           |-- config/
|           |   `-- cache.py
|           |-- indexing/
|           |   |-- __init__.py
|           |   |-- graph.py
|           |   |-- graph_query.py
|           |   |-- live_indexer.py
|           |   |-- parser.py          # re-exports parse_python_file (backwards compat)
|           |   |-- query.py
|           |   |-- sqlite_store.py
|           |   |-- walker.py
|           |   `-- adapters/          # language adapter registry
|           |       |-- __init__.py    # auto-registers available adapters
|           |       |-- base.py        # LanguageAdapter ABC + shared utilities
|           |       |-- registry.py    # extension → adapter map, parse_file()
|           |       |-- python.py      # Python (built-in)
|           |       |-- javascript.py  # JavaScript (optional)
|           |       |-- typescript.py  # TypeScript / TSX (optional)
|           |       |-- rust.py        # Rust (optional)
|           |       |-- go.py          # Go (optional)
|           |       |-- java.py        # Java (optional)
|           |       |-- csharp.py      # C# (optional)
|           |       |-- c.py           # C (optional)
|           |       |-- cpp.py         # C++ (optional)
|           |       |-- ruby.py        # Ruby (optional)
|           |       |-- php.py         # PHP (optional)
|           |       |-- bash.py        # Bash / Shell (optional)
|           |       `-- html.py        # HTML (optional)
|           `-- embeddings/
|               |-- generator.py
|               `-- model_store.py
`-- tests/
    |-- conftest.py
    |-- test_indexing.py
    |-- test_query.py
    |-- test_server.py
    `-- test_smoke.py
```

## Adding a custom language adapter

Any language with a tree-sitter Python binding can be supported in three steps:

```python
# 1. Create your adapter (e.g. my_adapters/kotlin.py)
from trailhead.services.indexing.adapters.base import LanguageAdapter, _node_text, _complexity
from trailhead.services.indexing.graph import PropertyGraph, Vertex
from pathlib import Path

class KotlinAdapter(LanguageAdapter):
    extensions = frozenset({".kt", ".kts"})

    @classmethod
    def is_available(cls) -> bool:
        try:
            import tree_sitter_kotlin  # noqa: F401
            return True
        except ImportError:
            return False

    def parse(self, path: Path, graph: PropertyGraph) -> Vertex:
        import tree_sitter_kotlin as tskotlin
        from tree_sitter import Language, Parser
        source = path.read_bytes()
        language = Language(tskotlin.language())
        parser = Parser(language)
        tree = parser.parse(source)
        module_v = graph.add_vertex("module", name=path.stem, path=str(path))
        # ... walk tree and add vertices/edges ...
        return module_v

    @classmethod
    def matches(cls, path: Path) -> bool:
        # Optional: decline files whose extension is shared with other formats.
        return True

    def finalize(self, graph: PropertyGraph) -> None:
        # Optional: resolve cross-file edges after all files have been parsed.
        return None

# 2. Register it at startup (e.g. in your app's __init__ or conftest)
from trailhead.services.indexing.adapters import register
register(KotlinAdapter())

# 3. Done — th index, serve, and query all pick it up automatically.
```

If your adapter shares an extension with other formats, override `matches()` to decide whether a given file really belongs to you. If you need cross-file relationships, override `finalize()` and resolve them after the full directory walk.

What each adapter should produce:

| Vertex label | Meaning | Required properties |
|---|---|---|
| `module` | one per source file | `name`, `path` |
| `class` | class / struct / interface / trait | `name`, `path`, `line` |
| `function` | function / method | `name`, `path`, `line`, `source`, `complexity` |
| `external` | imported module name | `name` |

Edges: `defines` (module→class, module→function), `has_method` (class→function), `imports` (module→external), `calls` (function→function).
