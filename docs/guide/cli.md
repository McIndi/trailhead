---
title: CLI
---

# CLI

## embed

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

## index

Index a directory of source files. The graph is persisted to
`.trailhead/db.sqlite` by default (smart sync: full build on first run,
incremental on subsequent runs):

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

Incremental reindexing updates the changed file in place. For languages that
add cross-file edges during a finalize pass, such as Ansible, edges that
depend on another file can disappear until the next full `th index` rebuild.

Use a custom database path or add embeddings:

```powershell
th index . --sqlite-db ./.trailhead/graph.db
th index . --sqlite-db ./.trailhead/graph.db --embed-model sentence-transformers/all-MiniLM-L6-v2
th index . --sqlite-db ./.trailhead/graph.db --embed-model sentence-transformers/all-MiniLM-L6-v2 --embed-cache-dir C:\models\cache
```

Each module, class and function is embedded from its name (also split into words: `getNormalBackup` → "get normal backup"), a short location, the first paragraph of its docstring and, for functions, its source without the docstring, up to about 1,000 characters. So `th query similar "fork the process into the background"` can find a function by what it does, not only by its name. Indexes whose embeddings were built from an older version of this text are re-embedded in full the next time `th index` or `th serve` runs with a model.

When `sqlite-vector` can be loaded, trailhead also initializes vector search
for the `vertex_embeddings.embedding` column. If extension loading is
unavailable on your platform build, embeddings are still stored as Float32
BLOBs in SQLite.

Source discovery respects `.gitignore` and `.trailheadignore` in the indexed
directory. Both use gitignore-style patterns, and `.trailheadignore` is
applied after `.gitignore` so Trailhead-specific rules take precedence. If
you change either ignore file, delete `.trailhead/db.sqlite` and run
`th index` again to rebuild the index with the new rules.

`th index --dry-run --output json` returns a file-preview payload with this schema:

```json
{
  "root": "C:/path/to/project",
  "count": 2,
  "files": ["src/app.py", "src/lib/util.py"]
}
```

## serve

Run the warm-model API server with a background indexer. The server watches
the source tree, keeps the SQLite graph fresh, and reuses the loaded
embedding model across index updates. The database defaults to
`.trailhead/db.sqlite` under the watched directory:

```powershell
th serve .
th serve . --model sentence-transformers/all-MiniLM-L6-v2
th serve . --sqlite-db ./.trailhead/graph.db --model sentence-transformers/all-MiniLM-L6-v2
```

The browser UI is available at `http://localhost:8000` once the server starts.

## query

Run a read-only SQL query against the SQLite database (defaults to
`./.trailhead/db.sqlite`):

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

List and run the built-in query templates (see [Built-in query templates](http-api.md#built-in-query-templates)):

```powershell
th query templates
th query template function_complexity --limit 20
th query template coverage_risk_hotspots --columns name,path,line,complexity,coverage_pct,risk
th query template uncovered_functions --output json
```

Table output leaves out the long `source` and `docstring` columns unless you name them with `--columns`.

## impact

Show what depends on a function: every caller, direct or not (through `calls` and `references` edges), and the test functions among them. With coverage imported, it also shows the function's measured coverage.

```powershell
th impact send_request
th impact claim --path jobs/queue --depth 2
th impact Store.save --output json
```

Use `Class.method` to pick a method of one class, and `--path` when several files define the same name.

## review

Review a change before you merge it: the functions it touches, each one's callers, the tests that reach it and its coverage, and the test files to run. It compares the working tree, including uncommitted and untracked files, with the merge base of `--base`.

```powershell
th index .                                   # so line numbers match the working tree
th coverage import coverage.json             # optional: measured coverage instead of the call graph
th review --base main
th review --base origin/main --output markdown   # paste into a pull request
pytest $(th review --tests-only)             # run only the tests that reach the change
```

A changed function is flagged "not covered" when imported coverage says its body never ran. Without coverage, it is flagged "no test found" when no test reaches it through the call graph. Calls the graph can't follow, such as dynamic dispatch and `getattr`, are missed. `th review` warns when a changed file was modified after it was last indexed.

## churn

Import change history from git, so the hotspot templates can rank code that is both complex and changed often. That's where defects tend to concentrate.

```powershell
th churn import                        # the last 12 months
th churn import --since "2 years ago"
th churn import --since ""             # all history
th query template file_hotspots --limit 20
th query template function_hotspots --limit 20
```

It reads `git log --numstat` once and stores, per file, the commits that touched it, the lines added and deleted, the distinct authors and the last change. Merge commits are skipped, and renames are not followed. Commits that touch more than `--max-files` files (default 100), such as a license header or formatter sweep, are skipped because they would make every file look equally changed. Churn is per file; `function_hotspots` gives each function its file's commit count.

## coverage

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

## Tests

```powershell
pytest
```
