"""SQLite persistence helpers for PropertyGraph.

This module lets trailhead behave like a single-file database workflow:
index in memory, then save/load the graph from one sqlite file on disk.
"""
from __future__ import annotations

import ast
import importlib.resources
import json
import re
import sqlite3
import struct
import textwrap
from pathlib import Path

from trailhead.services.embeddings import generate_embeddings
from trailhead.services.indexing.adapters import finalize_file, has_adapter, parse_file
from trailhead.services.indexing.discovery import discover_source_files
from trailhead.services.indexing.graph import PropertyGraph
from trailhead.services.indexing.graph import Vertex

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vertices (
  id TEXT PRIMARY KEY,
  label TEXT NOT NULL,
  properties_json TEXT NOT NULL,
  name TEXT GENERATED ALWAYS AS (json_extract(properties_json, '$.name')) VIRTUAL,
  path TEXT GENERATED ALWAYS AS (COALESCE(json_extract(properties_json, '$.path'), '')) VIRTUAL,
  line INTEGER GENERATED ALWAYS AS (json_extract(properties_json, '$.line')) VIRTUAL,
  complexity INTEGER GENERATED ALWAYS AS (json_extract(properties_json, '$.complexity')) VIRTUAL
);

CREATE TABLE IF NOT EXISTS edges (
  id TEXT PRIMARY KEY,
  label TEXT NOT NULL,
  out_v_id TEXT NOT NULL,
  in_v_id TEXT NOT NULL,
  properties_json TEXT NOT NULL,
  FOREIGN KEY(out_v_id) REFERENCES vertices(id) ON DELETE CASCADE,
  FOREIGN KEY(in_v_id) REFERENCES vertices(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS vertex_embeddings (
  vertex_id TEXT PRIMARY KEY,
  model_name TEXT NOT NULL,
  source_text TEXT NOT NULL,
  dimension INTEGER NOT NULL,
  embedding BLOB NOT NULL,
  FOREIGN KEY(vertex_id) REFERENCES vertices(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS indexed_files (
  path TEXT PRIMARY KEY,
  mtime_ns INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_vertices_label ON vertices(label);
CREATE INDEX IF NOT EXISTS idx_vertices_label_name ON vertices(label, name);
CREATE INDEX IF NOT EXISTS idx_vertices_name ON vertices(name);
CREATE INDEX IF NOT EXISTS idx_vertices_path ON vertices(path);
CREATE INDEX IF NOT EXISTS idx_edges_label ON edges(label);
CREATE INDEX IF NOT EXISTS idx_edges_out_v ON edges(out_v_id);
CREATE INDEX IF NOT EXISTS idx_edges_in_v ON edges(in_v_id);
CREATE INDEX IF NOT EXISTS idx_vertex_embeddings_model ON vertex_embeddings(model_name);
CREATE INDEX IF NOT EXISTS idx_indexed_files_mtime ON indexed_files(mtime_ns);

-- Measured test coverage, one row per measurable line (see
-- trailhead.services.indexing.coverage).  Keyed by path and line so it
-- survives re-indexing; hits = 0 means the line was never executed.
CREATE TABLE IF NOT EXISTS line_coverage (
  path TEXT NOT NULL,
  line INTEGER NOT NULL,
  hits INTEGER NOT NULL,
  PRIMARY KEY (path, line)
) WITHOUT ROWID;

-- Every file the coverage report mentions, including files with no
-- measurable lines (an empty __init__.py, for example).
CREATE TABLE IF NOT EXISTS coverage_files (
  path TEXT PRIMARY KEY
) WITHOUT ROWID;

-- Change history per file from git (see trailhead.services.indexing.churn):
-- commits that touched it, lines added and deleted, distinct authors, and
-- the time of its last commit (Unix seconds).
CREATE TABLE IF NOT EXISTS file_churn (
  path TEXT PRIMARY KEY,
  commits INTEGER NOT NULL,
  added INTEGER NOT NULL,
  deleted INTEGER NOT NULL,
  authors INTEGER NOT NULL,
  last_commit_at INTEGER NOT NULL
) WITHOUT ROWID;

-- Coverage of each function and class from body_line through end_line.
-- Adapters set body_line where the first line must not count: in Python
-- the def/class line runs when the module is imported, so it would make
-- every function look partly covered.  Without body_line (other
-- languages) the range starts at the first line, which may be the only
-- executable one (``const f = x => x + 1``).  Nested definitions count
-- toward their enclosing one.  measured = 0 means the file is not in the
-- coverage report at all; coverage_pct is NULL when the range has no
-- measurable lines.  Recreated on every schema run so it always matches
-- this code.
DROP VIEW IF EXISTS function_coverage;
CREATE VIEW function_coverage AS
SELECT
  r.vertex_id, r.label, r.name, r.path, r.line, r.end_line, r.complexity,
  r.measured, r.statements, r.covered,
  CASE WHEN r.statements > 0
       THEN ROUND(100.0 * r.covered / r.statements, 1) END AS coverage_pct
FROM (
  SELECT
    f.*,
    EXISTS (SELECT 1 FROM coverage_files c WHERE c.path = f.path) AS measured,
    (SELECT COUNT(*) FROM line_coverage c
      WHERE c.path = f.path AND c.line BETWEEN f.body_line AND f.end_line) AS statements,
    (SELECT COUNT(*) FROM line_coverage c
      WHERE c.path = f.path AND c.line BETWEEN f.body_line AND f.end_line AND c.hits > 0) AS covered
  FROM (
    SELECT
      v.id AS vertex_id, v.label, v.name, v.path, v.line, v.complexity,
      COALESCE(json_extract(v.properties_json, '$.body_line'), v.line) AS body_line,
      COALESCE(
        json_extract(v.properties_json, '$.end_line'),
        v.line + LENGTH(COALESCE(json_extract(v.properties_json, '$.source'), ''))
               - LENGTH(REPLACE(COALESCE(json_extract(v.properties_json, '$.source'), ''), CHAR(10), ''))
      ) AS end_line
    FROM vertices v
    WHERE v.label IN ('function', 'class') AND v.line IS NOT NULL
  ) f
) r;
"""

# Applied once to databases created before generated columns were added.
_MIGRATION_SQL = [
    "ALTER TABLE vertices ADD COLUMN name TEXT GENERATED ALWAYS AS (json_extract(properties_json, '$.name')) VIRTUAL",
    "ALTER TABLE vertices ADD COLUMN path TEXT GENERATED ALWAYS AS (COALESCE(json_extract(properties_json, '$.path'), '')) VIRTUAL",
    "ALTER TABLE vertices ADD COLUMN line INTEGER GENERATED ALWAYS AS (json_extract(properties_json, '$.line')) VIRTUAL",
    "ALTER TABLE vertices ADD COLUMN complexity INTEGER GENERATED ALWAYS AS (json_extract(properties_json, '$.complexity')) VIRTUAL",
    "CREATE INDEX IF NOT EXISTS idx_vertices_label_name ON vertices(label, name)",
    "CREATE INDEX IF NOT EXISTS idx_vertices_name ON vertices(name)",
    "CREATE INDEX IF NOT EXISTS idx_vertices_path ON vertices(path)",
]


def _run_migrations(conn: sqlite3.Connection) -> None:
    """Apply schema migrations that cannot be expressed in CREATE TABLE IF NOT EXISTS."""
    for sql in _MIGRATION_SQL:
        try:
            conn.execute(sql)
        except sqlite3.OperationalError:
            pass  # column/index already exists

_META_EMBEDDING_MODEL = "embedding_model"
_META_EMBEDDING_TEXT_VERSION = "embedding_text_version"

SUPPORTED_VECTOR_VERTEX_LABELS: frozenset[str] = frozenset(
    {"module", "class", "function", "external"}
)


def get_index_model(db_path: Path) -> str | None:
    """Return the embedding model name recorded in the index, or None if not set."""
    if not db_path.exists():
        return None
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (_META_EMBEDDING_MODEL,)
        ).fetchone()
    return str(row[0]) if row else None


def _set_index_model(conn: sqlite3.Connection, model_name: str) -> None:
    conn.executemany(
        "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
        [(_META_EMBEDDING_MODEL, model_name),
         (_META_EMBEDDING_TEXT_VERSION, EMBEDDING_TEXT_VERSION)],
    )


def embeddings_need_rebuild(db_path: Path) -> bool:
    """True when the index holds embeddings built from another version of
    the embedding text (indexes from before versioning count as version 1)."""
    if not db_path.exists():
        return False
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)
        if conn.execute("SELECT 1 FROM vertex_embeddings LIMIT 1").fetchone() is None:
            return False
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (_META_EMBEDDING_TEXT_VERSION,)
        ).fetchone()
    return (row[0] if row else "1") != EMBEDDING_TEXT_VERSION


def persist_graph(
    graph: PropertyGraph,
    db_path: Path,
    *,
    append: bool = False,
) -> tuple[int, int]:
    """Persist *graph* to *db_path*.

    Returns a tuple: (vertex_count_written, edge_count_written).

    If append is False (default), existing rows in the graph tables are removed
    before writing, which makes each indexing run replace prior contents.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)

        if not append:
            conn.execute("DELETE FROM edges")
            conn.execute("DELETE FROM vertices")

        conn.executemany(
            "INSERT OR REPLACE INTO vertices(id, label, properties_json) VALUES (?, ?, ?)",
            [
                (v.id, v.label, json.dumps(_persistable_properties(v.properties), sort_keys=True))
                for v in graph.vertices()
            ],
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO edges(id, label, out_v_id, in_v_id, properties_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    e.id,
                    e.label,
                    e.out_v.id,
                    e.in_v.id,
                    json.dumps(e.properties, sort_keys=True),
                )
                for e in graph.edges()
            ],
        )

        vertex_count = conn.execute("SELECT COUNT(*) FROM vertices").fetchone()[0]
        edge_count = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

    return int(vertex_count), int(edge_count)


def persist_vertex_embeddings(
    graph: PropertyGraph,
    db_path: Path,
    *,
    model_name: str,
    cache_folder: str | None = None,
    append: bool = False,
    initialize_vector_extension: bool = True,
) -> tuple[int, int, bool]:
    """Persist vertex embeddings into the same SQLite file as the graph.

    Returns (embedding_row_count, vector_dimension, vector_extension_ready).
    """
    vertices = [
        vertex
        for vertex in graph.vertices()
        if vertex.label in SUPPORTED_VECTOR_VERTEX_LABELS
    ]

    if not vertices:
        return 0, 0, False

    texts = [_vertex_text(vertex) for vertex in vertices]
    embeddings = generate_embeddings(texts, model_name=model_name, cache_folder=cache_folder)
    dimension = len(embeddings[0]) if embeddings else 0

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)

        if not append:
            conn.execute("DELETE FROM vertex_embeddings")

        conn.executemany(
            """
            INSERT OR REPLACE INTO vertex_embeddings(
                vertex_id, model_name, source_text, dimension, embedding
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    vertices[index].id,
                    model_name,
                    texts[index],
                    len(embeddings[index]),
                    vector_to_blob(embeddings[index]),
                )
                for index in range(len(vertices))
            ],
        )

        _set_index_model(conn, model_name)

        extension_ready = False
        if initialize_vector_extension and dimension > 0:
            extension_ready = _try_initialize_sqlite_vector(conn, dimension)

        row_count = conn.execute("SELECT COUNT(*) FROM vertex_embeddings").fetchone()[0]

    return int(row_count), int(dimension), extension_ready


def load_graph(db_path: Path) -> PropertyGraph:
    """Load a PropertyGraph from a SQLite file."""
    graph = PropertyGraph()

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)

        vertex_rows = conn.execute(
            "SELECT id, label, properties_json FROM vertices"
        ).fetchall()
        vertices_by_id: dict[str, object] = {}

        for vertex_id, label, properties_json in vertex_rows:
            vertex = graph.add_vertex(
                label,
                vertex_id=str(vertex_id),
                **json.loads(properties_json),
            )
            vertices_by_id[str(vertex_id)] = vertex

        edge_rows = conn.execute(
            "SELECT id, label, out_v_id, in_v_id, properties_json FROM edges"
        ).fetchall()
        for edge_id, label, out_v_id, in_v_id, properties_json in edge_rows:
            out_v = vertices_by_id.get(str(out_v_id))
            in_v = vertices_by_id.get(str(in_v_id))
            if out_v is None or in_v is None:
                continue
            graph.add_edge(
                str(label),
                out_v,
                in_v,
                edge_id=str(edge_id),
                **json.loads(properties_json),
            )

    return graph


def persist_indexed_files(root: Path, db_path: Path, *, append: bool = False) -> int:
    """Persist a snapshot of indexed source file mtimes for *root*."""
    files = discover_source_files(root)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)
        if not append:
            conn.execute("DELETE FROM indexed_files")

        conn.executemany(
            "INSERT OR REPLACE INTO indexed_files(path, mtime_ns) VALUES (?, ?)",
            [(str(path), path.stat().st_mtime_ns) for path in files],
        )

        count = conn.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[0]

    return int(count)


def get_indexed_files(db_path: Path) -> dict[str, int]:
    """Return the currently recorded file index state keyed by absolute path."""
    if not db_path.exists():
        return {}

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)
        rows = conn.execute("SELECT path, mtime_ns FROM indexed_files").fetchall()

    return {str(path): int(mtime_ns) for path, mtime_ns in rows}


def reindex_file(
    db_path: Path,
    path: Path,
    *,
    model_name: str | None = None,
    cache_folder: str | None = None,
    initialize_vector_extension: bool = True,
) -> tuple[int, int]:
    """Incrementally replace the indexed contents for a single file path."""
    resolved_path = path.resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)

        _delete_vertices_for_path(conn, str(resolved_path))

        embedding_candidates: list[tuple[str, str, str]] = []
        if resolved_path.exists() and resolved_path.is_file() and has_adapter(resolved_path):
            graph = PropertyGraph()
            parse_file(resolved_path, graph)
            finalize_file(graph)
            embedding_candidates = _upsert_graph_slice(conn, graph)
            conn.execute(
                "INSERT OR REPLACE INTO indexed_files(path, mtime_ns) VALUES (?, ?)",
                (str(resolved_path), resolved_path.stat().st_mtime_ns),
            )
        else:
            conn.execute("DELETE FROM indexed_files WHERE path = ?", (str(resolved_path),))

        _delete_orphan_external_vertices(conn)

        embedding_rows = _persist_embedding_candidates(
            conn,
            embedding_candidates,
            model_name=model_name,
            cache_folder=cache_folder,
            initialize_vector_extension=initialize_vector_extension,
        )

        vertex_count = conn.execute(
            "SELECT COUNT(*) FROM vertices WHERE path = ?",
            (str(resolved_path),),
        ).fetchone()[0]

    return int(vertex_count), int(embedding_rows)


# The text each vertex is embedded from.  Bump EMBEDDING_TEXT_VERSION when
# _vertex_text changes: indexes embedded from another version are
# re-embedded in full (see LiveIndexer.synchronize), never mixed.
EMBEDDING_TEXT_VERSION = "2"
_MAX_EMBEDDING_TEXT = 1000


def _without_docstring(source: str) -> str:
    """A Python function's source without its docstring statement.

    Only the leading string statement of the function's body is removed
    (any quoting style); other string literals, such as a triple-quoted SQL
    query, stay.  Source that doesn't parse, or a docstring sharing a line
    with the ``def`` or with the next statement, is returned unchanged.
    """
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return source
    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return source
    func = tree.body[0]
    first = func.body[0] if func.body else None
    if not (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)):
        return source
    if first.lineno == func.lineno or first.end_lineno is None:
        return source
    if len(func.body) > 1 and func.body[1].lineno == first.end_lineno:
        return source  # '"Doc."; return x': code shares the docstring's line
    lines = source.splitlines(keepends=True)
    return "".join(lines[: first.lineno - 1] + lines[first.end_lineno:])


def _words(name: str) -> str:
    """``get_normal_backup`` and ``getNormalBackup`` → ``get normal backup``."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ")
    return " ".join(spaced.lower().split())


def _short_location(path: str) -> str:
    """The last three parts of a path, without the root or drive."""
    p = Path(path)
    parts = [part for part in p.parts if part != p.anchor]
    return "/".join(parts[-3:])


def _vertex_text(vertex: Vertex) -> str:
    """What the vertex does, in words: name, location, docstring and code.

    Version 1 embedded only ``label name path:line``, so semantic search
    matched names.  This also includes the first paragraph of the docstring
    and, for functions, the source without its docstring, so a query can
    match what the code does.  Capped at about what the default model reads.
    """
    props = vertex.properties
    name = str(props.get("name", ""))
    if vertex.label == "external":
        return f"external module {name}"
    words = _words(name)
    lines = [f"{vertex.label} {name}" + (f" ({words})" if words and words != name.lower() else "")]
    path = str(props.get("path", ""))
    if path:
        lines.append(f"in {_short_location(path)}")
    docstring = props.get("docstring")
    if isinstance(docstring, str) and docstring.strip():
        first = docstring.strip().split("\n\n", 1)[0]
        lines.append(" ".join(first.split())[:400])
    source = props.get("source")
    if vertex.label == "function" and isinstance(source, str) and source.strip():
        code = _without_docstring(source) if docstring and path.endswith(".py") else source
        lines.append(" ".join(code.split()))
    return "\n".join(lines)[:_MAX_EMBEDDING_TEXT]


def vector_to_blob(values: list[float]) -> bytes:
    if not values:
        return b""
    return struct.pack(f"<{len(values)}f", *values)


def _delete_vertices_for_path(conn: sqlite3.Connection, path: str) -> None:
    conn.execute(
        """
        DELETE FROM vertices
        WHERE label IN ('module', 'class', 'function')
          AND json_extract(properties_json, '$.path') = ?
        """,
        (path,),
    )


def _delete_orphan_external_vertices(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        DELETE FROM vertices
        WHERE label = 'external'
          AND NOT EXISTS (SELECT 1 FROM edges WHERE out_v_id = vertices.id OR in_v_id = vertices.id)
        """
    )


def _upsert_graph_slice(
    conn: sqlite3.Connection,
    graph: PropertyGraph,
) -> list[tuple[str, str, str]]:
    vertex_id_map: dict[str, str] = {}
    embedding_candidates: list[tuple[str, str, str]] = []

    for vertex in graph.vertices():
        persisted_props = _persistable_properties(vertex.properties)
        properties_json = json.dumps(persisted_props, sort_keys=True)
        if vertex.label == "external":
            existing_row = conn.execute(
                """
                SELECT id FROM vertices
                WHERE label = 'external'
                  AND json_extract(properties_json, '$.name') = ?
                LIMIT 1
                """,
                (persisted_props.get("name"),),
            ).fetchone()
            if existing_row is not None:
                vertex_id_map[vertex.id] = str(existing_row[0])
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO vertices(id, label, properties_json) VALUES (?, ?, ?)",
                    (vertex.id, vertex.label, properties_json),
                )
                vertex_id_map[vertex.id] = vertex.id
        else:
            conn.execute(
                "INSERT OR REPLACE INTO vertices(id, label, properties_json) VALUES (?, ?, ?)",
                (vertex.id, vertex.label, properties_json),
            )
            vertex_id_map[vertex.id] = vertex.id

        embedding_candidates.append((vertex_id_map[vertex.id], vertex.label, _vertex_text(vertex)))

    conn.executemany(
        """
        INSERT OR REPLACE INTO edges(id, label, out_v_id, in_v_id, properties_json)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                edge.id,
                edge.label,
                vertex_id_map[edge.out_v.id],
                vertex_id_map[edge.in_v.id],
                json.dumps(edge.properties, sort_keys=True),
            )
            for edge in graph.edges()
        ],
    )

    return embedding_candidates


def _persistable_properties(properties: dict[str, object]) -> dict[str, object]:
    """Return vertex properties safe to persist.

    Keys prefixed with '_' are treated as adapter scratch state and excluded
    from persisted graph rows.
    """
    return {
        key: value
        for key, value in properties.items()
        if not key.startswith("_")
    }


def _persist_embedding_candidates(
    conn: sqlite3.Connection,
    embedding_candidates: list[tuple[str, str, str]],
    *,
    model_name: str | None,
    cache_folder: str | None,
    initialize_vector_extension: bool,
) -> int:
    if not model_name:
        return 0

    supported_candidates = [
        (vertex_id, label, text)
        for vertex_id, label, text in embedding_candidates
        if label in SUPPORTED_VECTOR_VERTEX_LABELS
    ]
    if not supported_candidates:
        return 0

    texts = [text for _, _, text in supported_candidates]
    embeddings = generate_embeddings(texts, model_name=model_name, cache_folder=cache_folder)
    if not embeddings:
        return 0

    conn.executemany(
        """
        INSERT OR REPLACE INTO vertex_embeddings(
            vertex_id, model_name, source_text, dimension, embedding
        ) VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                supported_candidates[index][0],
                model_name,
                supported_candidates[index][2],
                len(embeddings[index]),
                vector_to_blob(embeddings[index]),
            )
            for index in range(len(supported_candidates))
        ],
    )

    _set_index_model(conn, model_name)

    if initialize_vector_extension and embeddings:
        _try_initialize_sqlite_vector(conn, len(embeddings[0]))

    return len(supported_candidates)


def _try_initialize_sqlite_vector(conn: sqlite3.Connection, dimension: int) -> bool:
    if not _load_sqlite_vector_extension(conn):
        return False

    config = f"type=FLOAT32,dimension={dimension},distance=COSINE"
    try:
        conn.execute("SELECT vector_init('vertex_embeddings', 'embedding', ?)", (config,))
    except sqlite3.DatabaseError:
        return True
    return True


def _load_sqlite_vector_extension(conn: sqlite3.Connection) -> bool:
    try:
        ext_path = importlib.resources.files("sqlite_vector.binaries") / "vector"
    except (ModuleNotFoundError, FileNotFoundError):
        return False

    try:
        conn.enable_load_extension(True)
        conn.load_extension(str(ext_path))
        conn.enable_load_extension(False)
    except (AttributeError, sqlite3.DatabaseError, sqlite3.OperationalError):
        try:
            conn.enable_load_extension(False)
        except Exception:
            pass
        return False

    return True


def _try_load_sqlite_vector_extension(conn: sqlite3.Connection) -> bool:
    """Backward-compatible alias for older internal call sites."""
    return _load_sqlite_vector_extension(conn)
