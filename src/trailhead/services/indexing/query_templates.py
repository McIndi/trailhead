"""Reusable starter SQL query templates for common trailhead workflows."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QueryTemplate:
    name: str
    category: str
    title: str
    description: str
    sql: str


# NOTE: test representation is heuristic-based.
# A symbol is considered "represented by tests" if either:
# 1) a test file name appears to target the module (test_<module>.py or <module>_test.py), or
# 2) a test function source string references the symbol name.
# Paths that look like test code, for the templates.  Matches the
# directory names and file name patterns used by is_test_path() in the
# Python adapter.  Uses "!" as the LIKE escape so "_" is literal.
# The file-name checks use the base name only (SQLite has no basename():
# rtrim() strips the trailing non-slash characters, leaving the directory).
# Backslashes become slashes first so Windows paths split the same way.
_SLASHED = "replace(path, char(92), '/')"
_BASENAME = f"replace({_SLASHED}, rtrim({_SLASHED}, replace({_SLASHED}, '/', '')), '')"
_NOT_TEST_PATH = f"""
  AND replace(path, char(92), '/') NOT LIKE '%/tests/%'
  AND replace(path, char(92), '/') NOT LIKE '%/test/%'
  AND replace(path, char(92), '/') NOT LIKE '%/testing/%'
  AND replace(path, char(92), '/') NOT LIKE '%/testsuite/%'
  AND {_BASENAME} NOT LIKE 'test!_%' ESCAPE '!'
  AND {_BASENAME} NOT LIKE 'tests!_%' ESCAPE '!'
  AND {_BASENAME} NOT LIKE '%!_test.%' ESCAPE '!'
  AND {_BASENAME} NOT IN ('conftest.py', 'tests.py')
  AND {_BASENAME} NOT LIKE '%.test.%'
  AND {_BASENAME} NOT LIKE '%.spec.%'
  AND NOT ({_BASENAME} GLOB '*Test.java' OR {_BASENAME} GLOB '*Tests.java'
           OR {_BASENAME} GLOB '*Test.kt' OR {_BASENAME} GLOB '*Tests.kt'
           OR {_BASENAME} GLOB '*Test.cs' OR {_BASENAME} GLOB '*Tests.cs'
           OR {_BASENAME} GLOB '*Test.php' OR {_BASENAME} GLOB '*Tests.php')
""".strip()

# A test path, the opposite of _NOT_TEST_PATH.
_IS_TEST_PATH = f"NOT (1 = 1 {_NOT_TEST_PATH})"

# The functions that a test reaches: every function in a test file, then
# whatever those call or reference, step by step (UNION drops repeats, so
# cycles end). Calls that the index cannot follow (getattr(), dynamic
# dispatch) are missed, so this is a heuristic.
_REACHED_BY_TESTS = f"""
reached(id) AS (
  SELECT id FROM vertices WHERE label = 'function' AND {_IS_TEST_PATH}
  UNION
  -- CROSS JOIN keeps this order, so each step looks up the edges by
  -- out_v_id; with the label index SQLite scans all of reached per edge.
  SELECT e.in_v_id FROM reached r CROSS JOIN edges e ON e.out_v_id = r.id
  WHERE e.label IN ('calls', 'references')
),
reached_paths AS (
  SELECT DISTINCT f.path FROM vertices f JOIN reached r ON r.id = f.id
),
symbols AS (
  SELECT
    v.id AS vertex_id,
    CASE
      WHEN v.label = 'module' THEN 'module'
      WHEN EXISTS (
        SELECT 1 FROM edges e
        WHERE e.label = 'has_method' AND e.in_v_id = v.id
      ) THEN 'method'
      ELSE 'function'
    END AS symbol_kind,
    json_extract(v.properties_json, '$.name') AS name,
    v.path AS path,
    json_extract(v.properties_json, '$.line') AS line,
    json_extract(v.properties_json, '$.docstring') AS docstring,
    json_extract(v.properties_json, '$.source') AS source,
    CASE
      WHEN v.label = 'function' THEN v.id IN (SELECT id FROM reached)
      -- A module is represented when a test reaches one of its functions.
      ELSE v.path IN (SELECT path FROM reached_paths)
    END AS represented
  FROM vertices v
  WHERE v.label IN ('module', 'function')
    AND v.path IS NOT NULL
    -- The "functions" of HTML are elements with an id, not code.
    AND lower(v.path) NOT LIKE '%.html' AND lower(v.path) NOT LIKE '%.htm'
    {_NOT_TEST_PATH.replace("path", "v.path")}
)
""".strip()


_QUERY_TEMPLATES: tuple[QueryTemplate, ...] = (
    QueryTemplate(
        name="function_complexity",
        category="quality",
        title="Function Complexity",
        description="List functions and methods with their McCabe (cyclomatic) complexity.",
        sql="""
WITH symbols AS (
  SELECT
    v.id AS vertex_id,
    CASE
      WHEN EXISTS (
        SELECT 1 FROM edges e
        WHERE e.label = 'has_method' AND e.in_v_id = v.id
      ) THEN 'method'
      ELSE 'function'
    END AS symbol_kind,
    json_extract(v.properties_json, '$.name') AS name,
    json_extract(v.properties_json, '$.path') AS path,
    json_extract(v.properties_json, '$.line') AS line,
    json_extract(v.properties_json, '$.complexity') AS complexity,
    json_extract(v.properties_json, '$.source') AS source
  FROM vertices v
  WHERE v.label = 'function'
)
SELECT symbol_kind, path, line, name, complexity, source, vertex_id
FROM symbols
ORDER BY complexity DESC, path, line, name;
""".strip(),
    ),
    QueryTemplate(
        name="missing_docstrings",
        category="quality",
        title="Missing Docstrings",
        description="List modules, functions, and methods missing docstrings.",
        sql="""
WITH symbols AS (
  SELECT
    v.id AS vertex_id,
    CASE
      WHEN v.label = 'module' THEN 'module'
      WHEN EXISTS (
        SELECT 1 FROM edges e
        WHERE e.label = 'has_method' AND e.in_v_id = v.id
      ) THEN 'method'
      ELSE 'function'
    END AS symbol_kind,
    json_extract(v.properties_json, '$.name') AS name,
    json_extract(v.properties_json, '$.path') AS path,
    json_extract(v.properties_json, '$.line') AS line,
    json_extract(v.properties_json, '$.docstring') AS docstring,
    json_extract(v.properties_json, '$.source') AS source
  FROM vertices v
  WHERE v.label IN ('module', 'function')
)
SELECT symbol_kind, path, line, name, docstring, source, vertex_id
FROM symbols
WHERE docstring IS NULL OR TRIM(docstring) = ''
ORDER BY symbol_kind, path, line, name;
""".strip(),
    ),
    QueryTemplate(
        name="undocumented_public_api",
        category="quality",
        title="Undocumented Public API",
        description="Public modules/functions/methods without docstrings (name not prefixed by underscore).",
        sql="""
WITH symbols AS (
  SELECT
    v.id AS vertex_id,
    CASE
      WHEN v.label = 'module' THEN 'module'
      WHEN EXISTS (
        SELECT 1 FROM edges e
        WHERE e.label = 'has_method' AND e.in_v_id = v.id
      ) THEN 'method'
      ELSE 'function'
    END AS symbol_kind,
    json_extract(v.properties_json, '$.name') AS name,
    json_extract(v.properties_json, '$.path') AS path,
    json_extract(v.properties_json, '$.line') AS line,
    json_extract(v.properties_json, '$.docstring') AS docstring,
    json_extract(v.properties_json, '$.source') AS source
  FROM vertices v
  WHERE v.label IN ('module', 'function')
)
SELECT symbol_kind, path, line, name, docstring, source, vertex_id
FROM symbols
WHERE name IS NOT NULL
  AND name NOT LIKE '\\_%' ESCAPE '\\'
  AND (docstring IS NULL OR TRIM(docstring) = '')
ORDER BY symbol_kind, path, line, name;
""".strip(),
    ),
    QueryTemplate(
        name="symbols_not_represented_by_tests",
        category="testing",
        title="Symbols Not Represented by Tests",
        description=(
            'Modules, functions and methods that no test reaches through the call graph: not called or referenced, directly or not, from a function in a test file (a module counts when a test reaches one of its functions). Test code is left out. Heuristic: calls the index cannot follow, such as getattr() and dynamic dispatch, are missed. For measured data, import a coverage report with `th coverage import` and use the coverage templates.'
        ),
        sql=f"""
WITH RECURSIVE {_REACHED_BY_TESTS}
SELECT symbol_kind, path, line, name, docstring, source, vertex_id
FROM symbols
WHERE NOT represented
ORDER BY symbol_kind, path, line, name;
""".strip(),
    ),
    QueryTemplate(
        name="test_coverage_ratio_by_file",
        category="testing",
        title="Test Coverage Ratio by File",
        description=(
            'Per source file, the share of its modules, functions and methods that a test reaches through the call graph, lowest first. Test code is left out. Heuristic: calls the index cannot follow, such as getattr() and dynamic dispatch, are missed. For measured data, import a coverage report with `th coverage import` and use the coverage templates.'
        ),
        sql=f"""
WITH RECURSIVE {_REACHED_BY_TESTS},
by_file AS (
  SELECT path, COUNT(*) AS total_symbols, SUM(represented) AS represented_symbols
  FROM symbols
  GROUP BY path
)
SELECT
  path,
  total_symbols,
  represented_symbols,
  (total_symbols - represented_symbols) AS missing_symbols,
  ROUND((represented_symbols * 100.0) / NULLIF(total_symbols, 0), 1) AS represented_pct
FROM by_file
ORDER BY represented_pct ASC, missing_symbols DESC, path;
""".strip(),
    ),
    QueryTemplate(
        name="largest_untested_symbols",
        category="testing",
        title="Largest Untested Symbols",
        description=(
            'Modules, functions and methods that no test reaches through the call graph, largest source first. Test code is left out. Heuristic: calls the index cannot follow, such as getattr() and dynamic dispatch, are missed. For measured data, import a coverage report with `th coverage import` and use the coverage templates.'
        ),
        sql=f"""
WITH RECURSIVE {_REACHED_BY_TESTS}
SELECT
  symbol_kind,
  path,
  line,
  name,
  LENGTH(COALESCE(source, '')) AS source_chars,
  source,
  vertex_id
FROM symbols
WHERE NOT represented
ORDER BY source_chars DESC, symbol_kind, path, line, name;
""".strip(),
    ),
    QueryTemplate(
        name="duplicate_symbol_names",
        category="architecture",
        title="Duplicate Symbol Names",
        description="Names reused across multiple files and/or symbol kinds.",
        sql="""
WITH symbols AS (
  SELECT
    CASE
      WHEN v.label = 'module' THEN 'module'
      WHEN EXISTS (
        SELECT 1 FROM edges e
        WHERE e.label = 'has_method' AND e.in_v_id = v.id
      ) THEN 'method'
      ELSE 'function'
    END AS symbol_kind,
    json_extract(v.properties_json, '$.name') AS name,
    json_extract(v.properties_json, '$.path') AS path,
    json_extract(v.properties_json, '$.line') AS line,
    v.id AS vertex_id
  FROM vertices v
  WHERE v.label IN ('module', 'function')
),
dupe_names AS (
  SELECT name
  FROM symbols
  WHERE name IS NOT NULL AND TRIM(name) != ''
  GROUP BY name
  HAVING COUNT(*) > 1
)
SELECT s.name, s.symbol_kind, s.path, s.line, s.vertex_id
FROM symbols s
JOIN dupe_names d ON d.name = s.name
ORDER BY s.name, s.symbol_kind, s.path, s.line;
""".strip(),
    ),
    QueryTemplate(
        name="dependency_hotspots",
        category="architecture",
        title="Dependency Hotspots",
        description="Files with the largest number of import edges.",
        sql="""
WITH imports AS (
  SELECT
    json_extract(out_v.properties_json, '$.path') AS source_path,
    out_v.id AS source_vertex_id,
    in_v.id AS target_vertex_id,
    in_v.label AS target_label,
    json_extract(in_v.properties_json, '$.name') AS target_name
  FROM edges e
  JOIN vertices out_v ON out_v.id = e.out_v_id
  JOIN vertices in_v ON in_v.id = e.in_v_id
  WHERE e.label = 'imports'
),
per_file AS (
  SELECT
    source_path,
    COUNT(*) AS import_edges,
    COUNT(DISTINCT target_vertex_id) AS unique_import_targets,
    SUM(CASE WHEN target_label = 'external' THEN 1 ELSE 0 END) AS external_import_edges
  FROM imports
  GROUP BY source_path
)
SELECT source_path, import_edges, unique_import_targets, external_import_edges
FROM per_file
ORDER BY import_edges DESC, unique_import_targets DESC, source_path;
""".strip(),
    ),
    QueryTemplate(
        name="external_dependency_pressure",
        category="architecture",
        title="External Dependency Pressure",
        description="Most-referenced external symbols via import relationships.",
        sql="""
SELECT
  json_extract(ext.properties_json, '$.name') AS external_name,
  COUNT(*) AS import_edges,
  COUNT(DISTINCT json_extract(src.properties_json, '$.path')) AS importing_files
FROM edges e
JOIN vertices src ON src.id = e.out_v_id
JOIN vertices ext ON ext.id = e.in_v_id
WHERE e.label = 'imports'
  AND ext.label = 'external'
GROUP BY external_name
ORDER BY import_edges DESC, importing_files DESC, external_name;
""".strip(),
    ),
    QueryTemplate(
        name="missing_source_for_functions",
        category="data_health",
        title="Functions Missing Source",
        description="Function/method vertices that have empty or missing source text in index metadata.",
        sql="""
WITH symbols AS (
  SELECT
    v.id AS vertex_id,
    CASE
      WHEN EXISTS (
        SELECT 1 FROM edges e
        WHERE e.label = 'has_method' AND e.in_v_id = v.id
      ) THEN 'method'
      ELSE 'function'
    END AS symbol_kind,
    json_extract(v.properties_json, '$.name') AS name,
    json_extract(v.properties_json, '$.path') AS path,
    json_extract(v.properties_json, '$.line') AS line,
    json_extract(v.properties_json, '$.docstring') AS docstring,
    json_extract(v.properties_json, '$.source') AS source
  FROM vertices v
  WHERE v.label = 'function'
)
SELECT symbol_kind, path, line, name, docstring, source, vertex_id
FROM symbols
WHERE source IS NULL OR TRIM(source) = ''
ORDER BY path, line, name;
""".strip(),
    ),
    QueryTemplate(
        name="orphan_edges",
        category="data_health",
        title="Orphan Edges",
        description="Edges whose in/out vertices are missing.",
        sql="""
SELECT
  e.id AS edge_id,
  e.label,
  e.out_v_id,
  e.in_v_id,
  CASE WHEN out_v.id IS NULL THEN 1 ELSE 0 END AS missing_out_vertex,
  CASE WHEN in_v.id IS NULL THEN 1 ELSE 0 END AS missing_in_vertex
FROM edges e
LEFT JOIN vertices out_v ON out_v.id = e.out_v_id
LEFT JOIN vertices in_v ON in_v.id = e.in_v_id
WHERE out_v.id IS NULL OR in_v.id IS NULL
ORDER BY e.label, e.id;
""".strip(),
    ),
    QueryTemplate(
        name="most_called_functions",
        category="calls",
        title="Most Called Functions",
        description=(
            "Functions sorted by how many distinct functions of production code call them "
            "(inbound call degree), with how many test functions call them too. Test code is left out."
        ),
        sql=f"""
WITH callers AS (
  SELECT
    e.in_v_id AS v_id,
    COUNT(DISTINCT CASE WHEN {_IS_TEST_PATH.replace("path", "c.path")} THEN NULL ELSE c.id END) AS caller_count,
    COUNT(DISTINCT CASE WHEN {_IS_TEST_PATH.replace("path", "c.path")} THEN c.id END) AS test_caller_count
  FROM edges e
  JOIN vertices c ON c.id = e.out_v_id
  WHERE e.label = 'calls'
  GROUP BY e.in_v_id
)
SELECT
  json_extract(v.properties_json, '$.name') AS name,
  v.path AS path,
  json_extract(v.properties_json, '$.line') AS line,
  k.caller_count,
  k.test_caller_count,
  v.id AS vertex_id
FROM vertices v
JOIN callers k ON k.v_id = v.id
WHERE v.label = 'function'
  AND k.caller_count > 0
  {_NOT_TEST_PATH.replace("path", "v.path")}
ORDER BY k.caller_count DESC, name;
""".strip(),
    ),
    QueryTemplate(
        name="call_graph_hubs",
        category="calls",
        title="Call Graph Hubs",
        description=(
            "Functions with high combined inbound + outbound call degree — likely orchestrators "
            "or utilities. Only calls between functions of production code count. Test code is left out."
        ),
        sql=f"""
WITH production AS (
  SELECT id FROM vertices v
  WHERE v.label = 'function'
  {_NOT_TEST_PATH.replace("path", "v.path")}
),
calls AS (
  SELECT DISTINCT e.out_v_id, e.in_v_id
  FROM edges e
  JOIN production a ON a.id = e.out_v_id
  JOIN production b ON b.id = e.in_v_id
  WHERE e.label = 'calls'
),
outbound AS (
  SELECT out_v_id AS v_id, COUNT(*) AS calls_out FROM calls GROUP BY out_v_id
),
inbound AS (
  SELECT in_v_id AS v_id, COUNT(*) AS calls_in FROM calls GROUP BY in_v_id
)
SELECT
  json_extract(v.properties_json, '$.name') AS name,
  v.path AS path,
  json_extract(v.properties_json, '$.line') AS line,
  COALESCE(o.calls_out, 0) AS calls_out,
  COALESCE(i.calls_in, 0) AS calls_in,
  COALESCE(o.calls_out, 0) + COALESCE(i.calls_in, 0) AS degree,
  v.id AS vertex_id
FROM production p
JOIN vertices v ON v.id = p.id
LEFT JOIN outbound o ON o.v_id = v.id
LEFT JOIN inbound i ON i.v_id = v.id
WHERE (COALESCE(o.calls_out, 0) + COALESCE(i.calls_in, 0)) > 0
ORDER BY degree DESC, name;
""".strip(),
    ),
    QueryTemplate(
        name="todo_fixme_inventory",
        category="quality",
        title="TODO/FIXME Inventory",
        description="Symbols whose indexed source contains TODO/FIXME/HACK markers.",
        sql="""
WITH symbols AS (
  SELECT
    v.id AS vertex_id,
    CASE
      WHEN v.label = 'module' THEN 'module'
      WHEN EXISTS (
        SELECT 1 FROM edges e
        WHERE e.label = 'has_method' AND e.in_v_id = v.id
      ) THEN 'method'
      ELSE 'function'
    END AS symbol_kind,
    json_extract(v.properties_json, '$.name') AS name,
    json_extract(v.properties_json, '$.path') AS path,
    json_extract(v.properties_json, '$.line') AS line,
    json_extract(v.properties_json, '$.docstring') AS docstring,
    json_extract(v.properties_json, '$.source') AS source,
    lower(COALESCE(json_extract(v.properties_json, '$.source'), '')) AS lower_source
  FROM vertices v
  WHERE v.label IN ('module', 'function')
)
SELECT symbol_kind, path, line, name, docstring, source, vertex_id
FROM symbols
WHERE lower_source LIKE '%todo%'
   OR lower_source LIKE '%fixme%'
   OR lower_source LIKE '%hack%'
ORDER BY symbol_kind, path, line, name;
""".strip(),
    ),
)


_COVERAGE_TEMPLATES: tuple[QueryTemplate, ...] = (
    QueryTemplate(
        name="coverage_risk_hotspots",
        category="coverage",
        title="Coverage Risk Hotspots",
        description=(
            "Measured: functions ranked by complexity x the share of their lines that "
            "no test ran. Needs `th coverage import`. Test code is left out."
        ),
        sql=f"""
SELECT
  name, path, line, end_line, complexity, statements, covered, coverage_pct,
  ROUND(complexity * (1.0 - covered * 1.0 / statements), 1) AS risk,
  vertex_id
FROM function_coverage
WHERE label = 'function' AND measured = 1 AND statements > 0 AND covered < statements
  {_NOT_TEST_PATH}
ORDER BY risk DESC, complexity DESC, path, line;
""".strip(),
    ),
    QueryTemplate(
        name="uncovered_functions",
        category="coverage",
        title="Functions No Test Runs",
        description=(
            "Measured: functions in covered files with no executed line, most complex "
            "first. Needs `th coverage import`. Test code is left out."
        ),
        sql=f"""
SELECT name, path, line, end_line, complexity, statements, vertex_id
FROM function_coverage
WHERE label = 'function' AND measured = 1 AND statements > 0 AND covered = 0
  {_NOT_TEST_PATH}
ORDER BY complexity DESC, statements DESC, path, line;
""".strip(),
    ),
    QueryTemplate(
        name="coverage_by_file",
        category="coverage",
        title="Coverage by File",
        description=(
            "Measured: line coverage of each indexed file in the coverage report, "
            "lowest first, with how many of its functions no test runs. Test code is left out."
        ),
        sql=f"""
WITH files AS (
  SELECT cf.path, COUNT(c.line) AS statements, COALESCE(SUM(c.hits > 0), 0) AS covered
  FROM coverage_files cf
  LEFT JOIN line_coverage c ON c.path = cf.path
  GROUP BY cf.path
)
SELECT
  f.path,
  f.statements,
  f.covered,
  ROUND(100.0 * f.covered / NULLIF(f.statements, 0), 1) AS coverage_pct,
  (SELECT COUNT(*) FROM function_coverage fc
    WHERE fc.path = f.path AND fc.label = 'function'
      AND fc.statements > 0 AND fc.covered = 0) AS uncovered_functions
FROM files f
WHERE f.path IN (SELECT path FROM vertices WHERE label = 'module')
  {_NOT_TEST_PATH.replace("path", "f.path")}
ORDER BY coverage_pct IS NULL, coverage_pct ASC, f.statements DESC, f.path;
""".strip(),
    ),
    QueryTemplate(
        name="unmeasured_files",
        category="coverage",
        title="Files Missing from the Coverage Report",
        description=(
            "Indexed source files that the coverage report does not mention at all "
            "(never imported by the test run), by total complexity. Only files with an "
            "extension that the report has (a Python report says nothing of JavaScript). "
            "Test code is left out."
        ),
        sql=f"""
WITH measured_extensions AS (
  -- The text after the last dot of each file of the report.
  SELECT DISTINCT lower(replace(path, rtrim(path, replace(path, '.', '')), '')) AS extension
  FROM coverage_files
)
SELECT
  m.path,
  (SELECT COUNT(*) FROM vertices f
    WHERE f.label = 'function' AND f.path = m.path) AS functions,
  (SELECT COALESCE(SUM(f.complexity), 0) FROM vertices f
    WHERE f.label = 'function' AND f.path = m.path) AS total_complexity
FROM vertices m
WHERE m.label = 'module'
  AND NOT EXISTS (SELECT 1 FROM coverage_files c WHERE c.path = m.path)
  AND lower(replace(m.path, rtrim(m.path, replace(m.path, '.', '')), ''))
      IN (SELECT extension FROM measured_extensions)
  {_NOT_TEST_PATH.replace("path", "m.path")}
ORDER BY total_complexity DESC, m.path;
""".strip(),
    ),
)

# Decorators that change how a definition behaves but don't make it an
# entry point that something outside the code calls.
_HOUSEKEEPING_DECORATORS = (
    "'property', 'staticmethod', 'classmethod', 'abstractmethod', "
    "'abc.abstractmethod', 'cached_property', 'functools.cached_property', "
    "'dataclass', 'dataclasses.dataclass', 'contextmanager', "
    "'contextlib.contextmanager', 'asynccontextmanager', "
    "'contextlib.asynccontextmanager', 'override', 'typing.override', "
    "'overload', 'typing.overload', 'wraps', 'total_ordering', "
    "'functools.total_ordering', 'unique', 'enum.unique', 'final', 'typing.final'"
)

_STRUCTURE_TEMPLATES: tuple[QueryTemplate, ...] = (
    QueryTemplate(
        name="entry_points",
        category="architecture",
        title="Entry Points (Decorated Definitions)",
        description=(
            "Functions and classes registered by a decorator (web routes, CLI commands, "
            "plugin hooks, rules) or named in a pyproject.toml entry point, grouped by "
            "decorator. Housekeeping decorators (property, staticmethod, dataclass, "
            "functools.*) are left out. Python only. Test code is left out."
        ),
        sql=f"""
WITH decorated AS (
  SELECT
    d.value AS decorator,
    CASE WHEN instr(d.value, '(') > 0
         THEN substr(d.value, 1, instr(d.value, '(') - 1)
         ELSE d.value END AS decorator_name,
    v.label, v.name, v.path, v.line, v.id AS vertex_id
  FROM vertices v, json_each(json_extract(v.properties_json, '$.decorators')) d
  WHERE v.label IN ('function', 'class')
  UNION ALL
  SELECT
    c.value AS decorator, 'pyproject.toml' AS decorator_name,
    v.label, v.name, v.path, v.line, v.id AS vertex_id
  FROM vertices v, json_each(json_extract(v.properties_json, '$.config_references')) c
  WHERE v.label IN ('function', 'class')
)
SELECT decorator_name, decorator, label, name, path, line, vertex_id
FROM decorated
WHERE decorator_name NOT IN ({_HOUSEKEEPING_DECORATORS})
  AND decorator_name NOT LIKE 'functools.%'
  AND decorator_name NOT LIKE '%.setter'
  AND decorator_name NOT LIKE '%.getter'
  AND decorator_name NOT LIKE '%.deleter'
  {_NOT_TEST_PATH}
ORDER BY decorator_name, path, line;
""".strip(),
    ),
    QueryTemplate(
        name="possibly_dead_functions",
        category="architecture",
        title="Possibly Dead Functions",
        description=(
            "Python functions that nothing calls or references (no calls or references "
            "edges in), not named in a pyproject.toml entry point, with no decorators, "
            "that are not methods, dunders or migration upgrade/downgrade functions. "
            "Check before deleting: code can still reach a function through getattr() "
            "or a name built at run time. Test code is left out."
        ),
        sql=f"""
SELECT
  v.name, v.path, v.line,
  COALESCE(json_extract(v.properties_json, '$.end_line'), v.line) - v.line + 1 AS lines,
  v.complexity, v.id AS vertex_id
FROM vertices v
WHERE v.label = 'function'
  AND v.path LIKE '%.py'
  AND v.name NOT LIKE '!_!_%' ESCAPE '!'
  AND COALESCE(json_array_length(json_extract(v.properties_json, '$.decorators')), 0) = 0
  AND COALESCE(json_array_length(json_extract(v.properties_json, '$.config_references')), 0) = 0
  -- Alembic and Django call a migration's upgrade()/downgrade() by convention.
  AND NOT (replace(v.path, char(92), '/') LIKE '%/migrations/%'
           AND v.name IN ('upgrade', 'downgrade'))
  AND NOT EXISTS (SELECT 1 FROM edges e
                  WHERE e.in_v_id = v.id AND e.label IN ('calls', 'references', 'has_method'))
  {_NOT_TEST_PATH.replace("path", "v.path")}
ORDER BY v.complexity DESC, lines DESC, v.path, v.line;
""".strip(),
    ),
)

# The strongly connected components of exact calls and references between
# files of production code: `components` maps each file in a cycle to the
# smallest path of its component.
_FILE_CYCLES = f"""
file_edges(src, dst) AS (
  SELECT DISTINCT a.path, b.path
  FROM edges e
  JOIN vertices a ON a.id = e.out_v_id
  JOIN vertices b ON b.id = e.in_v_id
  WHERE e.label IN ('calls', 'references')
    AND COALESCE(json_extract(e.properties_json, '$.resolution'), 'exact') = 'exact'
    AND a.path != '' AND b.path != '' AND a.path != b.path
    {_NOT_TEST_PATH.replace("path", "a.path")}
    {_NOT_TEST_PATH.replace("path", "b.path")}
),
reach(src, dst) AS (
  SELECT src, dst FROM file_edges
  UNION
  SELECT r.src, f.dst FROM reach r JOIN file_edges f ON f.src = r.dst
),
members(path) AS (
  SELECT src FROM reach WHERE src = dst
),
components AS (
  SELECT
    m.path,
    (SELECT MIN(r.dst) FROM reach r
      WHERE r.src = m.path
        AND EXISTS (SELECT 1 FROM reach back WHERE back.src = r.dst AND back.dst = m.path)
    ) AS component
  FROM members m
)
""".strip()


_REFACTORING_TEMPLATES: tuple[QueryTemplate, ...] = (
    QueryTemplate(
        name="duplicate_function_bodies",
        category="refactoring",
        title="Duplicate Function Bodies",
        description=(
            "Python functions of 5 or more lines whose bodies are identical once "
            "comments, docstrings and whitespace are ignored; each group shares a "
            "body_hash. Candidates for one shared function. Test code is left out."
        ),
        sql=f"""
WITH bodies AS (
  SELECT
    v.id AS vertex_id, v.name, v.path, v.line,
    json_extract(v.properties_json, '$.body_hash') AS body_hash,
    COALESCE(json_extract(v.properties_json, '$.end_line'), v.line) - v.line + 1 AS lines
  FROM vertices v
  WHERE v.label = 'function'
    AND json_extract(v.properties_json, '$.body_hash') IS NOT NULL
    {_NOT_TEST_PATH.replace("path", "v.path")}
),
groups AS (
  SELECT body_hash, COUNT(*) AS copies, MAX(lines) AS lines
  FROM bodies
  WHERE lines >= 5
  GROUP BY body_hash
  HAVING COUNT(*) > 1
)
SELECT g.copies, g.lines, b.name, b.path, b.line, b.body_hash, b.vertex_id
FROM groups g JOIN bodies b ON b.body_hash = g.body_hash
ORDER BY g.copies * g.lines DESC, b.body_hash, b.path, b.line;
""".strip(),
    ),
    QueryTemplate(
        name="oversized_functions",
        category="refactoring",
        title="Oversized Functions",
        description=(
            "Functions of 60 or more lines or complexity 15 or more, ranked by "
            "lines/40 + complexity/10 + distinct callees/15. Candidates for splitting. "
            "Migration upgrade()/downgrade() functions and test code are left out."
        ),
        sql=f"""
WITH sized AS (
  SELECT
    v.id AS vertex_id, v.name, v.path, v.line, v.complexity,
    COALESCE(json_extract(v.properties_json, '$.end_line'),
             v.line + LENGTH(COALESCE(json_extract(v.properties_json, '$.source'), ''))
                    - LENGTH(REPLACE(COALESCE(json_extract(v.properties_json, '$.source'), ''), CHAR(10), '')))
      - v.line + 1 AS lines,
    (SELECT COUNT(DISTINCT e.in_v_id) FROM edges e
      WHERE e.out_v_id = v.id AND e.label = 'calls') AS callees
  FROM vertices v
  WHERE v.label = 'function'
    {_NOT_TEST_PATH.replace("path", "v.path")}
    -- A migration is long and straight by nature.
    AND NOT (replace(v.path, char(92), '/') LIKE '%/migrations/%'
             AND v.name IN ('upgrade', 'downgrade'))
)
SELECT
  name, path, line, lines, complexity, callees,
  ROUND(lines / 40.0 + COALESCE(complexity, 0) / 10.0 + callees / 15.0, 1) AS score,
  vertex_id
FROM sized
WHERE lines >= 60 OR COALESCE(complexity, 0) >= 15
ORDER BY score DESC, path, line;
""".strip(),
    ),
    QueryTemplate(
        name="module_call_cycles",
        category="refactoring",
        title="Module Call Cycles",
        description=(
            "Groups of source files that call or reference each other in a cycle "
            "(strongly connected components of exact calls and references between "
            "files). Function-level imports can hide these from the import graph. "
            "Test code is left out."
        ),
        sql=f"""
WITH RECURSIVE
{_FILE_CYCLES}
SELECT
  (SELECT COUNT(*) FROM components c2 WHERE c2.component = c.component) AS files,
  c.component, c.path
FROM components c
ORDER BY files DESC, c.component, c.path;
""".strip(),
    ),
    QueryTemplate(
        name="module_cycle_links",
        category="refactoring",
        title="Module Cycle Links",
        description=(
            "The links between files that make up each cycle of module_call_cycles: "
            "for each pair of files in one cycle, how many exact calls and references "
            "go from one to the other and to which functions. A link with few calls "
            "is the cheapest place to break the cycle. Test code is left out."
        ),
        sql=f"""
WITH RECURSIVE
{_FILE_CYCLES},
sizes AS (
  SELECT component, COUNT(*) AS files FROM components GROUP BY component
)
SELECT
  z.files,
  ca.component,
  a.path AS from_path,
  b.path AS to_path,
  COUNT(*) AS links,
  group_concat(DISTINCT b.name) AS functions
FROM edges e
JOIN vertices a ON a.id = e.out_v_id
JOIN vertices b ON b.id = e.in_v_id
JOIN components ca ON ca.path = a.path
JOIN components cb ON cb.path = b.path AND cb.component = ca.component
JOIN sizes z ON z.component = ca.component
WHERE e.label IN ('calls', 'references')
  AND COALESCE(json_extract(e.properties_json, '$.resolution'), 'exact') = 'exact'
  AND a.path != b.path
GROUP BY ca.component, a.path, b.path
ORDER BY z.files DESC, ca.component, links ASC, from_path, to_path;
""".strip(),
    ),
)

_HISTORY_TEMPLATES: tuple[QueryTemplate, ...] = (
    QueryTemplate(
        name="file_hotspots",
        category="history",
        title="Change Hotspots (Files)",
        description=(
            "Files that change often and hold complex code: commits x total function "
            "complexity, with line coverage when imported. Needs `th churn import`. "
            "Test code is left out."
        ),
        sql=f"""
WITH files AS (
  SELECT
    m.path,
    (SELECT COALESCE(SUM(f.complexity), 0) FROM vertices f
      WHERE f.label = 'function' AND f.path = m.path) AS total_complexity,
    (SELECT MAX(f.complexity) FROM vertices f
      WHERE f.label = 'function' AND f.path = m.path) AS max_complexity
  FROM vertices m
  WHERE m.label = 'module'
    {_NOT_TEST_PATH.replace("path", "m.path")}
)
SELECT
  f.path, c.commits, c.authors, c.added + c.deleted AS lines_changed,
  datetime(c.last_commit_at, 'unixepoch') AS last_change,
  f.total_complexity, f.max_complexity,
  (SELECT ROUND(100.0 * SUM(l.hits > 0) / COUNT(*), 1) FROM line_coverage l
    WHERE l.path = f.path) AS coverage_pct,
  c.commits * f.total_complexity AS score
FROM files f JOIN file_churn c ON c.path = f.path
WHERE f.total_complexity > 0
ORDER BY score DESC, f.path;
""".strip(),
    ),
    QueryTemplate(
        name="function_hotspots",
        category="history",
        title="Change Hotspots (Functions)",
        description=(
            "Complex functions in files that change often: complexity x the file's "
            "commits, doubled where imported coverage shows none of the function ran. "
            "Needs `th churn import`; coverage is optional. Test code is left out."
        ),
        sql=f"""
SELECT
  fc.name, fc.path, fc.line, fc.complexity, c.commits, c.authors, fc.coverage_pct,
  ROUND(fc.complexity * c.commits
    * (CASE WHEN fc.measured = 1 AND fc.statements > 0
            THEN 2.0 - fc.covered * 1.0 / fc.statements ELSE 1.0 END), 1) AS score,
  fc.vertex_id
FROM function_coverage fc
JOIN file_churn c ON c.path = fc.path
WHERE fc.label = 'function' AND COALESCE(fc.complexity, 0) > 1
  {_NOT_TEST_PATH.replace("path", "fc.path")}
ORDER BY score DESC, fc.path, fc.line;
""".strip(),
    ),
)

_QUERY_TEMPLATES = (_QUERY_TEMPLATES + _COVERAGE_TEMPLATES + _STRUCTURE_TEMPLATES
                    + _REFACTORING_TEMPLATES + _HISTORY_TEMPLATES)


def list_query_templates() -> list[dict[str, str]]:
    """Return starter query metadata for UI/API listing."""
    return [
        {
            "name": template.name,
            "category": template.category,
            "title": template.title,
            "description": template.description,
        }
        for template in _QUERY_TEMPLATES
    ]


def get_query_template(name: str) -> QueryTemplate:
    """Return a starter query template by *name*."""
    for template in _QUERY_TEMPLATES:
        if template.name == name:
            return template
    raise ValueError(f"Unknown query template: {name}")
