"""What depends on a function: its callers and the tests that reach it.

Walks ``calls`` and ``references`` edges backwards from a function, so the
result is every function, class or module that can reach it.  Callers in
test code are reported as the tests that exercise it.  When coverage has
been imported (``th coverage import``) the function's measured coverage is
included.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from trailhead.services.indexing.paths import is_test_function

_EDGE_LABELS = ("calls", "references")


@dataclass
class Caller:
    vertex_id: str
    label: str
    name: str
    path: str
    line: int | None
    depth: int


@dataclass
class Impact:
    """The callers of one function and the tests among them."""

    vertex_id: str
    name: str
    path: str
    line: int | None
    complexity: int | None
    coverage_pct: float | None
    measured: bool
    callers: list[Caller] = field(default_factory=list)

    @property
    def direct_callers(self) -> list[Caller]:
        return [c for c in self.callers if c.depth == 1]

    @property
    def tests(self) -> list[Caller]:
        """Test functions that reach the function (directly or not)."""
        return [c for c in self.callers
                if c.label == "function" and is_test_function(c.name, c.path)]

    @property
    def test_files(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for t in self.tests:
            counts[t.path] += 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def find_functions(db_path: Path, name: str, path_contains: str | None = None) -> list[dict]:
    """Function vertices named *name* (optionally whose path contains a string).

    *name* may be ``Class.method`` to pick a method of one class.
    """
    class_name, _, func_name = name.rpartition(".")
    sql = """
        SELECT v.id, v.name, v.path, v.line FROM vertices v
        WHERE v.label = 'function' AND v.name = ?
    """
    params: list = [func_name]
    if class_name:
        sql += """ AND EXISTS (SELECT 1 FROM edges e JOIN vertices c ON c.id = e.out_v_id
                               WHERE e.in_v_id = v.id AND e.label = 'has_method'
                                 AND c.name = ?)"""
        params.append(class_name)
    if path_contains:
        # Compare with forward slashes so pki/workflows matches a Windows path.
        sql += " AND replace(v.path, char(92), '/') LIKE ?"
        params.append(f"%{path_contains.replace(chr(92), '/')}%")
    sql += " ORDER BY v.path, v.line"
    with sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params)]


def impact_of(db_path: Path, vertex_ids: list[str], *, max_depth: int | None = None) -> list[Impact]:
    """The :class:`Impact` of each function in *vertex_ids*."""
    with sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        callers_of: dict[str, set[str]] = defaultdict(set)
        placeholders = ", ".join("?" for _ in _EDGE_LABELS)
        for out_v, in_v in conn.execute(
                f"SELECT out_v_id, in_v_id FROM edges WHERE label IN ({placeholders})", _EDGE_LABELS):
            callers_of[in_v].add(out_v)
        info = {r["id"]: r for r in conn.execute(
            "SELECT id, label, name, path, line, complexity FROM vertices "
            "WHERE label IN ('function', 'class', 'module')")}
        coverage = {}
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'function_coverage'").fetchone():
            marks = ", ".join("?" for _ in vertex_ids)
            coverage = {r["vertex_id"]: r for r in conn.execute(
                f"SELECT vertex_id, measured, coverage_pct FROM function_coverage "
                f"WHERE vertex_id IN ({marks})", vertex_ids)}

    results = []
    for vertex_id in vertex_ids:
        target = info.get(vertex_id)
        if target is None:
            continue
        seen = {vertex_id}
        frontier = [vertex_id]
        callers: list[Caller] = []
        depth = 0
        while frontier and (max_depth is None or depth < max_depth):
            depth += 1
            next_frontier = []
            for current in frontier:
                found = [c for c in callers_of.get(current, ()) if c in info and c not in seen]
                for caller_id in sorted(found, key=lambda c: (info[c]["path"], info[c]["line"] or 0)):
                    if caller_id in seen:
                        continue
                    seen.add(caller_id)
                    row = info[caller_id]
                    callers.append(Caller(caller_id, row["label"], row["name"], row["path"],
                                          row["line"], depth))
                    next_frontier.append(caller_id)
            frontier = next_frontier
        cov = coverage.get(vertex_id)
        results.append(Impact(
            vertex_id=vertex_id, name=target["name"], path=target["path"], line=target["line"],
            complexity=target["complexity"],
            coverage_pct=cov["coverage_pct"] if cov else None,
            measured=bool(cov["measured"]) if cov else False,
            callers=callers,
        ))
    return results
