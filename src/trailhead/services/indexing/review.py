"""Review a change: which functions it touches and what depends on them.

Compares the working tree (committed, uncommitted and untracked changes)
with the merge base of a base ref, maps the changed lines to the indexed
functions that contain them, and reports for each its callers, the tests
that reach it and its measured coverage (see :mod:`.impact`).
"""
from __future__ import annotations

import re
import sqlite3
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from trailhead.services.indexing.impact import Impact, impact_of
from trailhead.services.indexing.paths import is_test_path

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


class ReviewError(RuntimeError):
    """git could not produce the diff (not a repository, unknown ref ...)."""


def _git(root: Path, *args: str) -> str:
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                              text=True, check=False)
    except FileNotFoundError as exc:
        raise ReviewError("git is not installed") from exc
    if done.returncode != 0:
        raise ReviewError(done.stderr.strip() or f"git {' '.join(args)} failed")
    return done.stdout


def repository_root(path: Path) -> Path:
    return Path(_git(path, "rev-parse", "--show-toplevel").strip()).resolve()


def changed_lines(root: Path, base: str) -> dict[str, set[int]]:
    """``{absolute path: changed line numbers}`` between the merge base of
    *base* and the working tree, including uncommitted and untracked files.

    A pure deletion marks the line just before it (git reports it as
    "after line N"), so the function it was taken from still counts as
    changed.
    """
    merge_base = _git(root, "merge-base", base, "HEAD").strip()
    changed: dict[str, set[int]] = {}
    current: set[int] | None = None
    for line in _git(root, "diff", "--unified=0", "--no-color", "--no-ext-diff",
                     merge_base).splitlines():
        if line.startswith("+++ "):
            name = line[4:]
            current = None if name == "/dev/null" else changed.setdefault(
                str((root / name[2:]).resolve()) if name.startswith("b/") else str((root / name).resolve()),
                set())
        elif line.startswith("@@") and current is not None:
            match = _HUNK.match(line)
            if match:
                start, count = int(match.group(1)), int(match.group(2) or 1)
                current.update(range(start, start + count) if count else [max(start, 1)])
    for name in _git(root, "ls-files", "--others", "--exclude-standard").splitlines():
        path = (root / name).resolve()
        try:
            total = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            continue
        changed[str(path)] = set(range(1, total + 1))
    return {path: lines for path, lines in changed.items() if lines}


@dataclass
class ChangedFunction:
    impact: Impact
    changed_lines: int

    @property
    def is_test(self) -> bool:
        return is_test_path(self.impact.path)

    @property
    def untested(self) -> bool:
        """No test reaches it, or the tests that do never run its body."""
        if self.is_test:
            return False
        if self.impact.measured and self.impact.coverage_pct is not None:
            return self.impact.coverage_pct == 0
        return not self.impact.tests


@dataclass
class Review:
    base: str
    root: Path
    functions: list[ChangedFunction] = field(default_factory=list)
    changed_files: list[str] = field(default_factory=list)
    stale_files: list[str] = field(default_factory=list)

    @property
    def test_files(self) -> list[str]:
        """Test files to run: those reaching a changed function, plus
        changed test files."""
        files = {p for f in self.functions for p in f.impact.test_files}
        files.update(p for p in self.changed_files if is_test_path(p))
        return sorted(files)


def review(db_path: Path, root: Path, base: str, *, max_depth: int | None = None) -> Review:
    root = repository_root(root)
    changed = changed_lines(root, base)
    result = Review(base=base, root=root, changed_files=sorted(changed))

    with sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True) as conn:
        indexed = dict(conn.execute("SELECT path, mtime_ns FROM indexed_files"))
        rows = conn.execute("""
            SELECT id, path, line,
                   COALESCE(json_extract(properties_json, '$.end_line'),
                            line + LENGTH(COALESCE(json_extract(properties_json, '$.source'), ''))
                                 - LENGTH(REPLACE(COALESCE(json_extract(properties_json, '$.source'), ''),
                                                  CHAR(10), ''))) AS end_line
            FROM vertices WHERE label = 'function' AND line IS NOT NULL
        """).fetchall()

    for path in changed:
        mtime = indexed.get(path)
        try:
            if mtime is not None and Path(path).stat().st_mtime_ns != mtime:
                result.stale_files.append(path)
        except OSError:
            pass

    by_path: dict[str, list[tuple[str, int, int]]] = {}
    for vertex_id, path, line, end_line in rows:
        if path in changed:
            by_path.setdefault(path, []).append((vertex_id, line, end_line))

    hits: dict[str, int] = {}
    for path, lines in changed.items():
        spans = by_path.get(path, [])
        for number in lines:
            # The innermost function containing the line.
            inside = [s for s in spans if s[1] <= number <= s[2]]
            if inside:
                vertex_id = min(inside, key=lambda s: s[2] - s[1])[0]
                hits[vertex_id] = hits.get(vertex_id, 0) + 1

    impacts = {i.vertex_id: i for i in impact_of(db_path, list(hits), max_depth=max_depth)}
    result.functions = sorted(
        (ChangedFunction(impacts[v], n) for v, n in hits.items() if v in impacts),
        key=lambda f: (f.is_test, not f.untested, -(f.impact.complexity or 0), f.impact.path,
                       f.impact.line or 0))
    return result
