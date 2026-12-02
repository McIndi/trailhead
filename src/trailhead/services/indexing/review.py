"""Review a change: which functions it touches and what depends on them.

Compares the working tree (committed, uncommitted and untracked changes)
with the merge base of a base ref, maps the changed lines to the indexed
functions that contain them, and reports for each its callers, the tests
that reach it and its measured coverage (see :mod:`.impact`).
"""
from __future__ import annotations

import codecs
import re
import sqlite3
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from trailhead.services.indexing.adapters import has_adapter, parse_file
from trailhead.services.indexing.graph import PropertyGraph
from trailhead.services.indexing.impact import Impact, impact_of
from trailhead.services.indexing.paths import is_test_path

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class ReviewError(RuntimeError):
    """git could not produce the diff (not a repository, unknown ref ...)."""


def _git(root: Path, *args: str) -> str:
    try:
        # core.quotePath=false: non-ASCII names come through as UTF-8.
        done = subprocess.run(["git", "-C", str(root), "-c", "core.quotePath=false", *args],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="surrogateescape", check=False)
    except FileNotFoundError as exc:
        raise ReviewError("git is not installed") from exc
    if done.returncode != 0:
        raise ReviewError(done.stderr.strip() or f"git {' '.join(args)} failed")
    return done.stdout


def _header_path(raw: str) -> str | None:
    """The repository-relative path in a ``--- a/x`` or ``+++ b/x`` line.

    git ends a name that contains a space with a tab, and quotes names with
    special characters C-style (``"b/tab\\there.py"``).
    """
    raw = raw.rstrip("\n").removesuffix("\t")
    if raw == "/dev/null":
        return None
    if raw.startswith('"') and raw.endswith('"'):
        raw = codecs.escape_decode(raw[1:-1].encode("utf-8"))[0].decode("utf-8", "surrogateescape")
    return raw[2:] if raw[:2] in ("a/", "b/") else raw


def repository_root(path: Path) -> Path:
    return Path(_git(path, "rev-parse", "--show-toplevel").strip()).resolve()


def changed_lines(root: Path, base: str) -> dict[str, set[int]]:
    """``{absolute path: changed line numbers}`` between the merge base of
    *base* and the working tree, including uncommitted and untracked files.

    A pure deletion marks the line just before it (git reports it as
    "after line N"), so the function it was taken from still counts as
    changed.
    """
    return _parse_diff(root, base)[0]


def removed_lines(root: Path, base: str) -> dict[str, set[int]]:
    """``{absolute path: old line numbers removed}`` for files that still
    exist: where a whole function may have been deleted from a file."""
    return _parse_diff(root, base)[1]


def _parse_diff(root: Path, base: str) -> tuple[dict[str, set[int]], dict[str, set[int]],
                                                dict[str, dict[int, str]]]:
    """``(changed, removed, anchors)``: new-side changed lines, old-side
    removed lines of surviving files, and for each pure deletion the
    new-side line it is anchored after, with the first non-blank line it
    deleted."""
    merge_base = _git(root, "merge-base", base, "HEAD").strip()
    changed: dict[str, set[int]] = {}
    removed: dict[str, set[int]] = {}
    anchors: dict[str, dict[int, str]] = {}
    anchor: tuple[str, int] | None = None
    old_path: str | None = None
    current: set[int] | None = None
    current_removed: set[int] | None = None
    deleted = False
    # Explicit prefixes: diff.mnemonicPrefix or diff.noprefix in a user's
    # config would otherwise change the a/ and b/ that _header_path strips.
    # --inter-hunk-context=0: diff.interHunkContext would otherwise merge
    # nearby hunks with unchanged lines between them.
    pending_old = pending_new = 0  # lines of the current hunk still to read
    for line in _git(root, "diff", "--unified=0", "--no-color", "--no-ext-diff",
                     "--no-renames", "--src-prefix=a/", "--dst-prefix=b/",
                     "--inter-hunk-context=0", merge_base).splitlines():
        if pending_old or pending_new:
            # Inside a hunk, lines are its payload even when they look like
            # headers: an added "++ x" line reads "+++ x".
            if line.startswith("-") and pending_old:
                pending_old -= 1
                if anchor is not None and line[1:].strip():
                    path_key, at = anchor
                    anchors.setdefault(path_key, {}).setdefault(at, line[1:])
                    anchor = None
            elif line.startswith("+") and pending_new:
                pending_new -= 1
            elif line.startswith(" "):  # a context line counts on both sides
                pending_old = max(pending_old - 1, 0)
                pending_new = max(pending_new - 1, 0)
            continue  # "\\ No newline at end of file" and the like
        if line.startswith("--- "):
            old_path = _header_path(line[4:])
        elif line.startswith("+++ "):
            new_path = _header_path(line[4:])
            # A deleted file has no new side: keep its old path and old line
            # numbers, which match an index built before the deletion.
            deleted = new_path is None
            name = old_path if deleted else new_path
            current = changed.setdefault(str((root / name).resolve()), set()) if name else None
            current_removed = (removed.setdefault(str((root / name).resolve()), set())
                               if name and not deleted else None)
        elif line.startswith("@@") and current is not None:
            anchor = None
            match = _HUNK.match(line)
            if match:
                old_start, old_count = int(match.group(1)), int(match.group(2) or 1)
                new_count = int(match.group(4) or 1)
                pending_old, pending_new = old_count, new_count
                if deleted:
                    start, count = old_start, old_count
                else:
                    start, count = int(match.group(3)), new_count
                    if current_removed is not None and old_count:
                        current_removed.update(range(old_start, old_start + old_count))
                current.update(range(start, start + count) if count else [max(start, 1)])
                if not count and not deleted and name:
                    anchor = (str((root / name).resolve()), max(start, 1))
    for name in _git(root, "ls-files", "-z", "--others", "--exclude-standard").split("\0"):
        if not name:
            continue
        path = (root / name).resolve()
        try:
            total = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            continue
        changed[str(path)] = set(range(1, total + 1))
    return ({path: lines for path, lines in changed.items() if lines},
            {path: lines for path, lines in removed.items() if lines},
            anchors)


def _function_names(path: Path) -> set[str] | None:
    """Qualified names (``Class.method``, ``outer.inner``, ``function``) of
    the functions in *path* now, from its language adapter, or None when it
    can't be parsed.  Qualifying by owner keeps a surviving ``B.run`` from
    hiding a removed ``A.run``."""
    try:
        graph = PropertyGraph()
        parse_file(path, graph)
    except Exception:  # no adapter, unreadable, or a parse error
        return None
    owner = {e.in_v.id: e.out_v.properties.get("name")
             for e in graph.edges() if e.label in ("has_method", "defines")
             and e.out_v.label != "module"}
    return {f"{owner[v.id]}.{v.properties.get('name')}" if v.id in owner else v.properties.get("name")
            for v in graph.vertices("function")}


def _indent(text: str) -> int:
    return len(text) - len(text.lstrip())


def _function_before(spans: list[tuple[str, int, int]], line: int, path: Path,
                     deleted: str) -> list:
    """The function ending closest before *line*, when only blank lines lie
    between them and the *deleted* text was indented inside it."""
    before = [s for s in spans if s[2] < line]
    if not before:
        return []
    end = max(s[2] for s in before)
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    if any(text[n - 1].strip() for n in range(end + 1, min(line, len(text)) + 1)):
        return []
    found = [s for s in before if s[2] == end]
    innermost = min(found, key=lambda s: s[2] - s[1])
    start = innermost[1]
    if start > len(text) or _indent(deleted) <= _indent(text[start - 1]):
        return []  # a whole definition at the same level was deleted
    return [innermost]


def _runnable_test_file(path: str) -> bool:
    p = Path(path)
    if not has_adapter(p) or not is_test_path(path) or p.name == "conftest.py":
        return False
    if p.suffix == ".py":  # pytest and unittest collect test_*.py and *_test.py
        return p.name.startswith("test_") or p.stem.endswith("_test")
    return True


@dataclass
class ChangedFunction:
    impact: Impact
    changed_lines: int
    removed: bool = False

    @property
    def is_test(self) -> bool:
        return is_test_path(self.impact.path)

    @property
    def untested(self) -> bool:
        """No test reaches it, or the tests that do never run its body."""
        if self.is_test or self.removed:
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
    deleted_files: list[str] = field(default_factory=list)

    @property
    def test_files(self) -> list[str]:
        """Test files to run: those reaching a changed function, plus
        changed test files."""
        files = {p for f in self.functions for p in f.impact.test_files}
        files.update(p for p in self.changed_files if is_test_path(p))
        # Only files a test runner can be given: they exist (pytest fails on
        # a missing path) and are test modules, not fixtures or data under a
        # tests directory (tests/data/input.json) or helpers like conftest.py.
        return sorted(p for p in files if Path(p).exists() and _runnable_test_file(p))


def review(db_path: Path, root: Path, base: str, *, max_depth: int | None = None) -> Review:
    root = repository_root(root)
    changed, removed, anchors = _parse_diff(root, base)
    result = Review(base=base, root=root, changed_files=sorted(changed))

    with sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True) as conn:
        indexed = dict(conn.execute("SELECT path, mtime_ns FROM indexed_files"))
        rows = conn.execute("""
            SELECT id, path,
                   COALESCE(json_extract(properties_json, '$.first_line'), line) AS line,
                   COALESCE(json_extract(properties_json, '$.end_line'),
                            line + LENGTH(COALESCE(json_extract(properties_json, '$.source'), ''))
                                 - LENGTH(REPLACE(COALESCE(json_extract(properties_json, '$.source'), ''),
                                                  CHAR(10), ''))) AS end_line,
                   name,
                   (SELECT o.name FROM edges e JOIN vertices o ON o.id = e.out_v_id
                     WHERE e.in_v_id = vertices.id AND e.label IN ('has_method', 'defines')
                       AND o.label != 'module' LIMIT 1) AS owner
            FROM vertices WHERE label = 'function' AND line IS NOT NULL
        """).fetchall()

    for path in changed:
        mtime = indexed.get(path)
        if not Path(path).exists():
            result.deleted_files.append(path)
            continue
        if mtime is not None and Path(path).stat().st_mtime_ns != mtime:
            result.stale_files.append(path)

    by_path: dict[str, list[tuple[str, int, int]]] = {}
    names: dict[str, str] = {}
    for vertex_id, path, line, end_line, name, owner in rows:
        if path in changed or path in removed:
            by_path.setdefault(path, []).append((vertex_id, line, end_line))
            names[vertex_id] = f"{owner}.{name}" if owner else name

    hits: dict[str, int] = {}
    for path, lines in changed.items():
        spans = by_path.get(path, [])
        for number in lines:
            # The innermost function containing the line.
            inside = [s for s in spans if s[1] <= number <= s[2]]
            deleted = anchors.get(path, {}).get(number)
            if not inside and deleted is not None:
                # A deletion anchored after a function's new last line (on
                # the blank lines that follow it), whose text was indented
                # inside that function, removed the function's last
                # statements: it belongs to that function.
                inside = _function_before(spans, number, Path(path), deleted)
            if inside:
                vertex_id = min(inside, key=lambda s: s[2] - s[1])[0]
                hits[vertex_id] = hits.get(vertex_id, 0) + 1

    # Whole functions deleted from a file that still exists.  Only while the
    # index predates the file's current contents (its recorded mtime
    # differs) do the indexed spans use the old line numbers that the old
    # side of the diff refers to.  A function counts only if parsing the
    # current file with its language adapter no longer finds a function of
    # that name, so a function that merely moved or was edited isn't
    # reported as removed.
    stale = set(result.stale_files)
    gone: dict[str, int] = {}
    for path, lines in removed.items():
        if path not in stale:
            continue
        current = _function_names(Path(path))
        if current is None:
            continue
        for vertex_id, line, end_line in by_path.get(path, []):
            if vertex_id in hits or names[vertex_id] in current:
                continue
            overlap = sum(1 for n in lines if line <= n <= end_line)
            if overlap:
                gone[vertex_id] = overlap

    impacts = {i.vertex_id: i for i in impact_of(db_path, list(hits) + list(gone),
                                                 max_depth=max_depth)}
    result.functions = sorted(
        [ChangedFunction(impacts[v], n) for v, n in hits.items() if v in impacts]
        + [ChangedFunction(impacts[v], n, removed=True) for v, n in gone.items() if v in impacts],
        key=lambda f: (f.is_test, not f.untested, -(f.impact.complexity or 0), f.impact.path,
                       f.impact.line or 0))
    return result
