"""``th review`` — the functions a change touches and what depends on them."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from trailhead.services.indexing.review import ReviewError
from trailhead.services.indexing.review import review

_DEFAULT_DB_SUBPATH = ".trailhead/db.sqlite"

logger = logging.getLogger(__name__)


def configure_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "review",
        help="Review a change: the functions it touches, their callers, tests and coverage.",
        description=(
            "Compare the working tree (committed, uncommitted and untracked changes) "
            "with the merge base of --base, map the changed lines to indexed functions, "
            "and show each one's callers, the tests that reach it and its coverage. "
            "Run `th index` first so line numbers match the working tree."
        ),
    )
    parser.add_argument("--base", default="main", help="Ref to compare with (default: main).")
    parser.add_argument("--root", default=".", help="A directory in the git repository (default: .).")
    parser.add_argument("--sqlite-db", default=None,
                        help=f"Path to the SQLite database file (default: <repository>/{_DEFAULT_DB_SUBPATH}).")
    parser.add_argument("--depth", type=int, default=None,
                        help="List callers at most this many steps away (default: all). Tests are found at any depth.")
    parser.add_argument("--output", choices=["table", "json", "markdown"], default="table",
                        help="Output format (default: table).")
    parser.add_argument("--tests-only", action="store_true",
                        help="Print only the test files to run, one per line.")
    parser.set_defaults(func=run_review)


def _rel(path: str, root: Path) -> str:
    try:
        return os.path.relpath(path, root)
    except ValueError:
        return path


def _coverage(f) -> str:
    i = f.impact
    if i.coverage_pct is not None:
        return f"{i.coverage_pct:g}%"
    return "not measured" if not i.measured else "-"


def _flag(f) -> str:
    """Why a changed function needs attention, if it does."""
    if not f.untested:
        return ""
    if f.impact.measured and f.impact.coverage_pct is not None:
        return "not covered"
    return "no test found"


def run_review(args: argparse.Namespace) -> int:
    try:
        from trailhead.services.indexing.review import repository_root
        root = repository_root(Path(args.root).resolve())
    except ReviewError as exc:
        logger.error("%s", exc)
        return 1
    db_path = Path(args.sqlite_db).resolve() if args.sqlite_db else root / _DEFAULT_DB_SUBPATH
    if not db_path.exists():
        logger.error("SQLite database not found: %s (run `th index` first)", db_path)
        return 1
    try:
        result = review(db_path, root, args.base, max_depth=args.depth)
    except ReviewError as exc:
        logger.error("%s", exc)
        return 1

    if result.stale_files:
        logger.warning("%d changed file(s) changed since they were indexed; run `th index` "
                       "so line numbers match: %s", len(result.stale_files),
                       ", ".join(_rel(p, root) for p in result.stale_files[:5]))

    if args.tests_only:
        # Relative to where th runs, so the paths work as arguments here.
        for path in result.test_files:
            print(_rel(path, Path.cwd()))
        return 0

    rows = [{
        "name": f.impact.name,
        "path": _rel(f.impact.path, root),
        "line": f.impact.line,
        "changed_lines": f.changed_lines,
        "complexity": f.impact.complexity,
        "coverage_pct": f.impact.coverage_pct,
        "measured": f.impact.measured,
        "direct_callers": len(f.impact.direct_callers),
        "all_callers": len(f.impact.callers),
        "tests": len(f.tests),
        "test_files": [_rel(p, root) for p in f.test_files],
        "is_test": f.is_test,
        "untested": f.untested,
        "removed": f.removed,
        "flag": _flag(f) or None,
    } for f in result.functions]

    if args.output == "json":
        print(json.dumps({
            "base": result.base,
            "changed_files": [_rel(p, root) for p in result.changed_files],
            "stale_files": [_rel(p, root) for p in result.stale_files],
            "deleted_files": [_rel(p, root) for p in result.deleted_files],
            "functions": rows,
            "test_files": [_rel(p, root) for p in result.test_files],
        }, indent=2))
        return 0

    product = [r for r in rows if not r["is_test"]]
    untested = [r for r in product if r["untested"]]
    measured = any(r["measured"] for r in product)
    note = ("" if measured else
            " Without imported coverage, \"no test found\" means no test reaches it in the "
            "call graph; calls the graph can't follow (dynamic dispatch, getattr) are missed.")
    if args.output == "markdown":
        print(f"### Changed functions ({len(product)}; {len(untested)} flagged)\n")
        if note:
            print(f"_{note.strip()}_\n")
        if product:
            print("| Function | Changed lines | Complexity | Coverage | Callers (direct / all) | Tests |")
            print("|---|---|---|---|---|---|")
            for r, f in ((r, f) for r, f in zip(rows, result.functions) if not r["is_test"]):
                flag = " (removed)" if r["removed"] else (f" ⚠️ {_flag(f)}" if r["untested"] else "")
                print(f"| `{r['name']}` `{r['path']}:{r['line']}`{flag} | {r['changed_lines']} | "
                      f"{r['complexity']} | {_coverage(f)} | {r['direct_callers']} / {r['all_callers']} "
                      f"| {r['tests']} |")
        print(f"\n### Test files to run ({len(result.test_files)})\n")
        for path in result.test_files:
            print(f"- `{_rel(path, root)}`")
        return 0

    print(f"Changed functions: {len(product)} ({len(untested)} flagged), compared with {result.base}")
    if note:
        print(f"Note:{note}")
    for r, f in ((r, f) for r, f in zip(rows, result.functions) if not r["is_test"]):
        flag = "  [removed]" if r["removed"] else (f"  [{_flag(f)}]" if r["untested"] else "")
        print(f"  {r['name']}  {r['path']}:{r['line']}  changed {r['changed_lines']}  "
              f"complexity {r['complexity']}  coverage {_coverage(f)}  "
              f"callers {r['direct_callers']}/{r['all_callers']}  tests {r['tests']}{flag}")
    if result.deleted_files:
        print(f"Deleted files: {len(result.deleted_files)} "
              f"(their functions are listed while the index still has them)")
        for path in result.deleted_files:
            print(f"  {_rel(path, root)}")
    tests_changed = [r for r in rows if r["is_test"]]
    if tests_changed:
        print(f"Changed test functions: {len(tests_changed)}")
    print(f"Test files to run: {len(result.test_files)}")
    for path in result.test_files:
        print(f"  {_rel(path, root)}")
    return 0
