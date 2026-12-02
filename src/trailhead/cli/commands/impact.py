"""``th impact`` — what depends on a function."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from trailhead.services.indexing.impact import find_functions
from trailhead.services.indexing.impact import impact_of

_DEFAULT_DB_SUBPATH = ".trailhead/db.sqlite"

logger = logging.getLogger(__name__)


def configure_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "impact",
        help="Show the callers of a function and the tests that reach it.",
        description=(
            "Walk calls and references backwards from a function: every caller, "
            "direct or not, and the test functions among them. With coverage imported "
            "(th coverage import), also the function's measured coverage."
        ),
    )
    parser.add_argument("name", help="Function name, or Class.method.")
    parser.add_argument("--path", default=None,
                        help="Only functions whose file path contains this text.")
    parser.add_argument("--depth", type=int, default=None,
                        help="Follow callers at most this many steps (default: all).")
    parser.add_argument("--sqlite-db", default=None,
                        help=f"Path to the SQLite database file (default: ./{_DEFAULT_DB_SUBPATH}).")
    parser.add_argument("--limit", type=int, default=10,
                        help="Callers and test files to list in table output (default: 10).")
    parser.add_argument("--output", choices=["json", "table"], default="table",
                        help="Output format (default: table).")
    parser.set_defaults(func=run_impact)


def run_impact(args: argparse.Namespace) -> int:
    db_path = Path(args.sqlite_db).resolve() if args.sqlite_db else Path.cwd() / _DEFAULT_DB_SUBPATH
    if not db_path.exists():
        logger.error("SQLite database not found: %s", db_path)
        return 1
    matches = find_functions(db_path, args.name, args.path)
    if not matches:
        logger.error("No function named %s%s", args.name,
                     f" in a path containing {args.path!r}" if args.path else "")
        return 1
    results = impact_of(db_path, [m["id"] for m in matches], max_depth=args.depth)

    if args.output == "json":
        print(json.dumps([{
            "vertex_id": r.vertex_id, "name": r.name, "path": r.path, "line": r.line,
            "complexity": r.complexity, "coverage_pct": r.coverage_pct, "measured": r.measured,
            "callers": [c.__dict__ for c in r.callers],
            "direct_callers": len(r.direct_callers),
            "tests": [c.__dict__ for c in r.tests],
            "test_files": r.test_files,
        } for r in results], indent=2))
        return 0

    for i, r in enumerate(results):
        if i:
            print()
        coverage = ("not in the coverage report" if not r.measured and r.coverage_pct is None
                    else f"{r.coverage_pct}% covered" if r.coverage_pct is not None
                    else "no measurable lines")
        print(f"{r.name}  {r.path}:{r.line}  complexity {r.complexity}  ({coverage})")
        print(f"  callers: {len(r.direct_callers)} direct, {len(r.callers)} in all")
        for c in r.direct_callers[: args.limit]:
            where = f"{c.path}:{c.line}" if c.line is not None else c.path
            # A module or class uses the function at its top level, for
            # example in a registry or a module-level call.
            kind = "" if c.label == "function" else f" ({c.label})"
            print(f"    {c.name}{kind}  {where}")
        if len(r.direct_callers) > args.limit:
            print(f"    ... {len(r.direct_callers) - args.limit} more")
        files = r.test_files
        print(f"  tests that reach it: {len(r.tests)} in {len(files)} files")
        for path, count in list(files.items())[: args.limit]:
            print(f"    {count:4}  {path}")
        if len(files) > args.limit:
            print(f"    ... {len(files) - args.limit} more files")
    return 0
