"""``th coverage`` — import measured test coverage into the index."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from trailhead.services.indexing.coverage import CoverageMismatch
from trailhead.services.indexing.coverage import import_coverage

_DEFAULT_DB_SUBPATH = ".trailhead/db.sqlite"

logger = logging.getLogger(__name__)


def configure_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "coverage",
        help="Import measured test coverage.",
        description="Import a test coverage report so queries can use measured coverage.",
    )
    coverage_subparsers = parser.add_subparsers(dest="coverage_command", required=True)

    import_parser = coverage_subparsers.add_parser(
        "import",
        help="Import a coverage report (coverage.py JSON, LCOV or Cobertura XML).",
        description=(
            "Replace the stored coverage with a report. The format is detected from "
            "the content: coverage.py JSON (`coverage json`), LCOV, or Cobertura XML "
            "(`coverage xml`, Jest, coverlet, ...). Coverage is kept per file and line, "
            "so it survives re-indexing; import again after a new test run."
        ),
    )
    import_parser.add_argument("report", help="Path to the coverage report.")
    import_parser.add_argument(
        "--sqlite-db",
        default=None,
        help=f"Path to the SQLite database file (default: ./{_DEFAULT_DB_SUBPATH}).",
    )
    import_parser.add_argument(
        "--root",
        default=None,
        help=(
            "Directory that relative paths in the report are relative to "
            "(default: the directory that holds the report)."
        ),
    )
    import_parser.set_defaults(func=run_import)


def run_import(args: argparse.Namespace) -> int:
    db_path = Path(args.sqlite_db).resolve() if args.sqlite_db else Path.cwd() / _DEFAULT_DB_SUBPATH
    report = Path(args.report)
    if not report.is_file():
        logger.error("Coverage report not found: %s", report)
        return 1
    if not db_path.exists():
        logger.error("SQLite database not found: %s (run `th index` first)", db_path)
        return 1
    try:
        result = import_coverage(db_path, report, root=Path(args.root) if args.root else None)
    except CoverageMismatch as exc:
        logger.error(
            "Nothing imported: none of the report's %d files are in the index. "
            "If the report uses relative paths, pass --root with the directory the tests ran in.",
            len(exc.unmatched),
        )
        for path in exc.unmatched[:5]:
            logger.error("  not indexed: %s", path)
        return 1
    except (ValueError, OSError) as exc:
        logger.error("Could not import %s: %s", report, exc)
        return 1

    print(
        f"Imported {result.format}: {result.lines} lines in {result.files_in_report} files; "
        f"{result.matched_files} of them are in the index."
    )
    return 0
