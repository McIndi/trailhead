"""``th churn`` — import change history from git."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from trailhead.services.indexing.churn import import_churn
from trailhead.services.indexing.git import GitError, repository_root

_DEFAULT_DB_SUBPATH = ".trailhead/db.sqlite"

logger = logging.getLogger(__name__)


def configure_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "churn",
        help="Import change history (churn) from git.",
        description="Import how often each file changed, for the hotspot templates.",
    )
    churn_subparsers = parser.add_subparsers(dest="churn_command", required=True)
    import_parser = churn_subparsers.add_parser(
        "import",
        help="Read git log and store the churn of each file.",
        description=(
            "Read `git log --numstat` and store, per file, the commits that touched it, "
            "lines added and deleted, distinct authors and its last change. Replaces "
            "the stored churn. Then run `th query template file_hotspots` or "
            "`function_hotspots`."
        ),
    )
    import_parser.add_argument("--since", default="12 months ago",
                               help=("History to read, in the form git log --since takes "
                                     '(default: "12 months ago"). Pass "" for all history.'))
    import_parser.add_argument("--max-files", type=int, default=100,
                               help=("Skip commits that touch more than this many files, such as a "
                                     "license header or formatter sweep (default: 100; 0 keeps all)."))
    import_parser.add_argument("--root", default=".", help="A directory in the git repository (default: .).")
    import_parser.add_argument("--sqlite-db", default=None,
                               help=f"Path to the SQLite database file (default: <repository>/{_DEFAULT_DB_SUBPATH}).")
    import_parser.set_defaults(func=run_import)


def run_import(args: argparse.Namespace) -> int:
    try:
        root = repository_root(Path(args.root).resolve())
    except GitError as exc:
        logger.error("%s", exc)
        return 1
    db_path = Path(args.sqlite_db).resolve() if args.sqlite_db else root / _DEFAULT_DB_SUBPATH
    if not db_path.exists():
        logger.error("SQLite database not found: %s (run `th index` first)", db_path)
        return 1
    try:
        result = import_churn(db_path, root, since=args.since or None,
                              max_files=args.max_files or None)
    except GitError as exc:
        logger.error("%s", exc)
        return 1
    print(f"Imported churn: {result.commits} commits touching {result.files} files; "
          f"{result.matched_files} of them are in the index.")
    if result.skipped_commits:
        print(f"Skipped {result.skipped_commits} commit(s) touching more than "
              f"{args.max_files} files (--max-files).")
    return 0
